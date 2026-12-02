"""``RoundInputs.fill`` as two Triton kernels instead of ~40 torch ones, each a gather or a copy of what the torch path computes.

At one user the torch version is ~70 us of GPU a step, nearly all launch floor: one searchsorted, a dozen index and where
kernels over the step's tokens, the token and auxiliary embedding gathers and their merge. ``row_states`` writes each batch
row's stream position, offset and round flag from its request slot; ``fill_tokens`` does the rest per token: its row (a
binary search of the query starts, as ``searchsorted(right=True)``), its layout column, auxiliary value, logical position and
embedding row. Nothing is computed in floating point, so the outputs are the torch path's, bit for bit.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

ROW_BLOCK = 1024


@dataclass(frozen=True)
class EmbeddingTables:
    """What ``PTPModelState._embed`` reads for a logit-Voronoi scheme: placeholder ids ``[text_vocab_size, text_vocab_size + num_aux_tokens)``
    take ``aux_table[value]``, or ``mask_vector`` where the value is the scheme's masked value."""

    token_weight: torch.Tensor
    aux_table: torch.Tensor
    mask_vector: torch.Tensor
    text_vocab_size: int
    num_aux_tokens: int


@triton.jit
def _row_states_kernel(row_slot_ptr, row_layout_ptr, base_t_ptr, computed_ptr, row_base_ptr, row_offset_ptr, is_round_ptr, num_rows, num_flags,
                       BLOCK: tl.constexpr):
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_range = rows < num_rows
    slot = tl.load(row_slot_ptr + rows, mask=in_range, other=0)
    tl.store(row_base_ptr + rows, tl.load(base_t_ptr + slot, mask=in_range, other=0), mask=in_range)
    tl.store(row_offset_ptr + rows, tl.load(computed_ptr + slot, mask=in_range, other=0), mask=in_range)
    tl.store(is_round_ptr + rows, tl.load(row_layout_ptr + rows, mask=in_range, other=0) != 0, mask=rows < num_flags)


def row_states(row_slot: torch.Tensor, row_layout: torch.Tensor, base_t: torch.Tensor, slot_computed_tokens: torch.Tensor, row_base: torch.Tensor,
               row_offset: torch.Tensor, is_round: torch.Tensor) -> None:
    """``row_base = base_t[row_slot]``, ``row_offset = slot_computed_tokens[row_slot]``, ``is_round = row_layout != 0`` (its first rows)."""
    num_rows = row_slot.shape[0]
    _row_states_kernel[(triton.cdiv(num_rows, ROW_BLOCK),)](row_slot, row_layout, base_t, slot_computed_tokens, row_base, row_offset, is_round, num_rows,
                                                            is_round.shape[0], BLOCK=ROW_BLOCK, num_warps=4)


@triton.jit
def _fill_tokens_kernel(input_ids_ptr, positions_in_ptr, query_start_ptr, row_layout_ptr, row_base_ptr, row_offset_ptr, rel_aux_ptr, rel_positions_ptr,
                        aux_stream_ptr, token_weight_ptr, aux_table_ptr, mask_vector_ptr, embeds_ptr, positions_out_ptr,
                        num_rows, width, stream_length, masked_value, text_vocab_size, num_aux_tokens, aux_vocab_size, hidden,
                        HIDDEN_BLOCK: tl.constexpr, SEARCH_STEPS: tl.constexpr):
    token = tl.program_id(0).to(tl.int64)
    # searchsorted(query_start[1:], token, right=True): how many requests start at or before this token's request ends.
    low = tl.full((), 0, tl.int64)
    high = tl.full((), 0, tl.int64) + num_rows
    for _ in range(SEARCH_STEPS):
        searching = low < high
        middle = (low + high) // 2
        end = tl.load(query_start_ptr + 1 + middle, mask=searching, other=0)
        right = searching & (end <= token)
        low = tl.where(right, middle + 1, low)
        high = tl.where(searching & ~right, middle, high)
    row = low
    column = tl.minimum(tl.maximum(token - tl.load(query_start_ptr + row), 0), width - 1)
    layout = tl.load(row_layout_ptr + row)
    in_round = layout > 0
    rel_aux = tl.load(rel_aux_ptr + layout * width + column)
    stream = tl.load(aux_stream_ptr + (tl.load(row_base_ptr + row) + tl.maximum(rel_aux, 0)) % stream_length)
    value = tl.where(in_round, tl.where(rel_aux < 0, masked_value, stream), 0)
    position = tl.where(in_round, tl.load(rel_positions_ptr + layout * width + column) + tl.load(row_offset_ptr + row), tl.load(positions_in_ptr + token))
    tl.store(positions_out_ptr + token, position)

    token_id = tl.load(input_ids_ptr + token)
    is_aux = (token_id >= text_vocab_size) & (token_id < text_vocab_size + num_aux_tokens)
    aux_value = tl.maximum(value, 0)
    is_masked = is_aux & (aux_value == masked_value)
    reads_table = is_aux & ~is_masked
    dim = tl.arange(0, HIDDEN_BLOCK)
    in_row = dim < hidden
    token_row = tl.load(token_weight_ptr + tl.minimum(tl.maximum(token_id, 0), text_vocab_size - 1).to(tl.int64) * hidden + dim, mask=in_row & ~is_aux)
    aux_row = tl.load(aux_table_ptr + tl.minimum(aux_value, aux_vocab_size - 1).to(tl.int64) * hidden + dim, mask=in_row & reads_table)
    mask_row = tl.load(mask_vector_ptr + dim, mask=in_row & is_masked)
    tl.store(embeds_ptr + token * hidden + dim, tl.where(is_masked, mask_row, tl.where(reads_table, aux_row, token_row)), mask=in_row)


def fill_tokens(input_ids: torch.Tensor, positions_in: torch.Tensor, query_start: torch.Tensor, row_layout: torch.Tensor, row_base: torch.Tensor,
                row_offset: torch.Tensor, rel_aux: torch.Tensor, rel_positions: torch.Tensor, aux_stream: torch.Tensor, masked_value: int, tables: EmbeddingTables,
                embeds_out: torch.Tensor, positions_out: torch.Tensor) -> None:
    """Every token's embedding row and logical position, as ``RoundInputs.fill``'s torch path writes them."""
    num_tokens = input_ids.shape[0]
    num_rows = query_start.shape[0] - 1
    hidden = embeds_out.shape[1]
    _fill_tokens_kernel[(num_tokens,)](input_ids, positions_in, query_start, row_layout, row_base, row_offset, rel_aux, rel_positions, aux_stream,
                                       tables.token_weight, tables.aux_table, tables.mask_vector, embeds_out, positions_out,
                                       num_rows, rel_aux.shape[1], aux_stream.shape[0], masked_value, tables.text_vocab_size, tables.num_aux_tokens,
                                       tables.aux_table.shape[0], hidden, HIDDEN_BLOCK=triton.next_power_of_2(hidden), SEARCH_STEPS=max(1, num_rows.bit_length()),
                                       num_warps=4)


__all__ = ["EmbeddingTables", "row_states", "fill_tokens"]
