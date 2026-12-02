"""The round's per-token inputs -- auxiliary embeddings and logical positions -- for every request of a step at once.

Each batch row carries a layout id: the ``n_hyp`` of its round, or 0 for a row that is not in a round. Per-layout
tables hold each round row's auxiliary index and position relative to the round's offset, so a step costs the
same few kernels whatever the number of requests, with no host loop over them.

The work is split at the graph boundary. ``stage`` writes the step's per-row values into persistent buffers
outside any graph; ``fill`` runs inside the model's forward and reads only persistent buffers, so a FULL
cudagraph captures it and every replay lays out the step that ``stage`` described.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch

from .pinned_staging import ring
from .round import AUX_STREAM_LENGTH, Layout, RoundStates, block_sizes_for, build_layout
from .round_inputs_kernels import EmbeddingTables, fill_tokens, row_states


class RoundInputs:
    def __init__(self, store: RoundStates, embed: Callable[[torch.Tensor, torch.Tensor], torch.Tensor], aux_stream: torch.Tensor, masked_value: int,
                 max_num_reqs: int, inputs_embeds: torch.Tensor, positions: torch.Tensor, tables: EmbeddingTables | None = None) -> None:
        """``tables``: the embedding tables, for the fused kernels (``round_inputs_kernels``); without them ``fill`` runs ``embed`` in torch."""
        device = store.device
        max_num_tokens = inputs_embeds.shape[0]
        self.store = store
        self.embed = embed
        self.tables = tables
        self.aux_stream = aux_stream
        self.masked_value = masked_value
        self.width = store.width
        self.layouts: dict[int, Layout] = {n_hyp: build_layout(n_hyp, block_sizes_for(n_hyp, store.k), device) for n_hyp in (1, store.k)}
        self.rel_aux = torch.full((store.k + 1, self.width), -1, dtype=torch.int64, device=device)
        self.rel_positions = torch.zeros((store.k + 1, self.width), dtype=torch.int64, device=device)
        for n_hyp, layout in self.layouts.items():
            self.rel_aux[n_hyp] = layout.rel_aux
            self.rel_positions[n_hyp] = layout.rel_positions
        # Per row: its first token (the step's token count past its last request), its layout id and its request slot, staged
        # in one copy, and only when they change. One row past the last request slot is never in a round: padding tokens past
        # the last request land there.
        self.host_rows = np.zeros((3, max_num_reqs + 1), dtype=np.int64)
        self.staged_rows = np.full_like(self.host_rows, -1)
        self.rows = torch.zeros((3, max_num_reqs + 1), dtype=torch.int64, device=device)
        self.query_start, self.row_layout, self.row_slot = self.rows
        self.slot_computed_tokens = torch.zeros(max_num_reqs, dtype=torch.int64, device=device)
        self.row_base = torch.zeros(max_num_reqs + 1, dtype=torch.int64, device=device)
        self.row_offset = torch.zeros(max_num_reqs + 1, dtype=torch.int64, device=device)
        # BatchedRoundMask.is_round, bound by the model state: whether each batch row is in a round, for the attention.
        self.row_is_round: torch.Tensor | None = None
        self.token_index = torch.arange(max_num_tokens, dtype=torch.int64, device=device)
        self.inputs_embeds = inputs_embeds
        self.positions = positions

    def stage(self, input_batch, layout_ids: np.ndarray, num_computed_tokens: torch.Tensor) -> None:
        """This step's per-row layout ids and request slots, and every slot's token count, where ``fill`` reads them."""
        num_reqs = input_batch.num_reqs
        query_start, layout, slot = self.host_rows
        query_start[: num_reqs + 1] = input_batch.query_start_loc_np[: num_reqs + 1]
        query_start[num_reqs + 1 :] = input_batch.num_tokens
        layout[:num_reqs] = layout_ids
        layout[num_reqs:] = 0
        slot[:num_reqs] = input_batch.idx_mapping_np[:num_reqs]
        slot[num_reqs:] = 0
        # A steady step stages the same rows as the step before it.
        if not np.array_equal(self.host_rows, self.staged_rows):
            ring().to_device(self.host_rows, self.rows)
            self.staged_rows[:] = self.host_rows
        self.slot_computed_tokens.copy_(num_computed_tokens)

    def fill(self, input_ids: torch.Tensor, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``inputs_embeds`` and logical ``positions`` of every token the forward runs, padding included."""
        num_tokens = input_ids.shape[0]
        inputs_embeds, round_positions = self.inputs_embeds[:num_tokens], self.positions[:num_tokens]
        row_states(self.row_slot, self.row_layout, self.store.base_t, self.slot_computed_tokens, self.row_base, self.row_offset, self.row_is_round)
        if self.tables is not None:
            fill_tokens(input_ids, positions, self.query_start, self.row_layout, self.row_base, self.row_offset, self.rel_aux, self.rel_positions, self.aux_stream,
                        self.masked_value, self.tables, inputs_embeds, round_positions)
            return inputs_embeds, round_positions
        query_start = self.query_start
        rows = torch.searchsorted(query_start[1:], self.token_index[:num_tokens], right=True)
        column = (self.token_index[:num_tokens] - query_start[rows]).clamp_(0, self.width - 1)
        layout = self.row_layout[rows]
        in_round = layout > 0
        rel_aux = self.rel_aux[layout, column]
        stream = self.aux_stream[(self.row_base[rows] + rel_aux) % AUX_STREAM_LENGTH]
        values = torch.where(in_round, torch.where(rel_aux < 0, self.masked_value, stream), 0)
        inputs_embeds.copy_(self.embed(input_ids, values))
        return inputs_embeds, round_positions.copy_(torch.where(in_round, self.rel_positions[layout, column] + self.row_offset[rows], positions))
