"""Both halves of a step's attention in one kernel: each request's paged prefix, then its own step keys under the round mask.

``split_attention`` runs the prefix on FlashAttention and the step keys on ``round_attention``, which merges the
two by log-sum-exp. At many short-context requests the prefix is a few pages per request, and FlashAttention 3's
192-row query tiles hold a round's packed rows poorly (440 rows of a k=10 round in 576, 80 rows of a k=4 round in
192): the prefix half ran at ~210 TF/s. Here one program takes ``BLOCK_R`` rows of one request for the query heads
of one KV head, walks the request's prefix page by page with the same online softmax, then the step's keys as
``round_attention`` does, and writes the layer output; the prefix output and log-sum-exp never reach memory.

With few tiles (a few rounds) that leaves most SMs idle, so ``paged_round_attention_split`` gives each tile's keys to several
programs and the last of them to finish merges their fp32 states.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait

from .mask import UNREACHABLE
from .pdl import use_pdl
from .round_attention import LOG2E, _visible_keys_block


@triton.jit
def _prefix_keys_block(q, key_cache_ptr, value_cache_ptr, block_table_ptr, key_start, prefix_len, kv_head, running_max, running_sum, acc,
                       stride_page, stride_slot, stride_head, value_offset, scale_log2, HEAD_DIM: tl.constexpr, BLOCK_N: tl.constexpr, PAGE: tl.constexpr,
                       TAIL: tl.constexpr):
    """One block of prefix keys; the running max is in scaled log2 units, as ``_visible_keys_block`` keeps it."""
    dim = tl.arange(0, HEAD_DIM)
    key_index = key_start + tl.arange(0, BLOCK_N)
    key_ok = key_index < prefix_len
    if BLOCK_N <= PAGE:
        page = tl.load(block_table_ptr + key_start // PAGE).to(tl.int64)
    else:
        page = tl.load(block_table_ptr + key_index // PAGE, mask=key_ok, other=0).to(tl.int64)
    base = page * stride_page + (key_index % PAGE) * stride_slot + kv_head * stride_head
    if TAIL:
        keys = tl.load(key_cache_ptr + base[:, None] + dim[None, :], mask=key_ok[:, None], other=0.0)
        scores = tl.where(key_ok[None, :], tl.dot(q, tl.trans(keys)), float("-inf"))
    else:
        scores = tl.dot(q, tl.trans(tl.load(key_cache_ptr + base[:, None] + dim[None, :])))
    new_max = tl.maximum(running_max, tl.max(scores, 1) * scale_log2)
    alpha = tl.exp2(running_max - new_max)
    # The scale folds into the exponent's fused multiply-add.
    probs = tl.exp2(scores * scale_log2 - new_max[:, None])
    if TAIL:
        values = tl.load(value_cache_ptr + value_offset + base[:, None] + dim[None, :], mask=key_ok[:, None], other=0.0)
    else:
        values = tl.load(value_cache_ptr + value_offset + base[:, None] + dim[None, :])
    acc = acc * alpha[:, None] + tl.dot(probs.to(values.dtype), values)
    return new_max, running_sum * alpha + tl.sum(probs, 1), acc


@triton.jit
def _paged_round_attention_kernel(
    query_ptr, key_ptr, value_ptr, cache_ptr, block_table_ptr, out_ptr,
    query_start_ptr, prefix_len_ptr, is_round_ptr, depth_ptr, own_start_ptr,
    stride_q_token, stride_q_head, stride_k_token, stride_k_head, stride_v_token, stride_v_head, stride_o_token, stride_o_head, stride_table_row,
    stride_block_table, stride_page, stride_slot, stride_head, value_offset,
    scale_log2,
    GROUP: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_N: tl.constexpr, PAGE: tl.constexpr, UNREACHABLE_KEY: tl.constexpr,
    ROUNDS_ONLY: tl.constexpr, PDL: tl.constexpr,
):
    if PDL:
        gdc_wait()
        gdc_launch_dependents()
    first_row = tl.program_id(0) * BLOCK_R
    kv_head = tl.program_id(1)
    request = tl.program_id(2)
    query_start = tl.load(query_start_ptr + request)
    num_rows = tl.load(query_start_ptr + request + 1) - query_start
    if first_row >= num_rows:
        return
    is_round = tl.load(is_round_ptr + request) != 0
    if ROUNDS_ONLY:
        if is_round == 0:
            return
    packed = tl.arange(0, GROUP * BLOCK_R)
    row = first_row + packed % BLOCK_R
    head = kv_head * GROUP + packed // BLOCK_R
    row_ok = row < num_rows
    dim = tl.arange(0, HEAD_DIM)
    token = (query_start + row).to(tl.int64)
    q = tl.load(query_ptr + token[:, None] * stride_q_token + head[:, None] * stride_q_head + dim[None, :], mask=row_ok[:, None], other=0.0)

    running_max = tl.full([GROUP * BLOCK_R], -1.0e30, tl.float32)
    running_sum = tl.zeros([GROUP * BLOCK_R], tl.float32)
    acc = tl.zeros([GROUP * BLOCK_R, HEAD_DIM], tl.float32)
    prefix_len = tl.load(prefix_len_ptr + request)
    block_table = block_table_ptr + request.to(tl.int64) * stride_block_table
    full_end = prefix_len // BLOCK_N * BLOCK_N
    for key_start in range(0, full_end, BLOCK_N):
        running_max, running_sum, acc = _prefix_keys_block(q, cache_ptr, cache_ptr, block_table, key_start, prefix_len, kv_head, running_max, running_sum, acc,
                                                           stride_page, stride_slot, stride_head, value_offset, scale_log2, HEAD_DIM, BLOCK_N, PAGE, False)
    if full_end < prefix_len:
        running_max, running_sum, acc = _prefix_keys_block(q, cache_ptr, cache_ptr, block_table, full_end, prefix_len, kv_head, running_max, running_sum, acc,
                                                           stride_page, stride_slot, stride_head, value_offset, scale_log2, HEAD_DIM, BLOCK_N, PAGE, True)

    table = request.to(tl.int64) * stride_table_row + row
    depth = tl.where(is_round, tl.load(depth_ptr + table, mask=row_ok & is_round, other=0).to(tl.int32), row)
    own_start = tl.where(is_round, tl.load(own_start_ptr + table, mask=row_ok & is_round, other=UNREACHABLE_KEY).to(tl.int32), UNREACHABLE_KEY)
    # As in round_attention: the step keys come in two runs, 0..depth and the own blocks, and the gap between them is skipped.
    end_row = tl.minimum(first_row + BLOCK_R, num_rows)
    depth_end = tl.max(tl.where(row_ok, depth, 0)) + 1
    first_run_end = tl.minimum(tl.cdiv(depth_end, 16) * 16, end_row)
    own_low = tl.min(tl.where(row_ok, own_start, UNREACHABLE_KEY))
    second_run_start = tl.maximum(first_run_end, (tl.minimum(own_low, end_row) // 16) * 16)
    for key_start in range(0, first_run_end, 16):
        running_max, running_sum, acc = _visible_keys_block(q, key_ptr, value_ptr, key_start, num_rows, query_start, kv_head, row, depth, own_start,
                                                            running_max, running_sum, acc, stride_k_token, stride_k_head, stride_v_token, stride_v_head,
                                                            scale_log2, HEAD_DIM, 16)
    for key_start in range(second_run_start, end_row, 16):
        running_max, running_sum, acc = _visible_keys_block(q, key_ptr, value_ptr, key_start, num_rows, query_start, kv_head, row, depth, own_start,
                                                            running_max, running_sum, acc, stride_k_token, stride_k_head, stride_v_token, stride_v_head,
                                                            scale_log2, HEAD_DIM, 16)
    out = acc / running_sum[:, None]
    tl.store(out_ptr + token[:, None] * stride_o_token + head[:, None] * stride_o_head + dim[None, :], out.to(out_ptr.dtype.element_ty), mask=row_ok[:, None])


def paged_round_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, kv_cache: torch.Tensor, block_table: torch.Tensor, out: torch.Tensor,
                          query_start_loc: torch.Tensor, prefix_lens: torch.Tensor, is_round: torch.Tensor, depth: torch.Tensor, own_start: torch.Tensor,
                          num_requests: int, max_query_len: int, scale: float, block_rows: int = 16, block_keys: int = 64, num_warps: int = 4,
                          num_stages: int = 3, rounds_only: bool = False) -> None:
    """``out[t] = softmax`` over request ``r``'s prefix pages and its step keys under the round mask.

    ``kv_cache``: one layer's FlexAttention-layout cache ``[pages, kv_heads, page, 2 * head_dim]`` (keys, then values);
    ``block_table``: ``[requests, pages]``; the rest as ``round_attention``, ``rounds_only`` included.
    """
    num_kv_heads, head_dim = key.shape[1], key.shape[2]
    page = kv_cache.shape[2]
    pointers = (query, key, value, kv_cache, block_table, out, query_start_loc, prefix_lens, is_round, depth, own_start)
    strides = (query.stride(0), query.stride(1), key.stride(0), key.stride(1), value.stride(0), value.stride(1), out.stride(0), out.stride(1), depth.stride(0),
               block_table.stride(0), kv_cache.stride(0), kv_cache.stride(2), kv_cache.stride(1), head_dim)
    constants = (query.shape[1] // num_kv_heads, head_dim, block_rows, block_keys, page, UNREACHABLE, rounds_only, use_pdl(query.shape[0]))
    grid = (triton.cdiv(max_query_len, block_rows), num_kv_heads, num_requests)
    _launch(grid, pointers, strides, scale * LOG2E, constants, (num_warps, num_stages))


_COMPILED: dict[tuple, Any] = {}


def _launch(grid: tuple[int, int, int], pointers: tuple, strides: tuple, scale_log2: float, constants: tuple, launch_config: tuple[int, int]) -> None:
    """Through the compiled kernel once its specialization is known, as ``round_attention._launch``."""
    key = (strides, tuple(pointer.data_ptr() % 16 == 0 for pointer in pointers), tuple(pointer.dtype for pointer in pointers[:6]), constants, launch_config)
    compiled = _COMPILED.get(key)
    if compiled is not None:
        compiled[grid](*pointers, *strides, scale_log2, *constants)
        return
    group, head_dim, block_rows, block_keys, page, unreachable, rounds_only, pdl = constants
    _COMPILED[key] = _paged_round_attention_kernel[grid](*pointers, *strides, scale_log2, GROUP=group, HEAD_DIM=head_dim, BLOCK_R=block_rows,
                                                         BLOCK_N=block_keys, PAGE=page, UNREACHABLE_KEY=unreachable, ROUNDS_ONLY=rounds_only, PDL=pdl,
                                                         num_warps=launch_config[0], num_stages=launch_config[1], launch_pdl=pdl)


@triton.jit
def _split_chunk(prefix_len, split, SPLITS: tl.constexpr, BLOCK_N: tl.constexpr):
    """A split's ``BLOCK_N``-aligned share ``[start, end)`` of the prefix."""
    chunk = tl.cdiv(tl.cdiv(prefix_len, SPLITS), BLOCK_N) * BLOCK_N
    chunk_start = split * chunk
    return chunk_start, tl.minimum(chunk_start + chunk, prefix_len)


@triton.jit
def _prefetch_prefix_block(cache_ptr, block_table, chunk_start, chunk_end, kv_head, stride_page, stride_slot, stride_head, value_offset,
                           HEAD_DIM: tl.constexpr, BLOCK_N: tl.constexpr, PAGE: tl.constexpr):
    """A split's first prefix block, zero past the chunk's end. Earlier steps wrote the prefix, so this load may run before the PDL wait."""
    dim = tl.arange(0, HEAD_DIM)
    key_index = chunk_start + tl.arange(0, BLOCK_N)
    key_ok = key_index < chunk_end
    if BLOCK_N <= PAGE:
        page = tl.load(block_table + chunk_start // PAGE, mask=chunk_start < chunk_end, other=0).to(tl.int64)
    else:
        page = tl.load(block_table + key_index // PAGE, mask=key_ok, other=0).to(tl.int64)
    base = page * stride_page + (key_index % PAGE) * stride_slot + kv_head * stride_head
    keys = tl.load(cache_ptr + base[:, None] + dim[None, :], mask=key_ok[:, None], other=0.0)
    values = tl.load(cache_ptr + value_offset + base[:, None] + dim[None, :], mask=key_ok[:, None], other=0.0)
    return keys, values, key_ok


@triton.jit
def _prefetched_block(q, keys, values, key_ok, running_max, running_sum, acc, scale_log2):
    """``_prefix_keys_block``'s tail arithmetic on a block already loaded: the same values as its full-block path wherever every key is in."""
    scores = tl.where(key_ok[None, :], tl.dot(q, tl.trans(keys)), float("-inf"))
    new_max = tl.maximum(running_max, tl.max(scores, 1) * scale_log2)
    alpha = tl.exp2(running_max - new_max)
    probs = tl.exp2(scores * scale_log2 - new_max[:, None])
    acc = acc * alpha[:, None] + tl.dot(probs.to(values.dtype), values)
    return new_max, running_sum * alpha + tl.sum(probs, 1), acc


@triton.jit
def _split_partial(q, first_keys, first_values, first_ok, key_ptr, value_ptr, cache_ptr, block_table, query_start, num_rows, prefix_len, chunk_start, chunk_end,
                   first_row, row, row_ok, kv_head, split, is_round, depth_ptr, own_start_ptr, table, stride_k_token, stride_k_head, stride_v_token, stride_v_head,
                   stride_page, stride_slot, stride_head, value_offset, scale_log2,
                   HEAD_DIM: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_N: tl.constexpr, PAGE: tl.constexpr, UNREACHABLE_KEY: tl.constexpr,
                   SPLITS: tl.constexpr, PACKED: tl.constexpr):
    """One split's online-softmax state: a ``BLOCK_N``-aligned chunk of the prefix, its first block prefetched, and for the last split also the step keys."""
    running_max = tl.full([PACKED], -1.0e30, tl.float32)
    running_sum = tl.zeros([PACKED], tl.float32)
    acc = tl.zeros([PACKED, HEAD_DIM], tl.float32)
    running_max, running_sum, acc = _prefetched_block(q, first_keys, first_values, first_ok, running_max, running_sum, acc, scale_log2)
    full_end = tl.maximum(chunk_end - chunk_start, 0) // BLOCK_N * BLOCK_N + chunk_start
    for key_start in range(chunk_start + BLOCK_N, full_end, BLOCK_N):
        running_max, running_sum, acc = _prefix_keys_block(q, cache_ptr, cache_ptr, block_table, key_start, prefix_len, kv_head, running_max, running_sum, acc,
                                                           stride_page, stride_slot, stride_head, value_offset, scale_log2, HEAD_DIM, BLOCK_N, PAGE, False)
    if full_end < chunk_end and full_end > chunk_start:
        running_max, running_sum, acc = _prefix_keys_block(q, cache_ptr, cache_ptr, block_table, full_end, prefix_len, kv_head, running_max, running_sum, acc,
                                                           stride_page, stride_slot, stride_head, value_offset, scale_log2, HEAD_DIM, BLOCK_N, PAGE, True)
    if split == SPLITS - 1:
        depth = tl.where(is_round, tl.load(depth_ptr + table, mask=row_ok & is_round, other=0).to(tl.int32), row)
        own_start = tl.where(is_round, tl.load(own_start_ptr + table, mask=row_ok & is_round, other=UNREACHABLE_KEY).to(tl.int32), UNREACHABLE_KEY)
        end_row = tl.minimum(first_row + BLOCK_R, num_rows)
        depth_end = tl.max(tl.where(row_ok, depth, 0)) + 1
        first_run_end = tl.minimum(tl.cdiv(depth_end, 16) * 16, end_row)
        own_low = tl.min(tl.where(row_ok, own_start, UNREACHABLE_KEY))
        second_run_start = tl.maximum(first_run_end, (tl.minimum(own_low, end_row) // 16) * 16)
        for key_start in range(0, first_run_end, 16):
            running_max, running_sum, acc = _visible_keys_block(q, key_ptr, value_ptr, key_start, num_rows, query_start, kv_head, row, depth, own_start,
                                                                running_max, running_sum, acc, stride_k_token, stride_k_head, stride_v_token, stride_v_head,
                                                                scale_log2, HEAD_DIM, 16)
        for key_start in range(second_run_start, end_row, 16):
            running_max, running_sum, acc = _visible_keys_block(q, key_ptr, value_ptr, key_start, num_rows, query_start, kv_head, row, depth, own_start,
                                                                running_max, running_sum, acc, stride_k_token, stride_k_head, stride_v_token, stride_v_head,
                                                                scale_log2, HEAD_DIM, 16)
    return running_max, running_sum, acc


@triton.jit
def _merged_splits(partial_out_ptr, partial_stats_ptr, first_slot, packed, dim, HEAD_DIM: tl.constexpr, SPLITS: tl.constexpr, PACKED: tl.constexpr):
    """Every split's state, read back from L2 (``.cg``: another SM wrote it), weighted by its share of the softmax mass.

    Unrolled, so the reads of all splits are in flight together.
    """
    stats = partial_stats_ptr + first_slot * 2 * PACKED + packed
    merged_max = tl.full([PACKED], -1.0e30, tl.float32)
    for split in tl.static_range(SPLITS):
        merged_max = tl.maximum(merged_max, tl.load(stats + split * 2 * PACKED, cache_modifier=".cg"))
    merged_sum = tl.zeros([PACKED], tl.float32)
    merged = tl.zeros([PACKED, HEAD_DIM], tl.float32)
    for split in tl.static_range(SPLITS):
        weight = tl.exp2(tl.load(stats + split * 2 * PACKED, cache_modifier=".cg") - merged_max)
        merged_sum += tl.load(stats + split * 2 * PACKED + PACKED, cache_modifier=".cg") * weight
        partial = tl.load(partial_out_ptr + ((first_slot + split) * PACKED + packed[:, None]) * HEAD_DIM + dim[None, :], cache_modifier=".cg")
        merged += partial * weight[:, None]
    return merged / merged_sum[:, None]


@triton.jit
def _paged_round_attention_split_kernel(
    query_ptr, key_ptr, value_ptr, cache_ptr, block_table_ptr, out_ptr,
    query_start_ptr, prefix_len_ptr, is_round_ptr, depth_ptr, own_start_ptr, partial_out_ptr, partial_stats_ptr, arrivals_ptr,
    stride_q_token, stride_q_head, stride_k_token, stride_k_head, stride_v_token, stride_v_head, stride_o_token, stride_o_head, stride_table_row,
    stride_block_table, stride_page, stride_slot, stride_head, value_offset,
    scale_log2,
    GROUP: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_N: tl.constexpr, PAGE: tl.constexpr, UNREACHABLE_KEY: tl.constexpr,
    SPLITS: tl.constexpr, PDL: tl.constexpr,
):
    row_block = tl.program_id(0) // SPLITS
    split = tl.program_id(0) % SPLITS
    kv_head = tl.program_id(1)
    request = tl.program_id(2)
    first_row = row_block * BLOCK_R
    query_start = tl.load(query_start_ptr + request)
    num_rows = tl.load(query_start_ptr + request + 1) - query_start
    if first_row >= num_rows:
        return
    # The step's metadata and the prefix pages were written before this forward began, so the first block's loads overlap the previous kernel.
    prefix_len = tl.load(prefix_len_ptr + request)
    block_table = block_table_ptr + request.to(tl.int64) * stride_block_table
    chunk_start, chunk_end = _split_chunk(prefix_len, split, SPLITS, BLOCK_N)
    first_keys, first_values, first_ok = _prefetch_prefix_block(cache_ptr, block_table, chunk_start, chunk_end, kv_head, stride_page, stride_slot, stride_head,
                                                                value_offset, HEAD_DIM, BLOCK_N, PAGE)
    if PDL:
        gdc_wait()
        gdc_launch_dependents()
    is_round = tl.load(is_round_ptr + request) != 0
    PACKED: tl.constexpr = GROUP * BLOCK_R
    packed = tl.arange(0, PACKED)
    row = first_row + packed % BLOCK_R
    head = kv_head * GROUP + packed // BLOCK_R
    row_ok = row < num_rows
    dim = tl.arange(0, HEAD_DIM)
    token = (query_start + row).to(tl.int64)
    q = tl.load(query_ptr + token[:, None] * stride_q_token + head[:, None] * stride_q_head + dim[None, :], mask=row_ok[:, None], other=0.0)
    table = request.to(tl.int64) * stride_table_row + row
    running_max, running_sum, acc = _split_partial(q, first_keys, first_values, first_ok, key_ptr, value_ptr, cache_ptr, block_table,
                                                   query_start, num_rows, prefix_len, chunk_start, chunk_end, first_row, row, row_ok, kv_head, split,
                                                   is_round, depth_ptr, own_start_ptr, table, stride_k_token, stride_k_head, stride_v_token, stride_v_head,
                                                   stride_page, stride_slot, stride_head, value_offset, scale_log2,
                                                   HEAD_DIM, BLOCK_R, BLOCK_N, PAGE, UNREACHABLE_KEY, SPLITS, PACKED)

    tile = (request * tl.num_programs(1) + kv_head) * (tl.num_programs(0) // SPLITS) + row_block
    slot = tile * SPLITS + split
    tl.store(partial_stats_ptr + slot * 2 * PACKED + packed, running_max)
    tl.store(partial_stats_ptr + slot * 2 * PACKED + PACKED + packed, running_sum)
    tl.store(partial_out_ptr + (slot * PACKED + packed[:, None]) * HEAD_DIM + dim[None, :], acc)
    # The last split of a tile to arrive merges them all; its release-acquire add orders the other splits' stores before its loads.
    tl.debug_barrier()
    arrived = tl.atomic_add(arrivals_ptr + tile, 1, sem="acq_rel")
    if arrived == SPLITS - 1:
        out = _merged_splits(partial_out_ptr, partial_stats_ptr, tile * SPLITS, packed, dim, HEAD_DIM, SPLITS, PACKED)
        tl.store(out_ptr + token[:, None] * stride_o_token + head[:, None] * stride_o_head + dim[None, :], out.to(out_ptr.dtype.element_ty), mask=row_ok[:, None])
        tl.store(arrivals_ptr + tile, 0)


@dataclass
class SplitScratch:
    """Partial states and arrival counters for ``programs`` split programs. Made outside any cudagraph capture, which would record the
    counters' zero fill without running it; the kernel leaves them zero again."""

    partial_out: torch.Tensor
    partial_stats: torch.Tensor
    arrivals: torch.Tensor

    @classmethod
    def allocate(cls, programs: int, packed_rows: int, head_dim: int, device: torch.device) -> "SplitScratch":
        return cls(torch.empty(programs * packed_rows * head_dim, dtype=torch.float32, device=device),
                   torch.empty(programs * 2 * packed_rows, dtype=torch.float32, device=device), torch.zeros(programs, dtype=torch.int32, device=device))


def paged_round_attention_split(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, kv_cache: torch.Tensor, block_table: torch.Tensor, out: torch.Tensor,
                                query_start_loc: torch.Tensor, prefix_lens: torch.Tensor, is_round: torch.Tensor, depth: torch.Tensor, own_start: torch.Tensor,
                                num_requests: int, max_query_len: int, scale: float, splits: int, scratch: SplitScratch, block_rows: int = 16, block_keys: int = 64,
                                num_warps: int = 4, num_stages: int = 3) -> None:
    """``paged_round_attention`` with each tile's keys split ``splits`` ways over as many programs, merged by the last to finish.

    ``scratch`` holds at least ``splits`` programs for every tile of ``block_rows`` rows and one KV head.
    """
    num_kv_heads, head_dim = key.shape[1], key.shape[2]
    group = query.shape[1] // num_kv_heads
    row_blocks = triton.cdiv(max_query_len, block_rows)
    assert num_requests * num_kv_heads * row_blocks * splits <= scratch.arrivals.numel(), "split scratch too small"
    pointers = (query, key, value, kv_cache, block_table, out, query_start_loc, prefix_lens, is_round, depth, own_start,
                scratch.partial_out, scratch.partial_stats, scratch.arrivals)
    strides = (query.stride(0), query.stride(1), key.stride(0), key.stride(1), value.stride(0), value.stride(1), out.stride(0), out.stride(1), depth.stride(0),
               block_table.stride(0), kv_cache.stride(0), kv_cache.stride(2), kv_cache.stride(1), head_dim)
    constants = (group, head_dim, block_rows, block_keys, kv_cache.shape[2], UNREACHABLE, splits, use_pdl(query.shape[0]))
    _launch_split((row_blocks * splits, num_kv_heads, num_requests), pointers, strides, scale * LOG2E, constants, (num_warps, num_stages))


_COMPILED_SPLIT: dict[tuple, Any] = {}


def _launch_split(grid: tuple[int, int, int], pointers: tuple, strides: tuple, scale_log2: float, constants: tuple, launch_config: tuple[int, int]) -> None:
    """As ``_launch``, for the split kernel."""
    key = (strides, tuple(pointer.data_ptr() % 16 == 0 for pointer in pointers), tuple(pointer.dtype for pointer in pointers[:6]), constants, launch_config)
    compiled = _COMPILED_SPLIT.get(key)
    if compiled is not None:
        compiled[grid](*pointers, *strides, scale_log2, *constants)
        return
    group, head_dim, block_rows, block_keys, page, unreachable, splits, pdl = constants
    _COMPILED_SPLIT[key] = _paged_round_attention_split_kernel[grid](*pointers, *strides, scale_log2, GROUP=group, HEAD_DIM=head_dim, BLOCK_R=block_rows,
                                                                     BLOCK_N=block_keys, PAGE=page, UNREACHABLE_KEY=unreachable, SPLITS=splits, PDL=pdl,
                                                                     num_warps=launch_config[0], num_stages=launch_config[1], launch_pdl=pdl)


__all__ = ["SplitScratch", "paged_round_attention", "paged_round_attention_split"]
