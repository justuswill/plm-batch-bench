"""The keys a step writes, under each request's round mask, merged with FlashAttention's prefix half.

Every row of a request sees all of its request's keys before the request's offset, so that half needs no
mask and FlashAttention reads it (``split_attention``). This kernel does the rest in one launch per layer: each
request's rows against the keys of its own step rows, under the PTP round mask (a verify row ``i`` sees
step keys ``0..i``; a hypothesis row sees step keys ``0..depth`` and its own block up to itself) or causally
for a request outside a round, then merges the result with the prefix half by log-sum-exp and writes the
layer output. The query heads that share a KV head are packed into one tile, so the step's keys are read
once per KV head.
"""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait

from .mask import UNREACHABLE
from .pdl import use_pdl

LOG2E = 1.4426950408889634


@triton.jit
def _visible_keys_block(q, key_ptr, value_ptr, key_start, num_rows, query_start, kv_head, row, depth, own_start,
                        running_max, running_sum, acc, stride_k_token, stride_k_head, stride_v_token, stride_v_head, scale_log2,
                        HEAD_DIM: tl.constexpr, BLOCK_N: tl.constexpr):
    dim = tl.arange(0, HEAD_DIM)
    key_index = key_start + tl.arange(0, BLOCK_N)
    key_ok = key_index < num_rows
    key_token = (query_start + key_index).to(tl.int64)
    keys = tl.load(key_ptr + key_token[:, None] * stride_k_token + kv_head * stride_k_head + dim[None, :], mask=key_ok[:, None], other=0.0)
    scores = tl.dot(q, tl.trans(keys)) * scale_log2
    in_round = (key_index[None, :] <= depth[:, None]) | ((key_index[None, :] >= own_start[:, None]) & (key_index[None, :] <= row[:, None]))
    scores = tl.where(in_round & key_ok[None, :], scores, float("-inf"))
    new_max = tl.maximum(running_max, tl.max(scores, 1))
    alpha = tl.exp2(running_max - new_max)
    probs = tl.exp2(scores - new_max[:, None])
    values = tl.load(value_ptr + key_token[:, None] * stride_v_token + kv_head * stride_v_head + dim[None, :], mask=key_ok[:, None], other=0.0)
    acc = acc * alpha[:, None] + tl.dot(probs.to(values.dtype), values)
    return new_max, running_sum * alpha + tl.sum(probs, 1), acc


@triton.jit
def _merged_with_prefix(step_out, step_lse_log2, prefix_out_ptr, prefix_lse_ptr, token, head, row_ok, stride_p_token, stride_p_head, stride_lse_head,
                        HEAD_DIM: tl.constexpr):
    """Both halves weighted by their share of the softmax mass; FlashAttention's log-sum-exp is natural, this kernel's is in log2 units."""
    dim = tl.arange(0, HEAD_DIM)
    prefix_lse_log2 = tl.load(prefix_lse_ptr + head.to(tl.int64) * stride_lse_head + token, mask=row_ok, other=0.0) * 1.4426950408889634
    prefix_out = tl.load(prefix_out_ptr + token[:, None] * stride_p_token + head[:, None] * stride_p_head + dim[None, :], mask=row_ok[:, None], other=0.0)
    merged_max = tl.maximum(step_lse_log2, prefix_lse_log2)
    step_weight = tl.exp2(step_lse_log2 - merged_max)
    prefix_weight = tl.exp2(prefix_lse_log2 - merged_max)
    return (step_out * step_weight[:, None] + prefix_out.to(tl.float32) * prefix_weight[:, None]) / (step_weight + prefix_weight)[:, None]


# The log-sum-exp's row stride is the step's token count: left unspecialized, so one compiled kernel serves every step.
@triton.jit(do_not_specialize=["stride_lse_head"])
def _round_attention_kernel(
    query_ptr, key_ptr, value_ptr, prefix_out_ptr, prefix_lse_ptr, out_ptr,
    query_start_ptr, prefix_len_ptr, is_round_ptr, depth_ptr, own_start_ptr,
    stride_q_token, stride_q_head, stride_k_token, stride_k_head, stride_v_token, stride_v_head,
    stride_p_token, stride_p_head, stride_lse_head, stride_o_token, stride_o_head, stride_table_row,
    scale_log2,
    GROUP: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_N: tl.constexpr, UNREACHABLE_KEY: tl.constexpr, ROUNDS_ONLY: tl.constexpr,
    PDL: tl.constexpr,
):
    if PDL:
        gdc_wait()
        gdc_launch_dependents()
    request = tl.program_id(0)
    first_row = tl.program_id(1) * BLOCK_R
    kv_head = tl.program_id(2)
    query_start = tl.load(query_start_ptr + request)
    num_rows = tl.load(query_start_ptr + request + 1) - query_start
    is_round = tl.load(is_round_ptr + request) != 0
    if first_row >= num_rows:
        return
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

    table = request.to(tl.int64) * stride_table_row + row
    depth = tl.where(is_round, tl.load(depth_ptr + table, mask=row_ok & is_round, other=0).to(tl.int32), row)
    own_start = tl.where(is_round, tl.load(own_start_ptr + table, mask=row_ok & is_round, other=UNREACHABLE_KEY).to(tl.int32), UNREACHABLE_KEY)

    # Keys come in two runs: 0..depth (the verify rows, or everything up to a causal row) and the own blocks.
    # The gap between them is masked for every row of the tile, so it is skipped rather than loaded.
    end_row = tl.minimum(first_row + BLOCK_R, num_rows)
    depth_end = tl.max(tl.where(row_ok, depth, 0)) + 1
    first_run_end = tl.minimum(tl.cdiv(depth_end, BLOCK_N) * BLOCK_N, end_row)
    own_low = tl.min(tl.where(row_ok, own_start, UNREACHABLE_KEY))
    second_run_start = tl.maximum(first_run_end, (tl.minimum(own_low, end_row) // BLOCK_N) * BLOCK_N)

    running_max = tl.full([GROUP * BLOCK_R], -1.0e30, tl.float32)
    running_sum = tl.zeros([GROUP * BLOCK_R], tl.float32)
    acc = tl.zeros([GROUP * BLOCK_R, HEAD_DIM], tl.float32)
    for key_start in range(0, first_run_end, BLOCK_N):
        running_max, running_sum, acc = _visible_keys_block(q, key_ptr, value_ptr, key_start, num_rows, query_start, kv_head, row, depth, own_start,
                                                            running_max, running_sum, acc, stride_k_token, stride_k_head, stride_v_token, stride_v_head,
                                                            scale_log2, HEAD_DIM, BLOCK_N)
    for key_start in range(second_run_start, end_row, BLOCK_N):
        running_max, running_sum, acc = _visible_keys_block(q, key_ptr, value_ptr, key_start, num_rows, query_start, kv_head, row, depth, own_start,
                                                            running_max, running_sum, acc, stride_k_token, stride_k_head, stride_v_token, stride_v_head,
                                                            scale_log2, HEAD_DIM, BLOCK_N)

    step_out = acc / running_sum[:, None]
    if tl.load(prefix_len_ptr + request) > 0:
        step_out = _merged_with_prefix(step_out, running_max + tl.log2(running_sum), prefix_out_ptr, prefix_lse_ptr, token, head, row_ok,
                                       stride_p_token, stride_p_head, stride_lse_head, HEAD_DIM)
    tl.store(out_ptr + token[:, None] * stride_o_token + head[:, None] * stride_o_head + dim[None, :], step_out.to(out_ptr.dtype.element_ty), mask=row_ok[:, None])


def round_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, prefix_out: torch.Tensor, prefix_lse: torch.Tensor, out: torch.Tensor,
                    query_start_loc: torch.Tensor, prefix_lens: torch.Tensor, is_round: torch.Tensor, depth: torch.Tensor, own_start: torch.Tensor,
                    num_requests: int, max_query_len: int, scale: float, block_rows: int = 16, block_keys: int = 16, rounds_only: bool = False) -> None:
    """``out[t] = softmax`` over request ``r``'s prefix (``prefix_out``/``prefix_lse``) and its step keys under the round mask.

    ``query``, ``key``, ``value``, ``out``: ``[tokens, heads, head_dim]``; ``prefix_lse``: ``[heads, tokens]``;
    ``is_round``/``depth``/``own_start``: ``BatchedRoundMask``'s tables, indexed by the request's row in the batch.
    ``rounds_only`` leaves the rows of every request outside a round as they are.
    """
    num_kv_heads, head_dim = key.shape[1], key.shape[2]
    pointers = (query, key, value, prefix_out, prefix_lse, out, query_start_loc, prefix_lens, is_round, depth, own_start)
    strides = (query.stride(0), query.stride(1), key.stride(0), key.stride(1), value.stride(0), value.stride(1),
               prefix_out.stride(0), prefix_out.stride(1), prefix_lse.stride(0), out.stride(0), out.stride(1), depth.stride(0))
    constants = (query.shape[1] // num_kv_heads, head_dim, block_rows, block_keys, UNREACHABLE, rounds_only, use_pdl(query.shape[0]))
    grid = (num_requests, triton.cdiv(max_query_len, block_rows), num_kv_heads)
    _launch(grid, pointers, strides, scale * LOG2E, constants)


_COMPILED: dict[tuple, Any] = {}


def _launch(grid: tuple[int, int, int], pointers: tuple, strides: tuple, scale_log2: float, constants: tuple) -> None:
    """Launch through the compiled kernel once its specialization is known: Triton's own launch path costs ~15 us a layer.

    The key holds what Triton specializes on -- strides other than the log-sum-exp's, pointer alignment, the constexprs and dtypes.
    """
    key = (strides[:8] + strides[9:], tuple(pointer.data_ptr() % 16 == 0 for pointer in pointers), tuple(pointer.dtype for pointer in pointers[:6]), constants)
    compiled = _COMPILED.get(key)
    if compiled is not None:
        compiled[grid](*pointers, *strides, scale_log2, *constants)
        return
    group, head_dim, block_rows, block_keys, unreachable, rounds_only, pdl = constants
    _COMPILED[key] = _round_attention_kernel[grid](*pointers, *strides, scale_log2, GROUP=group, HEAD_DIM=head_dim, BLOCK_R=block_rows, BLOCK_N=block_keys,
                                                   UNREACHABLE_KEY=unreachable, ROUNDS_ONLY=rounds_only, PDL=pdl, num_warps=4, launch_pdl=pdl)


__all__ = ["round_attention"]
