"""``torch.topk(x, k, dim=-1)`` of a few half-precision rows as Triton sorts, with torch's exact output.

CUDA's topk selects by radix keys where every NaN ranks highest and +0 above -0: the values above the ``k``-th in index
order, then those equal to it. Its radix sort then orders them stably by keys where -0 equals +0 and NaNs rank by their
bits, so a negative NaN comes last (up to ``SMALL_SORT`` values torch sorts with an unstable bitonic network instead, which
this does not follow). Sorting by the key ``(selection key, -index)`` gives that selection and, without NaNs or a -0 and +0
above the ``k``-th, that order; otherwise a second sort restores torch's. Each row is cut into chunks of ``CHUNK`` columns;
one program per chunk keeps the chunk's ``k`` best keys, and one program per row sorts those candidates, which hold the row's
``k`` best. At the iterate decode's shapes for one round (``(10, 786)`` and ``(10, 8192)``, ``k = 128``) torch's radix select
and sort are ~50 us of mostly launch-bound passes. For many rows torch is faster (``MAX_ROWS``).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

CHUNK = 1024
MAX_ROWS = 64
MAX_COLUMNS = 1 << 16
SMALL_SORT = 32
MAX_CANDIDATES = 1 << 14


@triton.jit
def _chunk_best_kernel(x_ptr, keys_ptr, values_ptr, indices_ptr, n, stride_x, K: tl.constexpr, CHUNK: tl.constexpr, CANDIDATES: tl.constexpr,
                       FINAL: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    chunk = tl.program_id(1)
    column = chunk * CHUNK + tl.arange(0, CHUNK)
    bits = tl.load(x_ptr + row * stride_x + column, mask=column < n, other=float("-inf")).to(tl.int16, bitcast=True).to(tl.int64) & 0xFFFF
    ordered = tl.where((bits & 0x7FFF) > 0x7C00, 0xFFFF, _radix_key(bits))
    ranked = tl.sort((ordered << 16) | (0xFFFF - column), descending=True)
    rank = tl.arange(0, CHUNK)
    if FINAL:
        _store_best(x_ptr, values_ptr, indices_ptr, row, stride_x, ranked, rank, K)
    else:
        tl.store(keys_ptr + row * CANDIDATES + chunk * K + rank, ranked, mask=rank < K)


@triton.jit
def _radix_key(bits):
    # Half-precision bits to an unsigned key ordered like the values: flip all bits of negatives, set the sign bit of the rest.
    return tl.where(bits >= 0x8000, bits ^ 0xFFFF, bits | 0x8000)


@triton.jit
def _bit_or(a, b):
    return a | b


@triton.jit
def _store_best(x_ptr, values_ptr, indices_ptr, row, stride_x, ranked, rank, K: tl.constexpr):
    top = rank < K
    ranked = _torch_order(x_ptr, row, stride_x, ranked, top)
    index = 0xFFFF - (ranked & 0xFFFF)
    tl.store(indices_ptr + row * K + rank, index, mask=top)
    tl.store(values_ptr + row * K + rank, tl.load(x_ptr + row * stride_x + index, mask=top), mask=top)


@triton.jit
def _torch_order(x_ptr, row, stride_x, ranked, top):
    selected = ranked >> 16
    kinds = tl.reduce(tl.where(top, (selected == 0xFFFF).to(tl.int32) * 4 | (selected == 0x8000).to(tl.int32) * 2 | (selected == 0x7FFF).to(tl.int32), 0), 0, _bit_or)
    # Only a NaN, or a -0 with a +0, can be out of torch's order; the second sort is exact for any row.
    if ((kinds & 4) != 0) | ((kinds & 3) == 3):
        kth = tl.min(tl.where(top, selected, 0xFFFF), axis=0)
        index = 0xFFFF - (ranked & 0xFFFF)
        bits = tl.load(x_ptr + row * stride_x + index, mask=top, other=0).to(tl.int16, bitcast=True).to(tl.int64) & 0xFFFF
        sort_key = _radix_key(tl.where(bits == 0x8000, 0, bits))
        gathered_first = (selected > kth).to(tl.int64)
        ranked = tl.sort(tl.where(top, (sort_key << 17) | (gathered_first << 16) | (ranked & 0xFFFF), -1), descending=True)
    return ranked


@triton.jit
def _merge_best_kernel(x_ptr, keys_ptr, values_ptr, indices_ptr, stride_x, K: tl.constexpr, CANDIDATES: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    rank = tl.arange(0, CANDIDATES)
    ranked = tl.sort(tl.load(keys_ptr + row * CANDIDATES + rank), descending=True)
    _store_best(x_ptr, values_ptr, indices_ptr, row, stride_x, ranked, rank, K)


def exact_topk(x: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``(values, indices)`` equal to ``torch.topk(x, k, dim=-1)`` for a 2-D float16 ``x`` with unit column stride (see ``supports``)."""
    rows, n = x.shape
    chunks = triton.cdiv(n, CHUNK)
    candidates = triton.next_power_of_2(chunks * k)
    values = torch.empty(rows, k, dtype=x.dtype, device=x.device)
    indices = torch.empty(rows, k, dtype=torch.int64, device=x.device)
    if chunks == 1:
        _chunk_best_kernel[(rows, 1)](x, indices, values, indices, n, x.stride(0), K=k, CHUNK=CHUNK, CANDIDATES=candidates, FINAL=True, num_warps=4)
        return values, indices
    # Keys are non-negative, so -1 pads the candidates past the chunks' to a power of two and never ranks.
    keys = torch.full((rows, candidates), -1, dtype=torch.int64, device=x.device) if candidates > chunks * k else torch.empty(rows, candidates, dtype=torch.int64, device=x.device)
    _chunk_best_kernel[(rows, chunks)](x, keys, values, indices, n, x.stride(0), K=k, CHUNK=CHUNK, CANDIDATES=candidates, FINAL=False, num_warps=4)
    _merge_best_kernel[(rows,)](x, keys, values, indices, x.stride(0), K=k, CANDIDATES=candidates, num_warps=4 if candidates <= 1024 else 8)
    return values, indices


def supports(x: torch.Tensor, k: int) -> bool:
    return (x.dim() == 2 and x.dtype == torch.float16 and x.is_cuda and x.stride(1) == 1 and x.shape[0] <= MAX_ROWS
            and SMALL_SORT < k <= min(x.shape[1], CHUNK) and x.shape[1] <= MAX_COLUMNS and k & (k - 1) == 0
            and triton.next_power_of_2(triton.cdiv(x.shape[1], CHUNK) * k) <= MAX_CANDIDATES)


__all__ = ["exact_topk", "supports"]
