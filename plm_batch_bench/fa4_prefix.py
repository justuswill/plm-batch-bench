"""FlashAttention 4's paged forward over each request's prefix, optionally launched with programmatic dependent launch (PDL).

vLLM launches the Hopper kernel without PDL, so at few rows it broke the forward's PDL chain (``pdl``) on every layer: the kernel
before it drained before its prologue (barrier setup, descriptor prefetch) could start. With PDL, only its load warp waits for the
previous kernel: every global read of the kernel is that warp's (Q, K, V), and the MMA warps see data only through it. It does not
signal its own dependents early: with that and a PDL launch of the split-KV combine, one user at 64k lost the gain (2.66 -> 2.71 ms).
PDL is not in vLLM's compile key, so the PDL kernel gets a compile cache of its own, and so does ``fa4_offset``'s softmax.

The split-KV combine runs as one batch of all the step's rows. vLLM's varlen combine launches a grid of every row of the step
for each request, and all but one request's share of it exits at once: quadratic in the requests. A row's combine needs no
request boundaries, so the batched kernel over a single batch computes the same rows, bit for bit, in a grid of one row set:
k=5 at 64k, 20 requests (4 splits) 18.7 -> 8.4 us a layer; at 16k, 55 requests (2 splits) 111 -> 12.9 us, 111 requests 447 -> 24.5.
"""

from __future__ import annotations

import functools
from typing import Any

import torch

from . import fa4_offset

_PDL = [False]
_CACHES: dict[tuple[bool, bool], Any] = {}
_CLASSES: dict[bool, type] = {}


def forward(query: torch.Tensor, key_cache: torch.Tensor, value_cache: torch.Tensor, query_start: torch.Tensor, key_lens: torch.Tensor, max_seqlen_q: int,
            max_seqlen_k: int, page_table: torch.Tensor, scale: float, tile_mn: tuple[int, int], num_splits: int, pdl: bool) -> tuple[torch.Tensor, torch.Tensor]:
    from vllm.vllm_flash_attn.cute.cache_utils import JITCache

    interface = _patched_interface()
    offset_softmax = fa4_offset.enabled()
    interface.FlashAttentionForwardSm90 = _CLASSES[offset_softmax]
    interface._flash_attn_fwd.compile_cache = _CACHES.setdefault((pdl, offset_softmax), JITCache())
    _PDL[0] = pdl
    out, lse = interface._flash_attn_fwd(query, key_cache, value_cache, cu_seqlens_q=query_start, seqused_k=key_lens, max_seqlen_q=max_seqlen_q,
                                         max_seqlen_k=max_seqlen_k, page_table=page_table, softmax_scale=scale, causal=False, tile_mn=tile_mn, return_lse=True,
                                         num_splits=num_splits)[:2]
    return out, lse


def _patched_interface() -> Any:
    import cutlass.cute as cute
    from cutlass import const_expr
    from vllm.vllm_flash_attn.cute import interface

    if _CLASSES:
        return interface
    _CACHES[False, False] = interface._flash_attn_fwd.compile_cache
    vllm_forward = interface.FlashAttentionForwardSm90

    class FlashAttentionForwardSm90Pdl(vllm_forward):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.pdl = _PDL[0]

        def kernel(self, *args: Any, **kwargs: Any) -> Any:
            launcher = vllm_forward.kernel(self, *args, **kwargs)
            return _PdlLauncher(launcher) if self.pdl else launcher

        @cute.jit
        def load(self, *args: Any, **kwargs: Any) -> None:
            if const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()
            vllm_forward.load(self, *args, **kwargs)

    _CLASSES[False] = FlashAttentionForwardSm90Pdl
    _CLASSES[True] = fa4_offset.offset_softmax_class(FlashAttentionForwardSm90Pdl)
    interface._flash_attn_fwd_combine = _combine_as_one_batch(interface._flash_attn_fwd_combine)
    return interface


def _combine_as_one_batch(vllm_combine: Any) -> Any:
    # wraps keeps vLLM's JIT cache on the replacement (the combine finds it through the module attribute this replaces) and the original as __wrapped__.
    @functools.wraps(vllm_combine)
    def combine(out_partial: torch.Tensor, lse_partial: torch.Tensor, out: torch.Tensor, lse: torch.Tensor | None = None,
                cu_seqlens: torch.Tensor | None = None, seqused: torch.Tensor | None = None, **kwargs: Any) -> None:
        if cu_seqlens is None or seqused is not None or kwargs.get("num_splits_dynamic_ptr") is not None:
            return vllm_combine(out_partial, lse_partial, out, lse, cu_seqlens, seqused, **kwargs)
        return vllm_combine(out_partial.unsqueeze(1), lse_partial.unsqueeze(1), out.unsqueeze(0), None if lse is None else lse.unsqueeze(0), **kwargs)

    return combine


class _PdlLauncher:
    def __init__(self, launcher: Any) -> None:
        self.launcher = launcher

    def launch(self, **kwargs: Any) -> Any:
        return self.launcher.launch(**kwargs, use_pdl=True)


__all__ = ["forward"]
