"""The MLP's gate/up projection with SiLU-and-multiply in its epilogue, on quack's CuTe GEMM.

vLLM writes the gate/up projection (``rows x 2 * intermediate``) to memory and reads it back for SiLU-and-multiply:
at a 16k-row step that round trip is ~150 us a layer. quack's gated GEMM applies the SwiGLU to its fp32
accumulators and writes only the product, at cuBLAS's speed for the GEMM itself. It rounds once from fp32 where
vLLM rounds gate and up to fp16 first, so the arithmetic changes within fp16 rounding (judged by the teacher replay).
Below ``MIN_ROWS`` rows the projection stays cuBLAS, followed by a SiLU-and-multiply kernel with inductor's arithmetic
(close to, not bitwise, vLLM's compiled MLP: also judged by the teacher), except at the few rows ``small_gemm`` covers,
where the gated GEMM runs with tiles picked for them and joins that range's PDL chain.

``PLM_FUSED_SWIGLU=0`` keeps vLLM's MLP.
"""

from __future__ import annotations

import os
from typing import Any

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra import libdevice
from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait
from vllm.utils.torch_utils import direct_register_custom_op

from . import small_gemm
from .pdl import use_pdl

ENV = "PLM_FUSED_SWIGLU"
# quack's untuned tiles lose to cuBLAS on fewer rows: 4 k=10 rounds (440 rows) 3.3 against 3.2 ms a step, 16 k=4 rounds (320) 3.4 against 3.1;
# from 1280 rows on the fused GEMM wins (16 k=10 rounds 10.3 against 10.7 ms, 64 rounds 39.8 against 41.6).
MIN_ROWS = 1024
# Rows where an explicit tile beats cuBLAS plus the SiLU kernel in the engine (GPU-only step, us): k=4 1 user (20 rows) 1462 -> 1426,
# 2 users (40) 1510 -> 1462, k=10 1 user (110) 1705 -> 1692. It lost at 80 rows (128x128: +25) and 220 (128x192: +57), which stay on cuBLAS.
# (max rows, (tile_m, tile_n, pingpong) or None for cuBLAS)
SMALL_ROWS_TILES = ((48, (64, 96, True)), (96, None), (128, (128, 96, True)))
SILU_BLOCK = 1024


def _swiglu_projection(hidden_states: torch.Tensor, gate_up_weight: torch.Tensor) -> torch.Tensor:
    rows = hidden_states.shape[0]
    small_config = _small_rows_config(rows)
    if rows < MIN_ROWS and small_config is None:
        return _silu_and_mul(F.linear(hidden_states, gate_up_weight))
    from quack.gemm_interface import gemm_act

    return gemm_act(hidden_states, gate_up_weight.T, activation="swiglu", concat_layout=("B",), store_preact=False, tuned=False, config=small_config)[1]


def _small_rows_config(rows: int) -> Any:
    """The gated GEMM's tile for a few-row step (``small_gemm``'s range), or ``None`` for cuBLAS plus the SiLU kernel."""
    if not small_gemm.enabled():
        return None
    tile = next((tile for max_rows, tile in SMALL_ROWS_TILES if rows <= max_rows), None)
    if tile is None:
        return None
    from quack.gemm_config import GemmConfig

    tile_m, tile_n, pingpong = tile
    return GemmConfig(tile_m=tile_m, tile_n=tile_n, pingpong=pingpong, cluster_m=1, cluster_n=1, swap_ab=False, device_capacity=9, is_dynamic_persistent=False)


@triton.jit
def _silu_and_mul_kernel(gate_up_ptr, out_ptr, width, gate_up_stride, out_stride, BLOCK: tl.constexpr, PDL: tl.constexpr):
    if PDL:
        gdc_wait()
        gdc_launch_dependents()
    row = tl.program_id(0)
    column = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    in_row = column < width
    gate = tl.load(gate_up_ptr + row * gate_up_stride + column, mask=in_row).to(tl.float32)
    up = tl.load(gate_up_ptr + row * gate_up_stride + width + column, mask=in_row).to(tl.float32)
    # Inductor's expression for F.silu(gate) * up, fp32 with one rounding. Close to vLLM's compiled MLP but not bitwise equal inside the
    # engine (flex parity 28/30 against base0), so a change here is arithmetic class: judge it with the teacher.
    activated = gate / (libdevice.exp(-gate) + 1.0) * up
    tl.store(out_ptr + row * out_stride + column, activated.to(out_ptr.dtype.element_ty), mask=in_row)


def _silu_and_mul(gate_up: torch.Tensor) -> torch.Tensor:
    """What inductor makes of vLLM's native SiLU-and-multiply: fp32 throughout, one rounding. vLLM's CUDA kernel rounds the SiLU
    first, and with it 1-4-user steps ran 1-2% slower than vLLM's compiled MLP."""
    num_rows, width = gate_up.shape[0], gate_up.shape[1] // 2
    out = gate_up.new_empty(num_rows, width)
    _silu_and_mul_kernel[(num_rows, triton.cdiv(width, SILU_BLOCK))](gate_up, out, width, gate_up.stride(0), out.stride(0), BLOCK=SILU_BLOCK, PDL=use_pdl(num_rows),
                                                                   num_warps=4, launch_pdl=use_pdl(num_rows))
    return out


def _swiglu_projection_fake(hidden_states: torch.Tensor, gate_up_weight: torch.Tensor) -> torch.Tensor:
    return hidden_states.new_empty(hidden_states.shape[0], gate_up_weight.shape[0] // 2)


def _mlp_forward(self: Any, hidden_states: torch.Tensor) -> torch.Tensor:
    return small_gemm.linear(torch.ops.vllm.plm_swiglu_projection(hidden_states, self.gate_up_proj.weight), self.down_proj)


_FUSED_CLASSES: dict[type, type] = {}


def fuse_swiglu(decoder: torch.nn.Module) -> None:
    """Swap each decoder layer's MLP forward for the gated GEMM, unless ``PLM_FUSED_SWIGLU=0``."""
    if os.environ.get(ENV, "1") == "0":
        return
    if not hasattr(torch.ops.vllm, "plm_swiglu_projection"):
        direct_register_custom_op(op_name="plm_swiglu_projection", op_func=_swiglu_projection, fake_impl=_swiglu_projection_fake, mutates_args=[])
    small_gemm.register()
    for layer in decoder.layers:
        base = type(layer.mlp)
        layer.mlp.__class__ = _FUSED_CLASSES.setdefault(base, type(f"FusedSwiglu{base.__name__}", (base,), {"forward": _mlp_forward}))
