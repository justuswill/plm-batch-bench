"""The decoder's qkv, o and down projections on quack's GEMM at few rows, where it beats cuBLAS and chains with PDL.

At up to 256 rows every projection reads its whole weight for a handful of rows, so each GEMM is a short weight stream
whose launch, ramp and tail are a large share of its time. quack's SM90 GEMM with the weights on the 64-row MMA side (swap
AB, pingpong, no cluster) and the step's rows in one or two 16-multiple tiles streams the weights about as fast as cuBLAS
or faster (cold weights, 24 layers in a CUDA graph, us a call, cuBLAS -> quack: 20 rows qkv 6.4 -> 5.6, o 6.3 -> 5.1, down
11.2 -> 10.3; 80 rows qkv 7.1 -> 6.1, o 6.6 -> 5.4, down 13.2 -> 12.5), and it launches with PDL: it waits for the
previous kernel before its first load and lets the next one launch once its main loop ends, so with ``pdl``'s kernels
around it the layer runs as one chain. On its own, without PDL around it, it gains nothing in the engine. gate/up runs
quack's gated GEMM at these rows where that wins (``fused_swiglu``). The accumulation order differs from cuBLAS, so this
is an arithmetic change (judged by the teacher).

``PLM_SMALL_GEMM=0`` keeps cuBLAS (and turns PDL off with it).
"""

from __future__ import annotations

import os
from typing import Any

import torch
import torch.nn.functional as F
from vllm.utils.torch_utils import direct_register_custom_op

ENV = "PLM_SMALL_GEMM"
# GPU-only step at 320 rows (k=4, 16 users) is 2.43 against 2.71 ms on cuBLAS against quack; up to 256 rows quack wins with PDL.
MAX_ROWS = 256
MIN_TOKEN_TILE = 32
MAX_TOKEN_TILE = 256
# Two row tiles double the CTAs: worth it for the 2048-output o and down projections from 65 rows (110 rows, o: 6.5 against 5.9 us,
# down 14.3 against 12.6) and for every projection from 129 rows (qkv at 160 rows: 8.6 against 7.5 us, 220 rows: 11.0 against 9.0).
SPLIT_ROWS_MAX_OUTPUTS = 2048
SPLIT_ROWS_MIN_ROWS = 129


def enabled() -> bool:
    return os.environ.get(ENV, "1") != "0"


def _token_tile(rows: int, outputs: int) -> int:
    if rows >= SPLIT_ROWS_MIN_ROWS or (rows > 64 and outputs <= SPLIT_ROWS_MAX_OUTPUTS):
        rows = -(-rows // 2)
    return min(MAX_TOKEN_TILE, max(MIN_TOKEN_TILE, -(-rows // 16) * 16))


def _config(rows: int, outputs: int) -> Any:
    from quack.gemm_config import GemmConfig

    return GemmConfig(tile_m=64, tile_n=_token_tile(rows, outputs), pingpong=True, cluster_m=1, cluster_n=1, swap_ab=True, device_capacity=9,
                      is_dynamic_persistent=False)


def _small_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    rows = x.shape[0]
    if rows == 0 or rows > MAX_ROWS:
        return F.linear(x, weight)
    from quack.gemm_interface import gemm_tuned

    out = x.new_empty(rows, weight.shape[0])
    gemm_tuned.fn(x, weight.T, out, config=_config(rows, weight.shape[0]), split_k=1)
    return out


def _small_linear_fake(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x.new_empty(x.shape[0], weight.shape[0])


def register() -> None:
    if not hasattr(torch.ops.vllm, "plm_small_linear"):
        direct_register_custom_op(op_name="plm_small_linear", op_func=_small_linear, fake_impl=_small_linear_fake, mutates_args=[])


def linear(x: torch.Tensor, layer: Any) -> torch.Tensor:
    """``layer(x)`` for a bias-free unquantized vLLM linear, through quack at few rows when enabled."""
    if enabled():
        return torch.ops.vllm.plm_small_linear(x, layer.weight)
    return layer(x)[0]
