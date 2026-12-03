"""Probe variants of ``fa4_offset``'s softmax against FlashAttention 4's, sustained and power-capped (diagnosis only).

    python scripts/diag/offset_variants.py --cell 5:64:16384 --variants offset stages3 poly4 --repeats 2

Every variant is a subclass of the offset-softmax class with its own JIT cache. ``base`` is FlashAttention 4's own softmax. For each
variant it prints the largest |difference| of output and LSE from ``base`` and the first user's output error against fp32, then the
round-robin sustained µs per call, KV TB/s, pJ per KV byte and NVML clock and power.
- ``offset``: the product class;
- ``stages<N>``: N K/V pipeline stages instead of 2 (the K stage is held until a block's offset check);
- ``poly<N>``: every N-th exponential as a degree-3 polynomial on the FMA pipe instead of MUFU;
- ``fake<N>``: timing probe, wrong results: every N-th exponential replaced by one FFMA (``fake1``: no MUFU at all).
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from kernel_driver import NvmlSampler, graph_of  # noqa: E402
from prefix_roofline import HEAD_DIM, KV_BYTES_PER_TOKEN, build_cell, fa4_call, first_user_error  # noqa: E402

from plm_batch_bench import fa4_prefix  # noqa: E402
from plm_batch_bench.split_attention import fa4_tile  # noqa: E402


def stages_variant(offset_class: type, stages: int) -> type:
    class Stages(offset_class):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.num_stages = stages

    return Stages


def poly_variant(offset_class: type, every: int) -> type:
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32
    from quack import layout_utils

    from vllm.vllm_flash_attn.cute import utils

    @cute.jit
    def ex2_clamped(x: Float32) -> Float32:
        # The emulation wraps above 127; clamped, an overflowing block still fails the offset check.
        return utils.ex2_emulation(cute.arch.fmin(x, Float32(127.0)))

    class Poly(offset_class):
        @cute.jit
        def exponentiate_at_offset(self, acc_S: cute.Tensor, softmax: Any) -> cute.Tensor:
            acc_S_mn = layout_utils.reshape_acc_to_mn(acc_S)
            block_sum = cute.make_rmem_tensor_like(softmax.row_sum, Float32)
            for r in cutlass.range_constexpr(cute.size(softmax.row_max)):
                offset = softmax.row_max[r] * softmax.scale_log2
                for i in cutlass.range_constexpr(cute.size(acc_S_mn, mode=[1])):
                    x = acc_S_mn[r, i] * softmax.scale_log2 - offset
                    if cutlass.const_expr(i % every == every - 1):
                        acc_S_mn[r, i] = ex2_clamped(x)
                    else:
                        acc_S_mn[r, i] = cute.math.exp2(x, fastmath=True)
                block_sum[r] = utils.fadd_reduce(acc_S_mn[r, None].load(), init_val=None, arch=80)
            return block_sum

    return Poly


def fake_exp_variant(offset_class: type, every: int) -> type:
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32
    from quack import layout_utils

    from vllm.vllm_flash_attn.cute import utils

    class FakeExp(offset_class):
        @cute.jit
        def exponentiate_at_offset(self, acc_S: cute.Tensor, softmax: Any) -> cute.Tensor:
            acc_S_mn = layout_utils.reshape_acc_to_mn(acc_S)
            block_sum = cute.make_rmem_tensor_like(softmax.row_sum, Float32)
            for r in cutlass.range_constexpr(cute.size(softmax.row_max)):
                offset = softmax.row_max[r] * softmax.scale_log2
                for i in cutlass.range_constexpr(cute.size(acc_S_mn, mode=[1])):
                    x = acc_S_mn[r, i] * softmax.scale_log2 - offset
                    if cutlass.const_expr(i % every == every - 1):
                        acc_S_mn[r, i] = x * Float32(1e-6) + Float32(1e-3)
                    else:
                        acc_S_mn[r, i] = cute.math.exp2(x, fastmath=True)
                block_sum[r] = utils.fadd_reduce(acc_S_mn[r, None].load(), init_val=None, arch=80)
            return block_sum

    return FakeExp


def variant_class(name: str) -> type | None:
    offset_class = fa4_prefix._CLASSES[True]
    if name == "offset":
        return offset_class
    if match := re.fullmatch(r"stages(\d+)", name):
        return stages_variant(offset_class, int(match[1]))
    if match := re.fullmatch(r"fake(\d+)", name):
        return fake_exp_variant(offset_class, int(match[1]))
    if match := re.fullmatch(r"poly(\d+)", name):
        return poly_variant(offset_class, int(match[1]))
    if match := re.fullmatch(r"poly(\d+)stages(\d+)", name):
        return stages_variant(poly_variant(offset_class, int(match[1])), int(match[2]))
    raise ValueError(name)


def variant_call(cell: dict, name: str, tile: tuple[int, int]) -> Callable[[], tuple[torch.Tensor, torch.Tensor]]:
    """``fa4_call`` with the variant's class and cache in place of the offset softmax's while it is built and captured."""
    from vllm.vllm_flash_attn.cute.cache_utils import JITCache

    config = f"{tile[0]}x{tile[1]}"
    if name == "base":
        return fa4_call(cell, config, HEAD_DIM ** -0.5)
    fa4_prefix._patched_interface()
    cls, cache = variant_class(name), JITCache()
    inner = fa4_call(cell, "o" + config, HEAD_DIM ** -0.5)

    def call() -> tuple[torch.Tensor, torch.Tensor]:
        saved = fa4_prefix._CLASSES[True], fa4_prefix._CACHES.get((False, True))
        fa4_prefix._CLASSES[True], fa4_prefix._CACHES[False, True] = cls, cache
        try:
            return inner()
        finally:
            fa4_prefix._CLASSES[True] = saved[0]
            fa4_prefix._CACHES[False, True] = saved[1]
    return call


def sustained(graph: torch.cuda.CUDAGraph, seconds: float, sampler: NvmlSampler) -> float:
    replays = 0
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    with sampler:
        torch.cuda.synchronize()
        began = time.perf_counter()
        start.record()
        while time.perf_counter() - began < seconds:
            for _ in range(8):
                graph.replay()
            replays += 8
            torch.cuda.synchronize()
        end.record()
        torch.cuda.synchronize()
    return start.elapsed_time(end) / replays


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell", default="5:64:16384")
    parser.add_argument("--variants", nargs="+", default=["offset"])
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--iters", type=int, default=4)
    args = parser.parse_args()
    k, users, context = (int(part) for part in args.cell.split(":"))
    cell = build_cell(k, users, context, 128, torch.device("cuda"))
    tile = fa4_tile(cell["width"] * 4)
    graphs, outputs = {}, {}
    for name in ["base", *args.variants]:
        call = variant_call(cell, name, tile)
        outputs[name] = [tensor.clone() for tensor in call()]
        graphs[name] = graph_of(call, args.iters)
        print(f"{args.cell} {name:>12}: |out - base| {(outputs[name][0] - outputs['base'][0]).abs().max().item():.2e}  "
              f"|lse - base| {(outputs[name][1] - outputs['base'][1]).abs().max().item():.2e}  "
              f"err vs fp32 {first_user_error(cell, outputs[name][0], HEAD_DIM ** -0.5):.2e}", flush=True)
    kv_bytes = users * context * KV_BYTES_PER_TOKEN
    sampler = NvmlSampler(0.01)
    for repeat in range(args.repeats):
        for name, graph in graphs.items():
            per_call_us = 1e3 * sustained(graph, args.seconds, sampler) / (args.iters * cell["copies"])
            print(f"{args.cell} {name:>12} repeat {repeat}: {per_call_us:8.1f} us  {kv_bytes / per_call_us / 1e6:5.2f} TB/s  "
                  f"{sampler.median_power() * per_call_us / kv_bytes * 1e6:6.1f} pJ/KV-byte  {sampler.summary()}", flush=True)


if __name__ == "__main__":
    main()
