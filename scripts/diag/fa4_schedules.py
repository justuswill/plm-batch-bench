"""A/B of FA4 SM90 consumer schedules (fa4_variants.py) on the prefix-attention microbenchmark cells.

    python scripts/diag/fa4_schedules.py check --cells 5:64:16384 5:1:65536 --schedules vllm pipelined-3stage-nosched
    python scripts/diag/fa4_schedules.py sustain --cells 7:16:16384 --schedules vllm grouped@256x128 --ar --seconds 3 --repeats 3
    python scripts/diag/fa4_schedules.py profile --cells 5:64:16384 --schedules vllm pipelined      # under ncu --profile-from-start off

A schedule is ``NAME[@TILE]``: a fa4_variants schedule, on the engine's tile for k unless ``@TILE`` (or ``--tile``) says otherwise.

``check`` prints, per schedule, the largest |difference| of output and LSE against ``vllm`` and the first user's error against fp32.
``sustain`` replays CUDA graphs of each schedule (and AR's FA3 decode with ``--ar``) round-robin for ``--seconds`` each and prints µs per
call, KV TB/s, pJ per KV byte and NVML's SM clock and power. ``profile`` runs one call of each between cudaProfilerStart/Stop.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Callable

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from kernel_driver import NvmlSampler, graph_of  # noqa: E402
from prefix_roofline import KV_BYTES_PER_TOKEN, build_cell, fa3_call, fa4_call, first_user_error  # noqa: E402

import fa4_variants  # noqa: E402

SCALE = 64 ** -0.5


def tile_of(k: int) -> str:
    return "64x128" if k <= 3 else "192x128" if k in (6, 8, 9) else "128x128"


def schedule_calls(cell: dict, schedules: list[str], tile: str) -> dict[str, Callable]:
    """One call per ``SCHEDULE[@TILE]`` (the tile defaults to ``tile``)."""
    calls = {}
    for name in schedules:
        schedule, _, own_tile = name.partition("@")
        fa4_variants.activate(schedule)
        calls[name] = fa4_call(cell, own_tile or tile, SCALE)
        calls[name]()
    return calls


def activate(name: str) -> None:
    fa4_variants.activate(name.partition("@")[0])


def check(cell: dict, schedules: list[str], tile: str) -> None:
    outputs = {}
    for schedule, call in schedule_calls(cell, schedules, tile).items():
        activate(schedule)
        out, lse = call()
        torch.cuda.synchronize()
        outputs[schedule] = (out.clone(), lse.clone(), first_user_error(cell, out, SCALE))
    reference = outputs[schedules[0]]
    for schedule, (out, lse, error) in outputs.items():
        out_diff = (out.float() - reference[0].float()).abs().max().item()
        lse_diff = (lse - reference[1]).abs().max().item() if lse.shape == reference[1].shape else float("nan")
        print(f"{schedule:>18}: max |out - {schedules[0]}| {out_diff:.3g}  max |lse diff| {lse_diff:.3g}  fp32 error {error:.2e}  "
              f"finite {bool(torch.isfinite(out).all())}", flush=True)


def sustain(cell: dict, schedules: list[str], tile: str, with_ar: bool, seconds: float, repeats: int, iters: int) -> None:
    graphs = {}
    for schedule, call in schedule_calls(cell, schedules, tile).items():
        activate(schedule)
        graphs[schedule] = graph_of(call, iters)
    if with_ar:
        graphs["ar"] = graph_of(fa3_call(cell, SCALE, decode=True), iters)
    kv_bytes = cell["users"] * cell["context"] * KV_BYTES_PER_TOKEN
    sampler = NvmlSampler(0.01)
    for repeat in range(repeats):
        for name, graph in graphs.items():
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
            per_call_us = 1e3 * start.elapsed_time(end) / (replays * iters * cell["copies"])
            print(f"{name:>18} repeat {repeat}: {per_call_us:8.1f} us  {kv_bytes / per_call_us / 1e6:5.2f} TB/s  "
                  f"{sampler.median_power() * per_call_us / kv_bytes * 1e6:6.1f} pJ/KV-byte  {sampler.summary()}", flush=True)


def profile(cell: dict, schedules: list[str], tile: str, spec: str) -> None:
    calls = schedule_calls(cell, schedules, tile)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    for schedule, call in calls.items():
        activate(schedule)
        torch.cuda.nvtx.range_push(f"{spec}/{schedule}")
        call()
        torch.cuda.synchronize()
        torch.cuda.nvtx.range_pop()
    torch.cuda.cudart().cudaProfilerStop()
    print(f"profiled {spec}: {' '.join(schedules)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["check", "sustain", "profile"])
    parser.add_argument("--cells", nargs="+", default=["5:64:16384"])
    parser.add_argument("--schedules", nargs="+", default=["vllm", "pipelined"])
    parser.add_argument("--tile", help="FA4 tile (default: the engine's tile for k)")
    parser.add_argument("--ar", action="store_true", help="sustain: also AR's FA3 decode over the same keys")
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--iters", type=int, default=4)
    parser.add_argument("--copies", type=int, help="profile: KV copies per call (default 1)")
    args = parser.parse_args()
    for spec in args.cells:
        k, users, context = (int(part) for part in spec.split(":"))
        cell = build_cell(k, users, context, 128, torch.device("cuda"))
        if args.mode == "profile":
            cell["copies"] = args.copies or 1
        tile = args.tile or tile_of(k)
        print(f"cell {spec} tile {tile} copies {cell['copies']}", flush=True)
        if args.mode == "check":
            check(cell, args.schedules, tile)
        elif args.mode == "sustain":
            sustain(cell, args.schedules, tile, args.ar, args.seconds, args.repeats, args.iters)
        else:
            profile(cell, args.schedules, tile, spec)
        del cell
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
