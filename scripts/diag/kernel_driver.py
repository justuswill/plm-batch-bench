"""Drives the prefix-attention kernels of scripts/prefix_roofline.py for profilers.

    python scripts/diag/kernel_driver.py profile --cells 5:64:16384 --configs ar 128x128     # one call of each, between cudaProfilerStart/Stop (for ncu)
    python scripts/diag/kernel_driver.py sustain --cells 5:64:16384 --configs ar 128x128 --seconds 3   # each config for N s, NVML clock/power samples

``profile`` warms every config (JIT compile, autotune), then runs one call of each inside the profiler range, each in an NVTX range named
``<cell>/<config>``. ``sustain`` replays CUDA graphs of each config back to back for ``--seconds`` (round-robin, ``--repeats`` times) and
reports µs per call, KV TB/s, and NVML's SM clock, power and throttle reasons sampled during it, so the power-capped steady state is what
it shows.
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
import threading
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from prefix_roofline import KV_BYTES_PER_TOKEN, build_call, build_cell  # noqa: E402

HEAD_DIM = 64


def parse_cell(spec: str) -> tuple[int, int, int]:
    k, users, context = (int(part) for part in spec.split(":"))
    return k, users, context


def profile(cells: list[str], configs: list[str], page: int, copies: int | None) -> None:
    scale = HEAD_DIM ** -0.5
    device = torch.device("cuda")
    for spec in cells:
        cell = build_cell(*parse_cell(spec), page, device)
        if copies is not None:
            cell["copies"] = copies
        calls = {config: build_call(cell, config, scale)[0] for config in configs}
        for call in calls.values():
            call()
            call()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        for config, call in calls.items():
            torch.cuda.nvtx.range_push(f"{spec}/{config}")
            call()
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_pop()
        torch.cuda.cudart().cudaProfilerStop()
        print(f"profiled {spec}: {' '.join(configs)}", flush=True)
        del cell, calls
        torch.cuda.empty_cache()


class NvmlSampler:
    """Samples SM clock, memory clock, power and the clock-event reasons of the current GPU every ``period`` seconds."""

    def __init__(self, period: float) -> None:
        import pynvml

        pynvml.nvmlInit()
        self.nvml = pynvml
        # NVML ignores CUDA_VISIBLE_DEVICES, and gpurun exposes one GPU by its index.
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(int(visible) if visible.isdigit() else 0)
        self.period = period
        self.samples: list[tuple[float, int, float, int]] = []
        self.running = False

    def __enter__(self) -> "NvmlSampler":
        self.samples = []
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.running = False
        self.thread.join()

    def _loop(self) -> None:
        nvml = self.nvml
        while self.running:
            clock = nvml.nvmlDeviceGetClockInfo(self.handle, nvml.NVML_CLOCK_SM)
            power = nvml.nvmlDeviceGetPowerUsage(self.handle) / 1000.0
            reasons = nvml.nvmlDeviceGetCurrentClocksEventReasons(self.handle)
            self.samples.append((time.perf_counter(), clock, power, reasons))
            time.sleep(self.period)

    def summary(self) -> str:
        if not self.samples:
            return "no samples"
        steady = self.samples[len(self.samples) // 4:] or self.samples
        clocks = [sample[1] for sample in steady]
        powers = [sample[2] for sample in steady]
        reasons = 0
        for sample in steady:
            reasons |= sample[3]
        return (f"sm clock median {statistics.median(clocks):.0f} MHz (min {min(clocks)} max {max(clocks)})  power median {statistics.median(powers):.0f} W "
                f"(max {max(powers):.0f})  clock-event reasons 0x{reasons:x}")

    def median_power(self) -> float:
        steady = self.samples[len(self.samples) // 4:] or self.samples
        return statistics.median(sample[2] for sample in steady) if steady else float("nan")


def graph_of(call: object, iters: int) -> torch.cuda.CUDAGraph:
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            call()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(iters):
            call()
    return graph


def warm_up(graph: torch.cuda.CUDAGraph, seconds: float) -> None:
    """Brings the GPU to its power-capped steady state before the first measured window."""
    began = time.perf_counter()
    while time.perf_counter() - began < seconds:
        for _ in range(8):
            graph.replay()
        torch.cuda.synchronize()


def sustain(cells: list[str], configs: list[str], page: int, seconds: float, repeats: int, iters: int, layout: str = "nhd", warmup: float = 0.0) -> None:
    scale = HEAD_DIM ** -0.5
    device = torch.device("cuda")
    sampler = NvmlSampler(0.01)
    for spec in cells:
        cell = build_cell(*parse_cell(spec), page, device, layout)
        graphs = {}
        for config in configs:
            call, rows, factor, _ = build_call(cell, config, scale)
            graphs[config] = (graph_of(call, iters), factor)
        kv_bytes = cell["users"] * cell["context"] * KV_BYTES_PER_TOKEN
        warm_up(next(iter(graphs.values()))[0], warmup)
        for repeat in range(repeats):
            for config, (graph, factor) in graphs.items():
                replays = 0
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                torch.cuda.nvtx.range_push(f"{spec}/{config}/{repeat}")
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
                torch.cuda.nvtx.range_pop()
                per_call_us = 1e3 * start.elapsed_time(end) / (replays * iters * cell["copies"]) * factor
                energy_nj_per_byte = sampler.median_power() * per_call_us * 1e-6 / kv_bytes * 1e9
                print(f"{spec} {config:>10} repeat {repeat}: {per_call_us:8.1f} us  {kv_bytes / per_call_us / 1e6:5.2f} TB/s  "
                      f"{energy_nj_per_byte * 1e3:6.1f} pJ/KV-byte  {sampler.summary()}", flush=True)
        del cell, graphs
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["profile", "sustain"])
    parser.add_argument("--cells", nargs="+", required=True)
    parser.add_argument("--configs", nargs="+", default=["ar", "128x128"])
    parser.add_argument("--page", type=int, default=128)
    parser.add_argument("--copies", type=int, default=1, help="profile: KV copies per call (1 = one kernel per call)")
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--iters", type=int, default=4)
    parser.add_argument("--layout", choices=("nhd", "hnd"), default="nhd")
    parser.add_argument("--warmup", type=float, default=3.0, help="seconds of untimed replays of the first config per cell")
    args = parser.parse_args()
    if args.mode == "profile":
        profile(args.cells, args.configs, args.page, args.copies)
    else:
        sustain(args.cells, args.configs, args.page, args.seconds, args.repeats, args.iters, args.layout, args.warmup)


if __name__ == "__main__":
    main()
