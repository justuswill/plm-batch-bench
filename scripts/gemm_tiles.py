"""GPU time of the decoder's projections at a few hundred to a few thousand rows: cuBLAS against quack tile configs.

    python scripts/gemm_tiles.py --rows 480 960 1920 2880

Each time is a CUDA-graph replay of the projection over 24 layers' weights (cold in L2, as in a step), in us a layer, with the
energy a call takes (NVML, over about a second of replays): in the engine the GPU runs at its power cap, where energy, not the
unloaded time, predicts the step (128x128 tiles for gate_up at 1440-1920 rows were 17% faster here and gained nothing there).
gate_up is timed with its SwiGLU: cuBLAS plus the SiLU kernel against quack's gated GEMM and its default config.
"""

from __future__ import annotations

import argparse
import itertools
import os
import sys
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from plm_batch_bench.fused_swiglu import _silu_and_mul  # noqa: E402

HIDDEN, INTERMEDIATE, QKV, LAYERS = 2048, 5632, 3072, 24
PROJECTIONS = {"qkv": (HIDDEN, QKV), "o": (HIDDEN, HIDDEN), "gate_up": (HIDDEN, 2 * INTERMEDIATE), "down": (INTERMEDIATE, HIDDEN)}


def candidate_configs(gated: bool, tiles: list[tuple[int, int, bool]], clusters: list[tuple[int, int]]) -> list:
    from quack.gemm_config import GemmConfig

    swaps = [False]
    configs = [None] if gated else []
    for (tile_m, tile_n, pingpong), (cluster_m, cluster_n), swap_ab in itertools.product(tiles, clusters, swaps):
        if gated and tile_n % 32:
            continue
        configs.append(GemmConfig(tile_m=tile_m, tile_n=tile_n, pingpong=pingpong, cluster_m=cluster_m, cluster_n=cluster_n, swap_ab=swap_ab, device_capacity=9,
                                  is_dynamic_persistent=False))
    return configs


def _energy_mj() -> float:
    import pynvml

    pynvml.nvmlInit()
    index = torch.cuda.current_device()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if visible:
        index = int(visible.split(",")[index])
    return float(pynvml.nvmlDeviceGetTotalEnergyConsumption(pynvml.nvmlDeviceGetHandleByIndex(index)))


ENERGY: list[float] = []


def layer_ms(function: Callable[[int], None]) -> float:
    for layer in range(LAYERS):
        function(layer)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for layer in range(LAYERS):
            function(layer)
    graph.replay()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(10):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    milliseconds = start.elapsed_time(end) / (10 * LAYERS)
    # Energy over about a second of replays: the GPU runs at its power cap, where energy per call, not time, sets the step's speed.
    replays = max(10, int(1000 / (milliseconds * LAYERS)))
    before = _energy_mj()
    for _ in range(replays):
        graph.replay()
    torch.cuda.synchronize()
    ENERGY.append((_energy_mj() - before) / (replays * LAYERS))
    return milliseconds


def time_projection(name: str, rows: int, tiles: list[tuple[int, int, bool]], clusters: list[tuple[int, int]]) -> None:
    from quack.gemm_interface import gemm_act, gemm_tuned

    inputs, outputs = PROJECTIONS[name]
    gated = name == "gate_up"
    x = torch.randn(rows, inputs, device="cuda", dtype=torch.float16)
    weights = [torch.randn(outputs, inputs, device="cuda", dtype=torch.float16) * 0.02 for _ in range(LAYERS)]
    out = torch.empty(rows, outputs, device="cuda", dtype=torch.float16)
    if gated:
        results = {"cublas+silu": layer_ms(lambda layer: _silu_and_mul(F.linear(x, weights[layer])))}
    else:
        results = {"cublas": layer_ms(lambda layer: F.linear(x, weights[layer]))}
    for config in candidate_configs(gated, tiles, clusters):
        label = "quack default" if config is None else f"{config.tile_m}x{config.tile_n} {'pp' if config.pingpong else 'coop'} c{config.cluster_m}{config.cluster_n}"
        try:
            if gated:
                results[label] = layer_ms(lambda layer: gemm_act(x, weights[layer].T, activation="swiglu", concat_layout=("B",), store_preact=False, tuned=False, config=config))
            else:
                results[label] = layer_ms(lambda layer: gemm_tuned.fn(x, weights[layer].T, out, config=config, split_k=1))
        except Exception as error:  # noqa: BLE001  (a config the kernel rejects for this shape)
            print(f"  {name} {rows} {label}: {type(error).__name__}", flush=True)
    ranked = sorted(results.items(), key=lambda item: item[1])
    energies = {label: energy for label, energy in zip(results, ENERGY)}
    ENERGY.clear()
    baseline = results["cublas+silu" if gated else "cublas"]
    best = ", ".join(f"{label} {1e3 * ms:.1f} us {energies.get(label, 0):.2f} mJ" for label, ms in ranked)
    print(f"{name} rows {rows}: cuBLAS {1e3 * baseline:.1f} us, best {best} ({100 * (ranked[0][1] / baseline - 1):+.1f}%)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, nargs="+", default=[480, 720, 960, 1920, 2880])
    parser.add_argument("--projections", nargs="+", default=list(PROJECTIONS))
    parser.add_argument("--tiles", nargs="+", default=["128x128pp", "128x192pp", "128x256coop", "256x128coop", "256x192coop"], help="MxN then pp or coop")
    parser.add_argument("--clusters", nargs="+", default=["11", "21"])
    args = parser.parse_args()
    tiles = [(int(tile.split("x")[0]), int(tile.split("x")[1].rstrip("cooppp")), tile.endswith("pp")) for tile in args.tiles]
    clusters = [(int(cluster[0]), int(cluster[1])) for cluster in args.clusters]
    for rows in args.rows:
        for name in args.projections:
            time_projection(name, rows, tiles, clusters)


if __name__ == "__main__":
    main()
