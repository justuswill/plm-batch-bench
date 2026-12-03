"""How much of a layer's GEMM time hides under attention when a step runs as two nano-batches on two streams.

    python scripts/overlap_probe.py --cells 5:64:16384 5:16:65536

A cell is ``k:users:context``. Per 24-layer step, from CUDA-graph replays: the serial step (attention then GEMMs of the whole batch),
the serial step in two halves, and the two halves pipelined on two streams (one half's attention beside the other half's GEMMs).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from check_split_attention import HEAD_DIM, HEADS, KV_HEADS, build_batch  # noqa: E402
from time_round_attention import fa4_and_round  # noqa: E402

from plm_batch_bench.split_attention import fa4_splits  # noqa: E402

from plm_batch_bench.fused_swiglu import _swiglu_projection  # noqa: E402

HIDDEN, INTERMEDIATE, LAYERS = 2048, 5632, 24


class LayerGemms:
    """The GEMMs between two attention calls: o projection, residual norm, SwiGLU MLP, norm, qkv projection."""

    def __init__(self, rows: int, device: torch.device) -> None:
        def weight(outputs: int, inputs: int) -> torch.Tensor:
            return torch.randn(outputs, inputs, device=device, dtype=torch.float16) * 0.02

        self.o, self.gate_up, self.down, self.qkv = weight(HIDDEN, HIDDEN), weight(2 * INTERMEDIATE, HIDDEN), weight(HIDDEN, INTERMEDIATE), weight((HEADS + 2 * KV_HEADS) * HEAD_DIM, HIDDEN)
        self.attention_out = torch.randn(rows, HIDDEN, device=device, dtype=torch.float16)
        self.residual = torch.randn(rows, HIDDEN, device=device, dtype=torch.float16)

    def __call__(self) -> torch.Tensor:
        hidden = F.linear(self.attention_out, self.o) + self.residual
        hidden = F.rms_norm(hidden, (HIDDEN,))
        hidden = F.linear(_swiglu_projection(hidden, self.gate_up), self.down) + hidden
        return F.linear(F.rms_norm(hidden, (HIDDEN,)), self.qkv)


def half_batch_attention(k: int, users: int, context: int, device: torch.device, sm_budget: int = 0) -> Callable[[], None]:
    batch = build_batch(argparse.Namespace(users=users, context=context, k=k, page=128, causal_chunk=0, first_round=False), device)
    out = torch.zeros(batch["num_tokens"], HEADS, HEAD_DIM, device=device, dtype=torch.float16)
    if sm_budget:
        import time_round_attention

        ctas = users * KV_HEADS * -(-(k * k + k) * (HEADS // KV_HEADS) // 128)
        time_round_attention.fa4_splits = lambda *_: max(1, sm_budget // ctas)
    call = fa4_and_round(batch, out, HEAD_DIM ** -0.5, context + 400)
    if sm_budget:
        import time_round_attention

        time_round_attention.fa4_splits = fa4_splits
    call._keep = (batch, out)  # type: ignore[attr-defined]
    return call


def serial_step(attention: Callable[[], None], gemms: LayerGemms) -> Callable[[], None]:
    def step() -> None:
        for _ in range(LAYERS):
            attention()
            gemms()
    return step


def pipelined_step(attention: list[Callable[[], None]], gemms: list[LayerGemms], side: torch.cuda.Stream) -> Callable[[], None]:
    """Half 0's attention beside half 1's GEMMs, then half 1's attention beside half 0's GEMMs, with each half's own order kept by events."""
    def step() -> None:
        main = torch.cuda.current_stream()
        side.wait_stream(main)
        for _ in range(LAYERS):
            attention[0]()
            with torch.cuda.stream(side):
                gemms[1]()
            main.wait_stream(side)
            side.wait_stream(main)
            # Half 1's attention on the side stream, half 0's GEMMs on the main one.
            with torch.cuda.stream(side):
                attention[1]()
            gemms[0]()
            main.wait_stream(side)
            side.wait_stream(main)
    return step


def free_running_step(attention: list[Callable[[], None]], gemms: list[LayerGemms], side: torch.cuda.Stream) -> Callable[[], None]:
    """Each half on its own stream with no barrier between them; half 1 starts once half 0's first GEMMs are done."""
    def step() -> None:
        main = torch.cuda.current_stream()
        gemms[0]()
        side.wait_stream(main)
        for layer in range(LAYERS):
            attention[0]()
            if layer + 1 < LAYERS:
                gemms[0]()
            with torch.cuda.stream(side):
                gemms[1]()
                attention[1]()
        main.wait_stream(side)
    return step


def attention_ring_step(attention: list[Callable[[], None]], gemms: list[LayerGemms], side: torch.cuda.Stream) -> Callable[[], None]:
    """Each half on its own stream, and the two halves' attention calls take turns: GEMMs fill in beside the other half's attention."""
    def step() -> None:
        main = torch.cuda.current_stream()
        gemms[0]()
        side.wait_stream(main)
        for layer in range(LAYERS):
            attention[0]()
            done = torch.cuda.Event()
            done.record(main)
            if layer + 1 < LAYERS:
                gemms[0]()
            with torch.cuda.stream(side):
                gemms[1]()
                side.wait_event(done)
                attention[1]()
                turn = torch.cuda.Event()
                turn.record(side)
            main.wait_event(turn)
        main.wait_stream(side)
    return step


def role_streams_step(attention: list[Callable[[], None]], gemms: list[LayerGemms], gemm_stream: torch.cuda.Stream,
                      attention_stream: torch.cuda.Stream) -> Callable[[], None]:
    """Every GEMM block on one stream and every attention call on another, each half's order kept by events."""
    def step() -> None:
        main = torch.cuda.current_stream()
        gemm_stream.wait_stream(main)
        attention_stream.wait_stream(main)
        attention_done: list[torch.cuda.Event | None] = [None, None]
        for _ in range(LAYERS):
            for half in range(2):
                with torch.cuda.stream(gemm_stream):
                    if attention_done[half] is not None:
                        gemm_stream.wait_event(attention_done[half])
                    gemms[half]()
                    gemms_done = torch.cuda.Event()
                    gemms_done.record(gemm_stream)
                with torch.cuda.stream(attention_stream):
                    attention_stream.wait_event(gemms_done)
                    attention[half]()
                    attention_done[half] = torch.cuda.Event()
                    attention_done[half].record(attention_stream)
        main.wait_stream(gemm_stream)
        main.wait_stream(attention_stream)
    return step


def gpu_ms(function: Callable[[], None], replays: int = 5) -> float:
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        function()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        function()
    graph.replay()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    for _ in range(replays):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / replays


def probe(k: int, users: int, context: int, device: torch.device, sm_budgets: list[int]) -> None:
    width = k * k + k
    half = users // 2
    whole_attention = half_batch_attention(k, users, context, device)
    whole_gemms = LayerGemms(users * width, device)
    attention = [half_batch_attention(k, half, context, device), half_batch_attention(k, users - half, context, device)]
    gemms = [LayerGemms(half * width, device), LayerGemms((users - half) * width, device)]
    only_attention = gpu_ms(lambda: [whole_attention() for _ in range(LAYERS)])
    only_gemms = gpu_ms(lambda: [whole_gemms() for _ in range(LAYERS)])
    serial = gpu_ms(serial_step(whole_attention, whole_gemms))
    halves = gpu_ms(lambda: (serial_step(attention[0], gemms[0])(), serial_step(attention[1], gemms[1])()))
    pipelined = gpu_ms(pipelined_step(attention, gemms, torch.cuda.Stream(device)))
    free = gpu_ms(free_running_step(attention, gemms, torch.cuda.Stream(device)))
    ring = gpu_ms(attention_ring_step(attention, gemms, torch.cuda.Stream(device)))
    roles = gpu_ms(role_streams_step(attention, gemms, torch.cuda.Stream(device), torch.cuda.Stream(device)))
    roles_priority = gpu_ms(role_streams_step(attention, gemms, torch.cuda.Stream(device, priority=-1), torch.cuda.Stream(device, priority=0)))
    budgets = []
    for budget in sm_budgets:
        limited = [half_batch_attention(k, half, context, device, budget), half_batch_attention(k, users - half, context, device, budget)]
        budget_ring = gpu_ms(attention_ring_step(limited, gemms, torch.cuda.Stream(device)))
        budget_roles = gpu_ms(role_streams_step(limited, gemms, torch.cuda.Stream(device, priority=-1), torch.cuda.Stream(device, priority=0)))
        budget_alone = gpu_ms(lambda: [limited[0]() for _ in range(LAYERS)])
        budgets.append(f"SMs {budget}: half attention alone {budget_alone:.2f}, ring {100 * (budget_ring / serial - 1):+.1f}%, roles+priority {100 * (budget_roles / serial - 1):+.1f}%")
        del limited
    print(f"k={k} users {users} context {context}: attention {only_attention:.2f} ms, GEMMs {only_gemms:.2f} ms, serial {serial:.2f}, two halves serial {halves:.2f}, "
          f"lockstep {pipelined:.2f} ms a step ({100 * (pipelined / serial - 1):+.1f}%), free-running {free:.2f} ({100 * (free / serial - 1):+.1f}%), attention ring {ring:.2f} ({100 * (ring / serial - 1):+.1f}%), "
          f"role streams {100 * (roles / serial - 1):+.1f}%, with GEMM priority {100 * (roles_priority / serial - 1):+.1f}%; half attention alone {gpu_ms(lambda: [attention[0]() for _ in range(LAYERS)]):.2f}; "
          + "; ".join(budgets), flush=True)
    del whole_attention, attention
    torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cells", nargs="+", default=["5:64:16384", "5:96:16384", "5:16:65536", "5:24:65536"])
    parser.add_argument("--sm-budgets", type=int, nargs="*", default=[])
    args = parser.parse_args()
    for cell in args.cells:
        probe(*(int(part) for part in cell.split(":")), torch.device("cuda"), args.sm_budgets)


if __name__ == "__main__":
    main()
