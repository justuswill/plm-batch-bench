"""Where one (context, users) cell's time goes: torch.profiler over the timed pass, after a warm pass.

    python scripts/profile_cell.py --users 4 --prompt-length 16384 --generate 48 [--ar] [--trace trace.json.gz]

Prints the steady ms/call, how busy the GPU was over the profiled steps, launches per step, and the top
CUDA kernels and CPU ops. Any bench.py argument works here.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import bench  # noqa: E402


def busy_microseconds(intervals: list[tuple[float, float]]) -> float:
    total, end = 0.0, float("-inf")
    for start, stop in sorted(intervals):
        if stop > end:
            total += stop - max(start, end)
            end = stop
    return total


def main() -> None:
    import argparse

    import torch
    from torch.autograd import DeviceType

    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--top", type=int, default=30)
    own, rest = parser.parse_known_args()
    sys.argv = [sys.argv[0], *rest]
    args = bench.parse_args()
    users = args.users[0]

    import os

    from plm_batch_bench.acceptance import ENV, expected_tokens_per_call, load_tokens_per_call
    from plm_batch_bench.sampler import NUCLEUS_ENV

    weights = load_tokens_per_call(args.tokens_per_call)
    os.environ[ENV] = args.tokens_per_call
    if args.match == "relaxed":
        os.environ[NUCLEUS_ENV] = str(bench.RELAXED_NUCLEUS)
    width = 1 if args.ar else args.k * args.k + args.k
    llm = bench.build_engine(args, width)
    timer = bench.StepTimer(llm)
    vocab_size = int(llm.llm_engine.vllm_config.model_config.hf_config.vocab_size)
    expected = 1.0 if args.ar else expected_tokens_per_call(weights, args.k)
    from vllm import SamplingParams

    prompts = bench.random_prompts(users, args.prompt_length, vocab_size)
    params = SamplingParams(max_tokens=args.generate, ignore_eos=True, temperature=0.0, detokenize=False)
    llm.generate(prompts, params, use_tqdm=False)
    llm.generate(prompts, params, use_tqdm=False)
    timer.steps.clear()
    torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as profiler:
        llm.generate(prompts, params, use_tqdm=False)
        torch.cuda.synchronize()
    wall = time.perf_counter() - started
    rates = bench.steady_rates(timer.steps, width, expected, users)
    events = [event for event in profiler.events() if event.device_type == DeviceType.CUDA]
    busy = busy_microseconds([(event.time_range.start, event.time_range.end) for event in events]) / 1e6
    print(f"cell: {'AR' if args.ar else f'PTP k={args.k}'} users={users} context={args.prompt_length} generate={args.generate}")
    print(f"steady: {rates['ms_per_call']:.2f} ms/call, {rates['tokens_per_second']:.0f} tok/s over {rates['steady_steps']} steps (profiler on: overhead inflates host time)")
    print(f"profiled pass: {wall * 1e3:.1f} ms wall, GPU busy {busy * 1e3:.1f} ms ({100 * busy / wall:.0f}%), {len(timer.steps)} steps, "
          f"{len(events) / max(len(timer.steps), 1):.0f} GPU activities per step")
    print(profiler.key_averages().table(sort_by="self_cuda_time_total", row_limit=own.top, max_name_column_width=90))
    print(profiler.key_averages().table(sort_by="self_cpu_time_total", row_limit=own.top, max_name_column_width=90))
    if own.trace:
        profiler.export_chrome_trace(str(own.trace))


if __name__ == "__main__":
    main()
