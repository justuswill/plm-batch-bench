"""Where a step's host time goes: inclusive wall time of each engine-step phase, averaged over the timed pass's steady steps.

    python scripts/host_profile.py --users 1 64 --prompt-length 1024 --generate 256 [--sync] [--sync-debug]

--sync synchronizes the device around every phase, so each phase also carries its own GPU time (and the step
loses its host/device overlap). --sync-debug reports every implicit host-device sync inside a step, by stack.
Any bench.py argument works here.
"""

from __future__ import annotations

import collections
import sys
import time
import traceback
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import bench  # noqa: E402


class PhaseTimer:
    """Phase times of each recorded engine step, so that only steady steps are averaged."""

    def __init__(self, synchronize: bool) -> None:
        self.synchronize = synchronize
        self.current: dict[str, float] = collections.defaultdict(float)
        self.per_step: list[dict[str, float]] = []

    def wrap(self, owner, attribute: str, label: str) -> None:
        import torch

        original = getattr(owner, attribute)

        def timed(*args, **kwargs):
            if self.synchronize:
                torch.cuda.synchronize()
            started = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                if self.synchronize:
                    torch.cuda.synchronize()
                self.current[label] += time.perf_counter() - started

        setattr(owner, attribute, timed)

    def reset(self) -> None:
        self.current = collections.defaultdict(float)
        self.per_step.clear()

    def close_step(self, recorded: bool) -> None:
        if recorded:
            self.per_step.append(self.current)
        self.current = collections.defaultdict(float)


def wait_before(owner, attribute: str) -> None:
    """Drain the device before ``attribute`` runs: what it would have waited for anyway, timed as its own phase."""
    import torch

    original = getattr(owner, attribute)

    def drained(*args, **kwargs):
        torch.cuda.synchronize()
        return original(*args, **kwargs)

    setattr(owner, attribute, drained)


def install(llm, timer: PhaseTimer, step_timer, drain_before_propose: bool) -> None:
    from vllm.v1.worker.gpu import async_utils

    client = llm.llm_engine.engine_core
    engine_core = client.engine_core
    runner = engine_core.model_executor.driver_worker.worker.model_runner
    timed_get_output = client.get_output

    def get_output_closing_step():
        before = len(step_timer.steps)
        outputs = timed_get_output()
        timer.close_step(len(step_timer.steps) > before)
        return outputs

    client.get_output = get_output_closing_step
    timer.wrap(llm.llm_engine.output_processor, "process_outputs", "output_processor (after get_output, outside ms/call)")
    timer.wrap(engine_core.scheduler, "schedule", "schedule")
    timer.wrap(engine_core.scheduler, "update_from_output", "update_from_output")
    timer.wrap(engine_core, "post_step", "post_step (drafts to scheduler)")
    timer.wrap(runner, "execute_model", "execute_model")
    for name in ("finish_requests", "add_requests", "update_requests", "prepare_inputs", "prepare_attn"):
        timer.wrap(runner, name, f"  runner.{name}")
    timer.wrap(runner.model_state, "prepare_inputs", "  model_state.prepare_inputs")
    timer.wrap(runner.model_state, "prepare_attn", "  model_state.prepare_attn")
    timer.wrap(runner.cudagraph_manager, "run_fullgraph", "  forward: FULL graph")
    timer.wrap(runner.cudagraph_manager, "run_pw_graph", "  forward: PIECEWISE")
    timer.wrap(runner, "sample_tokens", "sample_tokens")
    timer.wrap(runner.model, "compute_logits", "  compute_logits")
    timer.wrap(runner, "sample", "  runner.sample (logits + round end)")
    timer.wrap(runner, "postprocess_sampled", "  postprocess_sampled")
    if runner.speculator is not None:
        timer.wrap(runner.speculator, "propose", "  speculator.propose")
        if drain_before_propose:
            wait_before(runner.speculator, "propose")
            timer.wrap(runner.speculator, "propose", "  sync before propose + propose")
    timer.wrap(runner.draft_tokens_handler, "set_draft_tokens", "  set_draft_tokens")
    timer.wrap(async_utils.AsyncOutput, "__init__", "  AsyncOutput init (D2H copy launch)")
    timer.wrap(async_utils.AsyncOutput, "get_output", "AsyncOutput.get_output (wait + tolist)")


class SyncRecorder:
    """Every implicit device sync, by the innermost frames of the stack that triggered it."""

    def __init__(self) -> None:
        self.stacks: collections.Counter[str] = collections.Counter()

    def __enter__(self):
        import torch

        self._previous = warnings.showwarning
        warnings.showwarning = self._record
        warnings.simplefilter("always")
        torch.cuda.set_sync_debug_mode("warn")
        return self

    def __exit__(self, *exc) -> None:
        import torch

        torch.cuda.set_sync_debug_mode(0)
        warnings.showwarning = self._previous

    def _record(self, message, category, filename, lineno, file=None, line=None) -> None:
        frames = [frame for frame in traceback.extract_stack()[:-2] if "warnings" not in frame.filename]
        self.stacks["\n".join(f"    {Path(frame.filename).name}:{frame.lineno} {frame.name}" for frame in frames[-6:])] += 1


def report(timer: PhaseTimer, indices: list[int], label: str) -> None:
    print(f"--- {label}: mean over {len(indices)} steady steps (inclusive wall ms)")
    names = list(dict.fromkeys(name for index in indices for name in timer.per_step[index]))
    for name in names:
        print(f"{name:<45s} {1000 * sum(timer.per_step[index].get(name, 0.0) for index in indices) / max(len(indices), 1):9.3f} ms")


def main() -> None:
    import argparse
    import os

    parser = argparse.ArgumentParser()
    parser.add_argument("--sync", action="store_true")
    parser.add_argument("--sync-debug", action="store_true")
    parser.add_argument("--first-steps", type=int, default=0, help="also report each of the timed pass's first N steps on its own")
    own, rest = parser.parse_known_args()
    sys.argv = [sys.argv[0], *rest]
    args = bench.parse_args()
    from plm_batch_bench.acceptance import ENV, expected_tokens_per_call, load_tokens_per_call
    from plm_batch_bench.sampler import NUCLEUS_ENV

    weights = load_tokens_per_call(args.tokens_per_call)
    os.environ[ENV] = args.tokens_per_call
    if args.match == "relaxed":
        os.environ[NUCLEUS_ENV] = str(bench.RELAXED_NUCLEUS)
    width = 1 if args.ar else args.k * args.k + args.k
    llm = bench.build_engine(args, width)
    step_timer = bench.StepTimer(llm)
    phase_timer = PhaseTimer(own.sync)
    # Under async scheduling a drain would serialize the very overlap being measured.
    install(llm, phase_timer, step_timer, drain_before_propose=not args.async_scheduling)
    vocab_size = int(llm.llm_engine.vllm_config.model_config.hf_config.vocab_size)
    expected = 1.0 if args.ar else expected_tokens_per_call(weights, args.k)
    from vllm import SamplingParams

    params = SamplingParams(max_tokens=args.generate, ignore_eos=True, temperature=0.0, detokenize=False)
    for users in args.users:
        prompts = bench.random_prompts(users, args.prompt_length, vocab_size)
        llm.generate(prompts, params, use_tqdm=False)
        step_timer.steps.clear()
        phase_timer.reset()
        recorder = SyncRecorder()
        if own.sync_debug:
            with recorder:
                llm.generate(prompts, params, use_tqdm=False)
        else:
            llm.generate(prompts, params, use_tqdm=False)
        rates = bench.steady_rates(step_timer.steps, width, expected, users)
        steps = len(step_timer.steps)
        mean_step = 1000 * sum(step[0] for step in step_timer.steps) / max(steps, 1)
        print(f"=== users {users}: steady {rates['ms_per_call']:.2f} ms/call, {rates['tokens_per_second']:.0f} tok/s; mean over all {steps} steps {mean_step:.2f} ms")
        report(phase_timer, bench.steady_indices(step_timer.steps), "sync" if own.sync else "no sync")
        for index in range(min(own.first_steps, len(phase_timer.per_step))):
            report(phase_timer, [index], f"step {index} ({1000 * step_timer.steps[index][0]:.1f} ms)")
        for stack, count in recorder.stacks.most_common(20):
            print(f"  sync x{count / max(steps, 1):.2f}/step\n{stack}")


if __name__ == "__main__":
    main()
