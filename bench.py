"""Throughput and per-call latency of batched PTP inference under vLLM, with acceptance drawn from a tokens/call distribution.

    python bench.py --k 10 --users 1 16 64 256 --prompt-length 1000
    python bench.py --k 7 --tokens-per-call 0.3,0.2,0.2,0.1,0.1,0.05,0.05 --users 64
    python bench.py --ar --users 1 64 256          # plain autoregression on the same model, for reference

Weights are random and prompts are random token ids, so nothing is downloaded. Each user count runs twice on
the same prompts: a warm pass (prefix cache, compilation, Triton autotuning for this batch shape), then the
timed pass. ms/call is the measured wall time of an engine step in the timed pass's steady state.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent
DEFAULT_HISTOGRAM = REPO / "histograms" / "plm-1.3b-sft-relaxed-k10.json"
ACCEPTED = "vllm:spec_decode_num_accepted_tokens"
DRAFTS = "vllm:spec_decode_num_drafts"
PREEMPTIONS = "vllm:num_preemptions"
LONG_CONTEXT, LONG_CONTEXT_BLOCK_SIZE, SHORT_CONTEXT_BLOCK_SIZE = 2048, 128, 64
RELAXED_NUCLEUS = 0.94     # the post-trained setting's relaxed rule, the one the default histogram was measured under

Step = tuple[float, dict[str, int], int, int]     # wall seconds, tokens scheduled per request id, requests arriving, rounds of requests already finished


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=REPO / "models" / "plm-1.3b", help="a directory holding a PTP config.json")
    parser.add_argument("--k", type=int, default=10, help="future tokens per round: k verify rows, k blocks of k, width k*k + k")
    parser.add_argument("--tokens-per-call", default=str(DEFAULT_HISTOGRAM), help="histogram JSON, or comma-separated weights for 1, 2, ... tokens/call")
    parser.add_argument("--match", choices=("relaxed", "exact"), default="relaxed", help="the acceptance test each round computes before its outcome is replaced by the draw")
    parser.add_argument("--ar", action="store_true", help="plain autoregression instead of PTP")
    parser.add_argument("--users", type=int, nargs="+", default=[1, 8, 32, 128, 256])
    parser.add_argument("--prompt-length", type=int, default=1000)
    parser.add_argument("--generate", type=int, default=128, help="tokens generated per user")
    parser.add_argument("--token-budget", type=int, default=16384, help="max_num_batched_tokens, rounded up to whole rounds; a step holds at most budget / width rounds")
    parser.add_argument("--max-num-seqs", type=int, default=1024)
    parser.add_argument("--block-size", type=int, help=f"KV block size; default {LONG_CONTEXT_BLOCK_SIZE} from a max_model_len of {LONG_CONTEXT}, else {SHORT_CONTEXT_BLOCK_SIZE}")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--eager", action="store_true", help="no CUDA graphs, no torch.compile")
    parser.add_argument("--async-scheduling", action=argparse.BooleanOptionalAction, default=True,
                        help="schedule and launch the next step while the device runs this one (vLLM's async scheduling)")
    parser.add_argument("--round-graphs", action=argparse.BooleanOptionalAction, default=True,
                        help="PTP: capture CUDA graphs for whole numbers of rounds up to the token budget, not only up to 512 tokens")
    parser.add_argument("--out", type=Path, help="write the results here as JSON")
    args = parser.parse_args()
    args.block_size = args.block_size or default_block_size(engine_max_model_len(args, round_width(args)))
    return args


def round_width(args: argparse.Namespace) -> int:
    return 1 if args.ar else args.k * args.k + args.k


def engine_max_model_len(args: argparse.Namespace, width: int) -> int:
    # Room for one more round past the last token, so max_model_len never cuts a round short.
    return args.prompt_length + args.generate + 2 * width


def default_block_size(max_model_len: int) -> int:
    """FlashAttention 4 reads the PTP prefix through TMA only when a KV page is one 128-key tile: 6-10% tok/s at 16k-64k, 2-16% at 2k-4k.
    At 1k it gains nothing, and FlashAttention 3 (the prefix kernel of FULL graphs beyond 64 requests there) is ~7% slower on 128-key pages."""
    return LONG_CONTEXT_BLOCK_SIZE if max_model_len >= LONG_CONTEXT else SHORT_CONTEXT_BLOCK_SIZE


def build_engine(args: argparse.Namespace, width: int):
    # In-process engine core: StepTimer reaches its scheduler and times its steps directly.
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_ALLOW_LONG_MAX_MODEL_LEN"] = "1"
    # FlashInfer's sampler compiles itself with nvcc on first use, which a node without a CUDA toolkit lacks; decoding here is greedy anyway.
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    from vllm import LLM

    max_model_len = engine_max_model_len(args, width)
    token_budget = schedulable_budget(args.token_budget, width, args.max_num_seqs, max_model_len)
    common = dict(model=str(args.model), load_format="dummy", skip_tokenizer_init=True, dtype=args.dtype, max_model_len=max_model_len,
                  max_num_seqs=args.max_num_seqs, max_num_batched_tokens=token_budget, gpu_memory_utilization=args.gpu_memory_utilization,
                  block_size=args.block_size, enable_prefix_caching=True, async_scheduling=args.async_scheduling, disable_log_stats=False, enforce_eager=args.eager,
                  hf_overrides={"max_position_embeddings": max_model_len})
    if args.ar:
        common["hf_overrides"]["architectures"] = ["LlamaForCausalLM"]
        return LLM(**common)
    if args.round_graphs:
        common["compilation_config"] = {"cudagraph_capture_sizes": round_capture_sizes(width, token_budget)}
    return LLM(**common, attention_config={"backend": "FLEX_ATTENTION"},
               speculative_config={"method": "custom_class", "model": "plm_batch_bench.speculator.PTPSpeculator", "num_speculative_tokens": width - 1})


def schedulable_budget(token_budget: int, width: int, max_num_seqs: int, max_model_len: int) -> int:
    """The budget in whole rounds, capped at whole rounds of what the engine can ever schedule. vLLM's warm-up and capture spread their size over
    max_num_seqs dummy requests, and past max_model_len a request outgrows its block table: FlashAttention then reads pages out of bounds
    (k=4, 5 users: 16400 tokens as 5 requests of 3280 against a max_model_len of 436)."""
    return min(whole_rounds(token_budget, width), max_num_seqs * max_model_len // width * width)


def whole_rounds(token_budget: int, width: int) -> int:
    """The budget rounded up to whole rounds. A remainder would cut one round short in every full step: that round emits one
    token for its rows, and its user restarts from a one-row chain."""
    return -(-token_budget // width) * width


def round_capture_sizes(width: int, token_budget: int) -> list[int]:
    """vLLM's default sizes up to 512 tokens, every whole number of rounds a step holds (densely at few rounds,
    sparser at many, where padding to the next size wastes less), and the budget itself.

    A step of ``n`` whole rounds is uniform, so it replays a FULL graph of the next captured round count; a step
    the budget cuts short replays the PIECEWISE graph of the budget.
    """
    defaults = [1, 2, 4, *range(8, 256, 8), *range(256, 513, 16)]
    max_rounds = token_budget // width
    rounds = [*range(1, 17), *range(20, 65, 4), *range(72, max_rounds + 1, 8), max_rounds]
    round_sizes = [count * width for count in rounds if count * width <= token_budget]
    return sorted({*defaults, *round_sizes, token_budget})


class StepTimer:
    """Wall time of every engine step -- schedule, forward, round end, drafts back to the scheduler -- with what it scheduled.

    The engine runs in this process. A call is credited to the step whose sampled tokens it hands back. With
    synchronous scheduling that is the step it scheduled, and its wall time is the whole call, GPU work included.
    With async scheduling a call schedules and launches the next step and then waits for the previous one, so its
    wall time is the period that previous step took to come back. Async scheduling also runs one more round for a
    request whose in-flight round may not finish it; that round's tokens are dropped, so the step is marked.
    """

    def __init__(self, llm) -> None:
        client = llm.llm_engine.engine_core
        scheduler = client.engine_core.scheduler
        self.steps: list[Step] = []
        self._completed = None
        self._discarded_rounds = 0
        update_from_output, get_output = scheduler.update_from_output, client.get_output

        def recording_update_from_output(scheduler_output, *args, **kwargs):
            self._completed = scheduler_output
            self._discarded_rounds = sum(scheduler.requests.get(request) is None or scheduler.requests[request].is_finished()
                                         for request in scheduler_output.num_scheduled_tokens)
            return update_from_output(scheduler_output, *args, **kwargs)

        def timed_get_output():
            self._completed = None
            started = time.perf_counter()
            outputs = get_output()
            seconds = time.perf_counter() - started
            if self._completed is not None and self._completed.total_num_scheduled_tokens:
                self.steps.append((seconds, dict(self._completed.num_scheduled_tokens), len(self._completed.scheduled_new_reqs), self._discarded_rounds))
            return outputs

        scheduler.update_from_output = recording_update_from_output
        client.get_output = timed_get_output


def metric(llm, name: str) -> float:
    return sum(sample.value for sample in llm.get_metrics() if sample.name == name)


def random_prompts(count: int, length: int, vocab_size: int) -> list[dict]:
    generator = random.Random(length)
    return [{"prompt_token_ids": [generator.randrange(vocab_size) for _ in range(length)]} for _ in range(count)]


def measure(llm, timer: StepTimer, users: int, args: argparse.Namespace, vocab_size: int, width: int, expected_tokens_per_call: float) -> dict:
    from vllm import SamplingParams

    prompts = random_prompts(users, args.prompt_length, vocab_size)
    params = SamplingParams(max_tokens=args.generate, ignore_eos=True, temperature=0.0, detokenize=False)
    llm.generate(prompts, params, use_tqdm=False)
    before = {name: metric(llm, name) for name in (ACCEPTED, DRAFTS, PREEMPTIONS)}
    timer.steps.clear()
    started = time.perf_counter()
    outputs = llm.generate(prompts, params, use_tqdm=False)
    elapsed = time.perf_counter() - started
    rounds = metric(llm, DRAFTS) - before[DRAFTS]
    return {"users": users, **steady_rates(timer.steps, width, expected_tokens_per_call, users),
            "e2e_tokens_per_second": sum(len(output.outputs[0].token_ids) for output in outputs) / elapsed, "seconds": elapsed,
            "measured_tokens_per_call": 1 + (metric(llm, ACCEPTED) - before[ACCEPTED]) / rounds if rounds else 1.0,
            "mean_ttft_ms": 1000 * sum(output.metrics.first_token_latency for output in outputs) / users,
            "steps": len(timer.steps), "preemptions": int(metric(llm, PREEMPTIONS) - before[PREEMPTIONS])}


def steady_indices(steps: list[Step]) -> list[int]:
    """Steps with no request arriving or in its first round, holding the most requests such a step ever held: no prefill,
    no one-hypothesis rounds, no tail of finished users, no discarded round of a user who already finished."""
    with_first_round = {index for index, _ in first_rounds(steps)}
    arrival_free = [index for index, step in enumerate(steps) if step[2] == 0 and step[3] == 0 and index not in with_first_round]
    most = max((len(steps[index][1]) for index in arrival_free), default=0)
    return [index for index in arrival_free if len(steps[index][1]) == most]


def first_rounds(steps: list[Step]) -> set[tuple[int, str]]:
    """``(step index, request)`` of each request's first round: its first step after the one it arrived in.

    That round has a single verify row, so it emits one token whatever the distribution says.
    """
    arrived, seen, firsts = set(), set(), set()
    for index, (_, scheduled, _, _) in enumerate(steps):
        for request in scheduled:
            if request in arrived and request not in seen:
                seen.add(request)
                firsts.add((index, request))
            arrived.add(request)
    return firsts


def steady_rates(steps: list[Step], width: int, expected_tokens_per_call: float, users: int) -> dict:
    """ms/call is the mean wall time of a steady step. Tokens/s counts each full round at the expected tokens/call,
    and a round the token budget cut short at the one token it emits."""
    steady = steady_indices(steps)
    if not steady:
        return {"ms_per_call": 0.0, "median_ms_per_call": 0.0, "tokens_per_second": 0.0, "rounds_per_call": 0.0, "ms_between_user_rounds": 0.0, "one_token_rounds": 0, "steady_steps": 0}
    seconds = [steps[index][0] for index in steady]
    full = sum(count == width for index in steady for count in steps[index][1].values())
    rounds = sum(len(steps[index][1]) for index in steady)
    ms_per_call = 1000 * sum(seconds) / len(seconds)
    rounds_per_call = rounds / len(seconds)
    return {"ms_per_call": ms_per_call, "median_ms_per_call": 1000 * sorted(seconds)[len(seconds) // 2],
            "tokens_per_second": (full * expected_tokens_per_call + rounds - full) / sum(seconds), "rounds_per_call": rounds_per_call,
            "ms_between_user_rounds": ms_per_call * users / rounds_per_call, "one_token_rounds": rounds - full, "steady_steps": len(seconds)}


def kv_capacity_users(llm, args: argparse.Namespace) -> int:
    config = llm.llm_engine.vllm_config
    blocks_per_user = -(-config.model_config.max_model_len // args.block_size)
    return config.cache_config.num_gpu_blocks // blocks_per_user


HEADER = (f"{'users':>6s} {'tok/s':>9s} {'ms/call':>8s} {'median':>8s} {'rounds/call':>11s} {'ms/user rnd':>11s} "
          f"{'e2e tok/s':>9s} {'tok/call':>8s} {'ttft ms':>8s} {'steady/steps':>12s} {'preempt':>7s}")


def print_row(row: dict) -> None:
    print(f"{row['users']:>6d} {row['tokens_per_second']:>9.0f} {row['ms_per_call']:>8.2f} {row['median_ms_per_call']:>8.2f} {row['rounds_per_call']:>11.1f} "
          f"{row['ms_between_user_rounds']:>11.2f} {row['e2e_tokens_per_second']:>9.0f} {row['measured_tokens_per_call']:>8.2f} {row['mean_ttft_ms']:>8.0f} "
          f"{row['steady_steps']:>6d}/{row['steps']:<5d} {row['preemptions']:>7d}", flush=True)


def main() -> None:
    args = parse_args()
    from plm_batch_bench.acceptance import ENV, expected_tokens_per_call, load_tokens_per_call
    from plm_batch_bench.sampler import NUCLEUS_ENV

    weights = load_tokens_per_call(args.tokens_per_call)
    os.environ[ENV] = args.tokens_per_call
    if args.match == "relaxed":
        os.environ[NUCLEUS_ENV] = str(RELAXED_NUCLEUS)
    width = round_width(args)
    llm = build_engine(args, width)
    timer = StepTimer(llm)
    vocab_size = int(llm.llm_engine.vllm_config.model_config.hf_config.vocab_size)
    capacity = kv_capacity_users(llm, args)
    expected = 1.0 if args.ar else expected_tokens_per_call(weights, args.k)
    print(f"{'AR' if args.ar else f'PTP k={args.k} (width {width}), {args.match} match'}, prompt {args.prompt_length}, generate {args.generate}: "
          f"KV holds {capacity} users; expected tokens/call {expected:.2f}", flush=True)
    print(HEADER)
    rows = []
    for users in args.users:
        if users > capacity:
            print(f"{users:>6d} skipped: KV holds {capacity}", flush=True)
            continue
        rows.append(measure(llm, timer, users, args, vocab_size, width, expected))
        print_row(rows[-1])
    if args.out:
        args.out.write_text(json.dumps({"args": {key: str(value) for key, value in vars(args).items()}, "kv_capacity_users": capacity,
                                        "expected_tokens_per_call": expected, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
