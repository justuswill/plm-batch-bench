"""Throughput of batched PTP inference under vLLM, with acceptance drawn from a tokens/call distribution.

    python bench.py --k 10 --users 1 16 64 256 --prompt-length 1000
    python bench.py --k 7 --tokens-per-call 0.3,0.2,0.2,0.1,0.1,0.05,0.05 --users 64
    python bench.py --ar --users 1 64 256          # plain autoregression on the same model, for reference

Weights are random and prompts are random token ids, so nothing is downloaded. Each user count runs twice
on the same prompts: a one-token pass that fills the prefix cache, then the timed pass, which is then
almost pure decode.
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=REPO / "models" / "plm-1.3b", help="a directory holding a PTP config.json")
    parser.add_argument("--k", type=int, default=10, help="future tokens per round: k verify rows, k blocks of k, width k*k + k")
    parser.add_argument("--tokens-per-call", default=str(DEFAULT_HISTOGRAM), help="histogram JSON, or comma-separated weights for 1, 2, ... tokens/call")
    parser.add_argument("--ar", action="store_true", help="plain autoregression instead of PTP")
    parser.add_argument("--users", type=int, nargs="+", default=[1, 8, 32, 128, 256])
    parser.add_argument("--prompt-length", type=int, default=1000)
    parser.add_argument("--generate", type=int, default=128, help="tokens generated per user")
    parser.add_argument("--token-budget", type=int, default=16384, help="max_num_batched_tokens; a step holds at most budget / width rounds")
    parser.add_argument("--max-num-seqs", type=int, default=1024)
    parser.add_argument("--block-size", type=int, default=64, help="KV block size")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--eager", action="store_true", help="no CUDA graphs, no torch.compile")
    parser.add_argument("--out", type=Path, help="write the results here as JSON")
    return parser.parse_args()


def build_engine(args: argparse.Namespace):
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    os.environ["VLLM_ALLOW_LONG_MAX_MODEL_LEN"] = "1"
    # FlashInfer's sampler compiles itself with nvcc on first use, which a node without a CUDA toolkit lacks; decoding here is greedy anyway.
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    from vllm import LLM

    width = 1 if args.ar else args.k * args.k + args.k
    # Room for one more round past the last token, so max_model_len never cuts a round short.
    max_model_len = args.prompt_length + args.generate + 2 * width
    common = dict(model=str(args.model), load_format="dummy", skip_tokenizer_init=True, dtype=args.dtype, max_model_len=max_model_len,
                  max_num_seqs=args.max_num_seqs, max_num_batched_tokens=args.token_budget, gpu_memory_utilization=args.gpu_memory_utilization,
                  block_size=args.block_size, enable_prefix_caching=True, async_scheduling=False, disable_log_stats=False, enforce_eager=args.eager,
                  hf_overrides={"max_position_embeddings": max_model_len})
    if args.ar:
        common["hf_overrides"]["architectures"] = ["LlamaForCausalLM"]
        return LLM(**common)
    return LLM(**common, attention_config={"backend": "FLEX_ATTENTION"},
               speculative_config={"method": "custom_class", "model": "plm_batch_bench.speculator.PTPSpeculator", "num_speculative_tokens": width - 1})


def metric(llm, name: str) -> float:
    return sum(sample.value for sample in llm.get_metrics() if sample.name == name)


def random_prompts(count: int, length: int, vocab_size: int) -> list[dict]:
    generator = random.Random(length)
    return [{"prompt_token_ids": [generator.randrange(vocab_size) for _ in range(length)]} for _ in range(count)]


def measure(llm, users: int, args: argparse.Namespace, vocab_size: int, expected_tokens_per_call: float) -> dict:
    from vllm import SamplingParams

    prompts = random_prompts(users, args.prompt_length, vocab_size)
    llm.generate(prompts, SamplingParams(max_tokens=1, ignore_eos=True, temperature=0.0, detokenize=False), use_tqdm=False)
    before = {name: metric(llm, name) for name in (ACCEPTED, DRAFTS, PREEMPTIONS)}
    started = time.perf_counter()
    outputs = llm.generate(prompts, SamplingParams(max_tokens=args.generate, ignore_eos=True, temperature=0.0, detokenize=False), use_tqdm=False)
    elapsed = time.perf_counter() - started
    rounds = metric(llm, DRAFTS) - before[DRAFTS]
    tokens_per_call = 1 + (metric(llm, ACCEPTED) - before[ACCEPTED]) / rounds if rounds else 1.0
    rates = decode_rates(outputs)
    return {"users": users, "seconds": elapsed, **rates, "e2e_tokens_per_second": sum(len(output.outputs[0].token_ids) for output in outputs) / elapsed,
            "tokens_per_call": tokens_per_call, "expected_tokens_per_second": rates["tokens_per_second"] * expected_tokens_per_call / tokens_per_call, "ms_per_call": 1000 * tokens_per_call / rates["per_user_tokens_per_second"] if rates["per_user_tokens_per_second"] else 0.0,
            "mean_ttft_ms": 1000 * sum(output.metrics.first_token_latency for output in outputs) / users,
            "preemptions": int(metric(llm, PREEMPTIONS) - before[PREEMPTIONS])}


def decode_rates(outputs: list) -> dict:
    """Decode throughput over the window from the first user's first token to the last user's last token, and per user."""
    decoded = [len(output.outputs[0].token_ids) - 1 for output in outputs]
    window = max(output.metrics.last_token_ts for output in outputs) - min(output.metrics.first_token_ts for output in outputs)
    per_user = [count / (output.metrics.last_token_ts - output.metrics.first_token_ts) for count, output in zip(decoded, outputs) if output.metrics.last_token_ts > output.metrics.first_token_ts]
    return {"tokens_per_second": sum(decoded) / window if window > 0 else 0.0, "per_user_tokens_per_second": sum(per_user) / len(per_user) if per_user else 0.0}


def kv_capacity_users(llm, args: argparse.Namespace) -> int:
    config = llm.llm_engine.vllm_config
    blocks_per_user = -(-config.model_config.max_model_len // args.block_size)
    return config.cache_config.num_gpu_blocks // blocks_per_user


def print_row(row: dict) -> None:
    print(f"{row['users']:>6d} {row['tokens_per_second']:>10.0f} {row['expected_tokens_per_second']:>10.0f} {row['per_user_tokens_per_second']:>10.1f} {row['ms_per_call']:>8.2f} {row['e2e_tokens_per_second']:>10.0f} "
          f"{row['tokens_per_call']:>8.2f} {row['mean_ttft_ms']:>9.0f} {row['preemptions']:>6d}", flush=True)


def main() -> None:
    args = parse_args()
    from plm_batch_bench.acceptance import ENV, expected_tokens_per_call, load_tokens_per_call

    weights = load_tokens_per_call(args.tokens_per_call)
    os.environ[ENV] = args.tokens_per_call
    llm = build_engine(args)
    vocab_size = int(llm.llm_engine.vllm_config.model_config.hf_config.vocab_size)
    capacity = kv_capacity_users(llm, args)
    expected = 1.0 if args.ar else expected_tokens_per_call(weights, args.k)
    print(f"{'AR' if args.ar else f'PTP k={args.k} (width {args.k * args.k + args.k})'}, prompt {args.prompt_length}, generate {args.generate}: "
          f"KV holds {capacity} users; expected tokens/call {expected:.2f}", flush=True)
    measure(llm, min(4, max(args.users)), args, vocab_size, expected)       # compile and capture outside the timed runs
    print(f"{'users':>6s} {'tok/s':>10s} {'tok/s@E':>10s} {'tok/s/user':>10s} {'ms/call':>8s} {'e2e tok/s':>10s} {'tok/call':>8s} {'ttft ms':>9s} {'preempt':>6s}")
    rows = []
    for users in args.users:
        if users > capacity:
            print(f"{users:>6d} skipped: KV holds {capacity}", flush=True)
            continue
        rows.append(measure(llm, users, args, vocab_size, expected))
        print_row(rows[-1])
    if args.out:
        args.out.write_text(json.dumps({"args": {key: str(value) for key, value in vars(args).items()}, "kv_capacity_users": capacity,
                                        "expected_tokens_per_call": expected, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
