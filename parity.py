"""Token-for-token parity of two versions of the bench: same weights, prompts and draws, compare every user's tokens.

    python parity.py --out ref.json                          # on the reference version
    python parity.py --out new.json --compare ref.json       # on the changed version; exits 1 on a mismatch

Weights are seeded N(0, 0.02) (``plm_batch_bench.parity_weights``) and the acceptance draws are keyed by user and
output position, so a correct change of how a round is computed -- batching, kernels, graphs -- leaves every
token the same. fp16 kernels that sum in a different order can still flip a near-tie: the report gives each
user's first divergence so a lone late flip can be told from a broken round.

Token parity is the gate for changes that keep every kernel's arithmetic (plumbing, graphs, scheduling): a rerun
of the same code is bit-identical. A change of kernel arithmetic diverges users even when correct (the base's
own eager and graph runs do), so judge it in lockstep (``plm_batch_bench.teacher``):

    python parity.py --out ref.json --teacher record:ref.teacher                 # reference version
    python parity.py --out new.json --teacher replay:ref.teacher                 # changed version: row agreement, logit error

and compare its agreement against the base's own eager-vs-graph replay.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import bench


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--users", type=int, nargs="+", default=[1, 5, 24], help="each count is its own generate call, so steps mix users differently")
    parser.add_argument("--prompt-length", type=int, default=300)
    parser.add_argument("--generate", type=int, default=96)
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--token-budget", type=int, default=16384)
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--async-scheduling", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--round-graphs", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--compare", type=Path, help="a reference --out file; exit 1 unless every user matches")
    parser.add_argument("--teacher", help="record:PATH or replay:PATH (plm_batch_bench.teacher)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from plm_batch_bench.acceptance import ENV
    from plm_batch_bench.parity_weights import ENV as WEIGHTS_ENV
    from plm_batch_bench.sampler import NUCLEUS_ENV
    from plm_batch_bench.teacher import ENV as TEACHER_ENV

    os.environ[WEIGHTS_ENV] = str(args.seed)
    if args.teacher:
        os.environ[TEACHER_ENV] = args.teacher
    os.environ[ENV] = str(bench.DEFAULT_HISTOGRAM)
    os.environ[NUCLEUS_ENV] = str(bench.RELAXED_NUCLEUS)
    engine_args = argparse.Namespace(model=bench.REPO / "models" / "plm-1.3b", prompt_length=args.prompt_length, generate=args.generate, dtype=args.dtype,
                                     max_num_seqs=max(args.users), token_budget=args.token_budget, gpu_memory_utilization=0.6, block_size=args.block_size,
                                     eager=args.eager, ar=False, async_scheduling=args.async_scheduling, round_graphs=args.round_graphs)
    width = args.k * args.k + args.k
    llm = bench.build_engine(engine_args, width)
    from vllm import SamplingParams

    vocab_size = int(llm.llm_engine.vllm_config.model_config.hf_config.text_vocab_size)
    params = SamplingParams(max_tokens=args.generate, ignore_eos=True, temperature=0.0, detokenize=False)
    tokens = {}
    for users in args.users:
        prompts = bench.random_prompts(users, args.prompt_length, vocab_size)
        outputs = llm.generate(prompts, params, use_tqdm=False)
        tokens[str(users)] = [list(output.outputs[0].token_ids) for output in outputs]
    args.out.write_text(json.dumps({"args": {key: str(value) for key, value in vars(args).items()}, "tokens": tokens}))
    if args.compare:
        raise SystemExit(compare(json.loads(args.compare.read_text())["tokens"], tokens))


def compare(reference: dict, tokens: dict) -> int:
    mismatched = 0
    for users, reference_users in reference.items():
        for user, (expected, got) in enumerate(zip(reference_users, tokens.get(users, []))):
            first = next((index for index, (a, b) in enumerate(zip(expected, got)) if a != b), None)
            if first is None and len(expected) == len(got):
                continue
            mismatched += 1
            print(f"users={users} user {user}: first divergence at token {first if first is not None else min(len(expected), len(got))} of {len(expected)}")
    total = sum(len(value) for value in reference.values())
    print(f"parity: {total - mismatched}/{total} users identical")
    return 1 if mismatched else 0


if __name__ == "__main__":
    main()
