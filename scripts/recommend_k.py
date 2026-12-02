"""The k that maximizes batched PLM throughput for a context, a user count and an acceptance profile, from the fitted step-time model.

    python3 scripts/recommend_k.py                                          # default histogram, the context x users grid
    python3 scripts/recommend_k.py --context 4096 --users 64                # every k at one cell
    python3 scripts/recommend_k.py --distribution 0.3,0.2,0.2,0.1,0.2 --context 16384 --users 1 8 64
    python3 scripts/recommend_k.py --tokens-per-call histograms/plm-1.3b-sft-exact-k8.json

A round of k emits min(num_correct, k - 1) + 1 tokens: P(num_correct = c) is P(tokens/call = c + 1), and mass past
k - 1 correct is moved onto k - 1, as plm_batch_bench/acceptance.py does. Total and per-user tok/s rank k alike at a
fixed user count, since every user gets total / users, turns included. A histogram censored at some k (the default
one at 10) gives every larger k the same tokens/call, so those can only lose.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from cost_model import DEFAULT_OUT, ar_tokens_per_second, kv_capacity_users, plm_step_ms, plm_tokens_per_second, rounds_per_step

REPO = Path(__file__).resolve().parent.parent
DEFAULT_HISTOGRAM = REPO / "histograms" / "plm-1.3b-sft-relaxed-k10.json"
DEFAULT_CONTEXTS = (1024, 4096, 16384, 65536)
DEFAULT_USERS = tuple(2**power for power in range(11))
DEFAULT_KS = tuple(range(2, 15))
# About twice the model's leave-one-k-out median error: closer than this, the runner-up may well be the faster one.
NEAR_TIE = 0.05


def load_weights(distribution: str | None, tokens_per_call: str) -> list[float]:
    """Weights for 0, 1, ... correct, which are the weights for 1, 2, ... tokens/call: comma-separated, or a histogram JSON."""
    if distribution:
        return [float(weight) for weight in distribution.split(",")]
    path = Path(tokens_per_call)
    if not path.exists():
        return [float(weight) for weight in tokens_per_call.split(",")]
    histogram = json.loads(path.read_text())["tokens_per_call"]
    return [float(histogram.get(str(tokens), 0)) for tokens in range(1, max(map(int, histogram)) + 1)]


# acceptance.py's own, which imports torch.
def expected_tokens_per_call(weights: list[float], k: int) -> float:
    clipped = weights[: k - 1] + [sum(weights[k - 1 :])]
    return sum((tokens + 1) * weight for tokens, weight in enumerate(clipped)) / sum(clipped)


def k_predictions(model: dict, weights: list[float], context: int, users: int, ks: list[int]) -> list[dict]:
    predictions = []
    for k in ks:
        expected = expected_tokens_per_call(weights, k)
        rounds = int(rounds_per_step(users, k, model["constants"]))
        total = float(plm_tokens_per_second(model, users, k, context, expected))
        predictions.append({"k": k, "width": k * k + k, "rounds": rounds, "ms": float(plm_step_ms(model["plm"], rounds, k, context, model["constants"]["generate"])),
                            "tokens_per_call": expected, "tokens_per_second": total, "per_user": total / users, "fits": users <= kv_capacity_users(model, k, context)})
    return predictions


def recommendation(model: dict, weights: list[float], context: int, users: int, ks: list[int]) -> dict | None:
    ranked = sorted((row for row in k_predictions(model, weights, context, users, ks) if row["fits"]), key=lambda row: -row["tokens_per_second"])
    if not ranked:
        return None
    ar = float(ar_tokens_per_second(model, users, context)) if users <= kv_capacity_users(model, None, context) else float("nan")
    runner_up = ranked[1] if len(ranked) > 1 else None
    gap = 1 - runner_up["tokens_per_second"] / ranked[0]["tokens_per_second"] if runner_up else float("nan")
    return {"best": ranked[0], "runner_up": runner_up, "gap": gap, "ar_tokens_per_second": ar}


def print_cell(model: dict, weights: list[float], context: int, users: int, ks: list[int]) -> None:
    print(f"\ncontext {context}, {users} users (KV cache holds {kv_capacity_users(model, None, context)} AR users)")
    print(f"{'k':>3s} {'width':>5s} {'rounds':>6s} {'ms/step':>8s} {'tok/call':>8s} {'tok/s':>8s} {'tok/s/user':>10s}")
    for row in k_predictions(model, weights, context, users, ks):
        note = "" if row["fits"] else f"  over the KV cache ({kv_capacity_users(model, row['k'], context)} users)"
        print(f"{row['k']:>3d} {row['width']:>5d} {row['rounds']:>6d} {row['ms']:>8.2f} {row['tokens_per_call']:>8.3f} {row['tokens_per_second']:>8.0f} {row['per_user']:>10.1f}{note}")
    print_recommendation(recommendation(model, weights, context, users, ks), users)


def print_recommendation(chosen: dict | None, users: int) -> None:
    if chosen is None:
        print("no k fits the KV cache at this user count")
        return
    best, runner_up = chosen["best"], chosen["runner_up"]
    tie = f"; near tie with k={runner_up['k']} ({100 * chosen['gap']:.1f}% behind)" if runner_up and chosen["gap"] < NEAR_TIE else ""
    print(f"best k={best['k']}: {best['tokens_per_second']:.0f} tok/s, {best['per_user']:.1f} per user; AR {chosen['ar_tokens_per_second']:.0f} tok/s, "
          f"{chosen['ar_tokens_per_second'] / users:.1f} per user ({best['tokens_per_second'] / chosen['ar_tokens_per_second']:.2f}x){tie}")


def grid_row(context: int, users: int, chosen: dict) -> str:
    best, runner_up, ar = chosen["best"], chosen["runner_up"], chosen["ar_tokens_per_second"]
    runner = f"{runner_up['k']} (-{100 * chosen['gap']:.1f}%{', near tie' if chosen['gap'] < NEAR_TIE else ''})" if runner_up else "-"
    winner = "PLM" if best["tokens_per_second"] > ar else "AR"
    return (f"| {context} | {users} | {best['k']} | {best['tokens_per_second']:.0f} | {best['per_user']:.1f} | {runner} | {ar:.0f} | {ar / users:.1f} | "
            f"{best['tokens_per_second'] / ar:.2f}x | {winner} |")


def print_grid(model: dict, weights: list[float], contexts: list[int], users_list: list[int], ks: list[int]) -> None:
    print("| context | users | best k | tok/s | tok/s/user | runner-up k (gap) | AR tok/s | AR tok/s/user | PLM / AR | faster |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for context in contexts:
        for users in users_list:
            chosen = recommendation(model, weights, context, users, ks)
            if chosen is not None and np.isfinite(chosen["ar_tokens_per_second"]):
                print(grid_row(context, users, chosen))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--distribution", help="comma-separated weights for 0, 1, 2, ... correct per round")
    parser.add_argument("--tokens-per-call", default=str(DEFAULT_HISTOGRAM), help="histogram JSON, or comma-separated weights for 1, 2, ... tokens/call")
    parser.add_argument("--context", type=int, nargs="+", help=f"prompt lengths; default {' '.join(map(str, DEFAULT_CONTEXTS))} as a grid")
    parser.add_argument("--users", type=int, nargs="+", help="concurrent users; default 1 to 1024 in powers of 2 as a grid")
    parser.add_argument("--ks", type=int, nargs="+", default=list(DEFAULT_KS), help="the k to choose from; default 2-14, the measured span")
    parser.add_argument("--model", type=Path, default=DEFAULT_OUT, help="parameters written by cost_model.py")
    args = parser.parse_args()
    model = json.loads(args.model.read_text())
    weights = load_weights(args.distribution, args.tokens_per_call)
    if args.context and args.users:
        for context in args.context:
            for users in args.users:
                print_cell(model, weights, context, users, args.ks)
        return
    print_grid(model, weights, args.context or list(DEFAULT_CONTEXTS), args.users or list(DEFAULT_USERS), args.ks)


if __name__ == "__main__":
    main()
