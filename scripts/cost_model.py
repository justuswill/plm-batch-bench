"""A step-time model of batched PLM (PTP) and AR inference, fit to a context x users x k sweep of bench.py results.

    python3 scripts/cost_model.py /path/to/grid-sweep-*/ --out scripts/cost_model_gh200.json

One engine step runs the GEMMs over every row it holds, then attention over every row's context:

    ms/step = overhead + smooth_max(weights read, gemm per row * rows) + smooth_max(kv per token * R * S, attention per row-key * R * W_tile * S)

with R rounds of W = k*k + k rows (AR: R users of one row), rows = R * W, and S the mean context while generating
(prompt + generate / 2). The first smooth max is the small-row GEMM floor: until the GEMMs are compute bound
they take the time of reading the weights. W_tile is W padded to whole FlashAttention query tiles.
smooth_max(a, b) = (a^p + b^p)^(1/p) with a fitted sharpness p per pair. Needs only numpy.
"""

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

DEFAULT_OUT = Path(__file__).resolve().parent / "cost_model_gh200.json"
# FlashAttention's 128-row query tiles hold 32 positions of a round at 4 query heads per KV head (32 heads, 8 KV heads).
QUERY_POSITIONS_PER_TILE = 32
# bench.py's LONG_CONTEXT: from this max_model_len KV blocks hold 128 tokens and FlashAttention reads the prefix; below it
# one Triton kernel with 16-row tiles does a round's attention, so its rows are not padded.
LONG_CONTEXT = 2048
PLM_PARAMETERS = ("overhead_ms", "weights_ms", "gemm_ms_per_row", "kv_ms_per_token", "attention_ms_per_row_key", "gemm_sharpness", "attention_sharpness")
AR_PARAMETERS = ("overhead_ms", "weights_ms", "gemm_ms_per_row", "kv_ms_per_token", "gemm_sharpness")
# AR rows read their own KV once and do little arithmetic on it, so its attention is the KV read alone.
AR_FIXED = {"attention_ms_per_row_key": 0.0, "attention_sharpness": 1.0}
INITIAL = {"overhead_ms": 1.0, "weights_ms": 0.7, "gemm_ms_per_row": 5e-3, "kv_ms_per_token": 1.3e-5, "attention_ms_per_row_key": 4.5e-7,
           "gemm_sharpness": 2.0, "attention_sharpness": 2.5}
FIT_STARTS, FIT_ITERATIONS = 8, 300

Cells = dict[str, np.ndarray]


def round_width(k: np.ndarray | int) -> np.ndarray:
    return np.asarray(k) * np.asarray(k) + np.asarray(k)


def mean_context(prompt_length: np.ndarray | int, generate: np.ndarray | int) -> np.ndarray:
    return np.asarray(prompt_length) + np.asarray(generate) / 2


def attention_rows(width: np.ndarray, prompt_length: np.ndarray | int, generate: np.ndarray | int) -> np.ndarray:
    fused = np.asarray(prompt_length) + np.asarray(generate) + 2 * width < LONG_CONTEXT
    return np.where(fused, width, np.ceil(width / QUERY_POSITIONS_PER_TILE) * QUERY_POSITIONS_PER_TILE)


def smooth_max(first: np.ndarray, second: np.ndarray, sharpness: float) -> np.ndarray:
    return (first**sharpness + second**sharpness) ** (1 / sharpness)


def step_ms(parameters: dict[str, float], rounds: np.ndarray, width: np.ndarray, padded_rows: np.ndarray, context: np.ndarray) -> np.ndarray:
    gemm_ms = smooth_max(parameters["weights_ms"], parameters["gemm_ms_per_row"] * rounds * width, parameters["gemm_sharpness"])
    attention_ms = smooth_max(parameters["kv_ms_per_token"] * rounds * context, parameters["attention_ms_per_row_key"] * rounds * padded_rows * context,
                              parameters["attention_sharpness"])
    return parameters["overhead_ms"] + gemm_ms + attention_ms


def plm_step_ms(parameters: dict[str, float], rounds: np.ndarray, k: np.ndarray, prompt_length: np.ndarray, generate: np.ndarray) -> np.ndarray:
    width = round_width(k)
    return step_ms(parameters, rounds, width, attention_rows(width, prompt_length, generate), mean_context(prompt_length, generate))


def ar_step_ms(parameters: dict[str, float], users: np.ndarray, prompt_length: np.ndarray, generate: np.ndarray) -> np.ndarray:
    return step_ms({**parameters, **AR_FIXED}, users, 1, 1, mean_context(prompt_length, generate))


def rounds_per_step(users: np.ndarray, k: np.ndarray, constants: dict) -> np.ndarray:
    """Rounds in a step: every user, until the token budget (rounded up to whole rounds) or max_num_seqs binds and users take turns."""
    budget_rounds = -(-constants["token_budget"] // round_width(k))
    return np.minimum(np.minimum(users, budget_rounds), constants["max_num_seqs"])


def plm_tokens_per_second(model: dict, users: np.ndarray, k: np.ndarray, prompt_length: np.ndarray, expected_tokens_per_call: np.ndarray) -> np.ndarray:
    rounds = rounds_per_step(users, k, model["constants"])
    return 1000 * rounds * expected_tokens_per_call / plm_step_ms(model["plm"], rounds, k, prompt_length, model["constants"]["generate"])


def ar_tokens_per_second(model: dict, users: np.ndarray, prompt_length: np.ndarray) -> np.ndarray:
    active = np.minimum(users, model["constants"]["max_num_seqs"])
    return 1000 * active / ar_step_ms(model["ar"], active, prompt_length, model["constants"]["generate"])


def kv_capacity_users(model: dict, k: int | None, prompt_length: int) -> int:
    """Users the KV cache holds: vLLM gives each a whole number of blocks for prompt + generate + two rounds."""
    constants = model["constants"]
    max_model_len = prompt_length + constants["generate"] + 2 * (1 if k is None else int(round_width(k)))
    block_size = 128 if max_model_len >= LONG_CONTEXT else 64
    return int(constants["kv_pool_tokens"] // (-(-max_model_len // block_size) * block_size))


def load_results(directories: list[Path]) -> list[dict]:
    """Every bench.py result, the true k read from its args (file names may carry the wrong one); a later directory wins a repeated cell."""
    results = {}
    for directory in directories:
        for path in sorted(directory.glob("*.json")):
            result = json.loads(path.read_text())
            args = result["args"]
            results[(args["ar"], args["k"], args["prompt_length"])] = result
    return list(results.values())


def result_cells(result: dict) -> list[dict]:
    args = result["args"]
    steady_rows = [row for row in result["rows"] if row["steady_steps"] > 0]
    return [{"ar": args["ar"] == "True", "k": int(args["k"]), "prompt_length": int(args["prompt_length"]), "generate": int(args["generate"]), "users": row["users"],
             "rounds": row["rounds_per_call"], "ms": row["ms_per_call"], "tokens_per_second": row["tokens_per_second"],
             "expected_tokens_per_call": result["expected_tokens_per_call"]} for row in steady_rows]


def columns(rows: list[dict]) -> Cells:
    return {name: np.array([row[name] for row in rows]) for name in rows[0]}


def load_cells(directories: list[Path]) -> Cells:
    return columns([cell for result in load_results(directories) for cell in result_cells(result)])


def select(cells: Cells, mask: np.ndarray) -> Cells:
    return {name: values[mask] for name, values in cells.items()}


def predicted_ms(parameters: dict[str, float], cells: Cells, ar: bool) -> np.ndarray:
    if ar:
        return ar_step_ms(parameters, cells["rounds"], cells["prompt_length"], cells["generate"])
    return plm_step_ms(parameters, cells["rounds"], cells["k"], cells["prompt_length"], cells["generate"])


def numerical_jacobian(residuals: Callable[[np.ndarray], np.ndarray], theta: np.ndarray, current: np.ndarray, step: float = 1e-6) -> np.ndarray:
    return np.stack([(residuals(theta + step * np.eye(len(theta))[index]) - current) / step for index in range(len(theta))], axis=1)


def levenberg_marquardt(residuals: Callable[[np.ndarray], np.ndarray], theta: np.ndarray) -> np.ndarray:
    damping, current = 1e-2, residuals(theta)
    for _ in range(FIT_ITERATIONS):
        jacobian = numerical_jacobian(residuals, theta, current)
        if not np.all(np.isfinite(jacobian)):
            return theta
        normal, gradient = jacobian.T @ jacobian, jacobian.T @ current
        while damping < 1e9:
            candidate = theta - np.linalg.solve(normal + damping * np.diag(np.diag(normal) + 1e-12), gradient)
            candidate_residuals = residuals(candidate)
            if np.all(np.isfinite(candidate_residuals)) and candidate_residuals @ candidate_residuals < current @ current:
                theta, current, damping = candidate, candidate_residuals, max(damping / 3, 1e-9)
                break
            damping *= 4
        else:
            return theta
    return theta


def fit(cells: Cells, ar: bool) -> dict[str, float]:
    """Least squares on log ms (relative error), over log parameters so they stay positive; the best of a few perturbed starts."""
    names = AR_PARAMETERS if ar else PLM_PARAMETERS

    def residuals(theta: np.ndarray) -> np.ndarray:
        with np.errstate(all="ignore"):
            return np.log(predicted_ms(dict(zip(names, np.exp(theta))), cells, ar) / cells["ms"])

    generator = np.random.default_rng(0)
    initial = np.log([INITIAL[name] for name in names])
    fits = [levenberg_marquardt(residuals, initial + (start > 0) * generator.normal(0, 1, len(names))) for start in range(FIT_STARTS)]
    best = min(fits, key=lambda theta: float(np.nan_to_num(residuals(theta) @ residuals(theta), nan=np.inf)))
    return {name: float(value) for name, value in zip(names, np.exp(best))}


def relative_errors(parameters: dict[str, float], cells: Cells, ar: bool) -> np.ndarray:
    return np.abs(predicted_ms(parameters, cells, ar) / cells["ms"] - 1)


def error_summary(errors: np.ndarray) -> dict[str, float]:
    return {"median_relative_error": float(np.median(errors)), "max_relative_error": float(np.max(errors)), "cells": int(len(errors))}


def leave_one_out(cells: Cells, ar: bool, key: str) -> dict:
    """Refit without each value of ``key`` and score the held-out cells; also the pooled errors over every held-out cell."""
    held_out, pooled = {}, []
    for value in np.unique(cells[key]):
        mask = cells[key] == value
        errors = relative_errors(fit(select(cells, ~mask), ar), select(cells, mask), ar)
        held_out[str(int(value))], pooled = error_summary(errors), pooled + list(errors)
    return {"pooled": error_summary(np.array(pooled)), "by_held_out": held_out}


def kv_pool_tokens(results: list[dict]) -> int:
    """The KV cache in tokens, from each run's capacity in users of whole blocks; the median over runs."""
    pools = []
    for result in results:
        args = result["args"]
        width = 1 if args["ar"] == "True" else int(round_width(int(args["k"])))
        max_model_len = int(args["prompt_length"]) + int(args["generate"]) + 2 * width
        pools.append(result["kv_capacity_users"] * -(-max_model_len // int(args["block_size"])) * int(args["block_size"]))
    return int(np.median(pools))


def sweep_constants(results: list[dict]) -> dict:
    args = results[0]["args"]
    return {"token_budget": int(args["token_budget"]), "max_num_seqs": int(args["max_num_seqs"]), "generate": int(args["generate"]), "kv_pool_tokens": kv_pool_tokens(results),
            "query_positions_per_tile": QUERY_POSITIONS_PER_TILE, "long_context": LONG_CONTEXT}


def tokens_per_second_errors(model: dict, cells: Cells) -> dict:
    plm = select(cells, ~cells["ar"])
    predicted = plm_tokens_per_second(model, plm["users"], plm["k"], plm["prompt_length"], plm["expected_tokens_per_call"])
    rounds_match = bool(np.all(rounds_per_step(plm["users"], plm["k"], model["constants"]) == plm["rounds"]))
    return {**error_summary(np.abs(predicted / plm["tokens_per_second"] - 1)), "predicted_rounds_match_measured": rounds_match}


def fit_model(directories: list[Path]) -> dict:
    results, cells = load_results(directories), load_cells(directories)
    plm, ar = select(cells, ~cells["ar"]), select(cells, cells["ar"])
    model = {"form": __doc__.split("\n\n")[2].strip(), "plm": fit(plm, False), "ar": fit(ar, True), "constants": sweep_constants(results),
             "sweep": [str(directory) for directory in directories]}
    model["fit"] = {"plm": {**error_summary(relative_errors(model["plm"], plm, False)), "leave_one_k_out": leave_one_out(plm, False, "k"),
                            "leave_one_context_out": leave_one_out(plm, False, "prompt_length")},
                    "ar": {**error_summary(relative_errors(model["ar"], ar, True)), "leave_one_context_out": leave_one_out(ar, True, "prompt_length")},
                    "plm_tokens_per_second": tokens_per_second_errors(model, cells)}
    return model


def print_summary(model: dict) -> None:
    for mode in ("plm", "ar"):
        print(f"{mode}: " + ", ".join(f"{name}={value:.4g}" for name, value in model[mode].items()))
    fits = model["fit"]
    for label, summary in [("plm fit", fits["plm"]), ("plm leave-one-k-out", fits["plm"]["leave_one_k_out"]["pooled"]),
                           ("plm leave-one-context-out", fits["plm"]["leave_one_context_out"]["pooled"]), ("ar fit", fits["ar"]),
                           ("ar leave-one-context-out", fits["ar"]["leave_one_context_out"]["pooled"]), ("plm tok/s", fits["plm_tokens_per_second"])]:
        print(f"{label:>26s}: median {100 * summary['median_relative_error']:.1f}%, max {100 * summary['max_relative_error']:.1f}% over {summary['cells']} cells")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sweeps", type=Path, nargs="+", help="directories of bench.py JSON results; a later one wins a repeated (mode, k, context)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    model = fit_model(args.sweeps)
    args.out.write_text(json.dumps(model, indent=1) + "\n")
    print_summary(model)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
