"""The round end of R full rounds, new path against the base's computation, outside vLLM.

    python scripts/roundend_check.py --rounds 1 4 16 64 149 --scales 1 4 [--time]

Builds the 1.3B config's iterate scheme over a seeded N(0, 0.02) lm_head, logits from N(0, scale) hidden states, and
random chains. Checks every output of ``SteadyRoundEnd`` (verify tokens through the emitted row, the model's own
acceptance count, the draw, the next chain) against the base sampler's ops on the shipped engine, and the nucleus
test's per-row outcome against torch's softmax. ``--time`` times both paths per step: host enqueue and wall.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
os.environ.setdefault("PLM_TOKENS_PER_CALL", str(REPO / "histograms" / "plm-1.3b-sft-relaxed-k10.json"))

import torch  # noqa: E402

from plm_batch_bench.acceptance import AcceptanceOverride  # noqa: E402
from plm_batch_bench.auxiliary_ptp import build_auxiliary_scheme  # noqa: E402
from plm_batch_bench.round import AUX_STREAM_LENGTH, RoundState, RoundStates, record_rounds  # noqa: E402
from plm_batch_bench.round_end import SteadyRoundEnd, use_round_engine  # noqa: E402

NUCLEUS = 0.94
K = 10
MAX_ROUNDS = 149
WIDTH = K * K + K


@dataclass
class Fixture:
    """Two copies of the scheme over one lm_head: the reference on the shipped engine, the other on ``RoundVoronoi``."""

    reference_scheme: torch.nn.Module
    scheme: torch.nn.Module
    lm_head: torch.Tensor
    vocab: int
    acceptance: AcceptanceOverride
    aux_stream: torch.Tensor
    threshold: float | None
    store: RoundStates

    @property
    def weight(self) -> torch.Tensor:
        return self.lm_head[: self.vocab]

    def decode(self, logits: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        return self.scheme.decode_unmasked(logits, None, self.weight, values)

    def round_end(self) -> SteadyRoundEnd:
        return SteadyRoundEnd(K, MAX_ROUNDS, self.vocab, self.decode, self.acceptance, self.threshold, self.aux_stream, self.store)

    def base(self, logits: torch.Tensor, starts: list[int], states: list[RoundState], record: bool = False) -> dict[str, torch.Tensor]:
        return base_round_end(self.reference_scheme, self.weight, logits, starts, states, self.acceptance, self.aux_stream, self.threshold, record)


def build_fixture(device: torch.device, threshold: float | None) -> Fixture:
    reference_scheme, scheme, lm_head, vocab = build_schemes(device)
    reference_scheme.score_table(lm_head[:vocab])
    use_round_engine(scheme, lm_head[:vocab])
    aux_stream = reference_scheme.sample_prior((AUX_STREAM_LENGTH,), device=device, generator=torch.Generator(device=device).manual_seed(0))
    return Fixture(reference_scheme, scheme, lm_head, vocab, AcceptanceOverride(K, device), aux_stream, threshold, RoundStates(K, MAX_ROUNDS, device))


def build_schemes(device: torch.device) -> tuple[torch.nn.Module, torch.nn.Module, torch.Tensor, int]:
    config = json.loads((REPO / "models" / "plm-1.3b" / "config.json").read_text())
    namespace = SimpleNamespace(hidden_size=config["hidden_size"], text_vocab_size=config["text_vocab_size"], auxiliary_scheme=config["auxiliary_scheme"])
    generator = torch.Generator(device=device).manual_seed(0)
    vocab, hidden = config["text_vocab_size"], config["hidden_size"]
    padded = -(-vocab // 64) * 64
    lm_head = torch.zeros(padded, hidden, dtype=torch.float16, device=device)
    lm_head[:vocab].normal_(0.0, 0.02, generator=generator)
    schemes = []
    for _ in range(2):
        scheme = build_auxiliary_scheme(namespace, dtype=torch.float16).to(device)
        scheme.auxiliary_vocabulary.copy_(torch.rand(scheme.auxiliary_vocabulary.shape, generator=generator, device=device).sub_(0.5).mul_(2e-3).half())
        schemes.append(scheme)
    schemes[1].auxiliary_vocabulary.copy_(schemes[0].auxiliary_vocabulary)
    return schemes[0], schemes[1], lm_head, vocab


def make_states(n_rounds: int, vocab: int, device: torch.device, generator: torch.Generator) -> list[RoundState]:
    """Slots ``0..n_rounds - 1`` of a fresh store, each holding a full chain."""
    store = RoundStates(K, n_rounds, device)
    states = []
    for slot in range(n_rounds):
        state = store.activate(slot, 0)
        state.n_pending = K - 1
        state.allocate()
        state.pending_buf.copy_(torch.randint(vocab, (K - 1,), generator=generator, device=device))
        state.base_t.fill_(int(torch.randint(5000, (1,), generator=generator, device=device)))
        state.draw_seed.fill_(int(torch.randint(1 << 16, (1,), generator=generator, device=device)))
        states.append(state)
    return states


def load_states(store: RoundStates, states: list[RoundState]) -> torch.Tensor:
    """``states`` copied into slots ``0..len(states) - 1`` of the round end's store; returns those slots."""
    count = len(states)
    reference = states[0].store
    store.pending[:count].copy_(reference.pending[:count])
    store.base_t[:count].copy_(reference.base_t[:count])
    store.draw_seed[:count].copy_(reference.draw_seed[:count])
    store.n_pending[:count] = K - 1
    return torch.arange(count, device=store.device)


def base_round_end(scheme: torch.nn.Module, weight: torch.Tensor, logits: torch.Tensor, starts_host: list[int], states: list[RoundState],
                   acceptance: AcceptanceOverride, aux_stream: torch.Tensor, threshold: float | None, record: bool = False) -> dict[str, torch.Tensor]:
    """The base sampler's ``_rounds`` for one group of full rounds, op for op."""
    device = logits.device
    argmax = logits.argmax(dim=-1)
    n_hyp, width = states[0].n_hyp, states[0].width
    starts = torch.tensor(starts_host, dtype=torch.int64).pin_memory().to(device, non_blocking=True)
    verify_index = (starts[:, None] + torch.arange(n_hyp, device=device)).flatten()
    hyp_tokens = argmax[starts[:, None] + torch.arange(n_hyp, width, device=device)]
    verify_logits = logits[verify_index]
    bases = torch.stack([state.base_t for state in states])
    values = aux_stream[(bases[:, None] + torch.arange(n_hyp, device=device)).flatten() % AUX_STREAM_LENGTH]
    verify_tokens = scheme.decode_unmasked(verify_logits, None, weight, values).view(len(states), n_hyp)
    pending = torch.stack([state.pending for state in states])
    accepted = verify_tokens[:, :-1] == pending
    probs = torch.softmax(verify_logits.view(len(states), n_hyp, -1)[:, :-1].float(), dim=-1)
    own = probs.gather(2, pending[..., None])
    mass_ahead = (probs * (probs > own)).sum(dim=-1)
    in_nucleus = (mass_ahead < (threshold or 0.0)) | (own.squeeze(-1) >= probs.amax(dim=-1))
    if threshold is not None:
        accepted = accepted | in_nucleus
    model_num_correct = accepted.to(torch.int64).cumprod(dim=1).sum(dim=1)
    num_correct = acceptance.num_correct(torch.stack([state.draw_seed for state in states]), bases, n_hyp, model_num_correct)
    sampled = torch.full((len(states), width), -1, dtype=torch.long, device=device)
    columns = torch.arange(pending.shape[1], device=device)
    sampled[:, : pending.shape[1]] = torch.where(columns < num_correct[:, None], pending, -1)
    sampled[torch.arange(len(states), device=device), num_correct] = verify_tokens.gather(1, num_correct[:, None]).squeeze(1)
    blocks = hyp_tokens[:, : K * K].reshape(len(states), K, K)[torch.arange(len(states), device=device), num_correct]
    if record:
        record_rounds(states, hyp_tokens, num_correct)
    return {"verify_tokens": verify_tokens, "in_nucleus": in_nucleus, "mass_ahead": mass_ahead, "model_num_correct": model_num_correct,
            "num_correct": num_correct, "sampled": sampled, "num_sampled": (num_correct + 1).int(), "num_rejected": (width - num_correct - 1).int(),
            "next_pending": blocks[:, 1:K], "next_base_t": bases + num_correct + 1}


def make_logits(n_rows: int, lm_head: torch.Tensor, scale: float, generator: torch.Generator, vocab: int) -> torch.Tensor:
    hidden = torch.randn(n_rows, lm_head.shape[1], generator=generator, device=lm_head.device).mul_(scale).half()
    return torch.nn.functional.linear(hidden, lm_head)[:, :vocab]


def check(args: argparse.Namespace, fixture: Fixture) -> int:
    device, vocab = fixture.lm_head.device, fixture.vocab
    round_end = fixture.round_end()
    failures = 0
    for scale in args.scales:
        for n_rounds in args.rounds:
            for trial in range(args.trials):
                generator = torch.Generator(device=device).manual_seed(1000 * n_rounds + trial)
                # Odd trials leave three foreign rows after every round, as a step mixing in other requests would.
                stride = WIDTH + 3 * (trial % 2)
                logits = make_logits(n_rounds * stride, fixture.lm_head, scale, generator, vocab)
                states = make_states(n_rounds, vocab, device, generator)
                starts = [stride * index for index in range(n_rounds)]
                # Some chains agree with their verify rows, so the model's own count is not always zero.
                reference = fixture.base(logits, starts, states)
                for state, row in zip(states[::2], reference["verify_tokens"][::2]):
                    state.pending_buf.copy_(row[: K - 1])
                reference = fixture.base(logits, starts, states)
                result = {}
                for _ in range(3):  # eager, capture, replay
                    slots = load_states(fixture.store, states)
                    result = {name: value.clone() for name, value in round_end.run(logits, starts if trial % 2 else None, slots).items()}
                failures += compare(scale, n_rounds, trial, reference, result, round_end)
                if not (torch.equal(fixture.store.pending[:n_rounds], reference["next_pending"]) and torch.equal(fixture.store.base_t[:n_rounds], reference["next_base_t"])):
                    print("  round states: next chains or stream positions differ")
                    failures += 1
    print(f"check: {failures} failing comparisons")
    return failures


def compare(scale: float, n_rounds: int, trial: int, reference: dict[str, torch.Tensor], result: dict[str, torch.Tensor], round_end: SteadyRoundEnd) -> int:
    failures = 0
    in_nucleus = result["in_nucleus"].bool() if "in_nucleus" in result else reference["in_nucleus"]
    flips = in_nucleus != reference["in_nucleus"]
    gap = (reference["mass_ahead"] - (round_end.nucleus_threshold or 0.0)).abs()
    line = f"scale {scale:g} rounds {n_rounds:4d} trial {trial}: nucleus accepts {int(reference['in_nucleus'].sum())}/{reference['in_nucleus'].numel()}, flips {int(flips.sum())}"
    if flips.any():
        line += f" (|mass-T| at flips max {float(gap[flips].max()):.2e})"
    if not bool((reference["sampled"][:, K:] == -1).all()):
        line += " | base emitted past column k"
        failures += 1
    reference = {**reference, "sampled": reference["sampled"][:, :K]}
    for name in ("model_num_correct", "num_correct", "sampled", "num_sampled", "num_rejected", "next_pending", "next_base_t"):
        if not torch.equal(result[name].to(reference[name].dtype), reference[name]):
            mismatch = (result[name].to(reference[name].dtype) != reference[name]).reshape(n_rounds, -1).any(-1)
            line += f" | {name} differs in {int(mismatch.sum())} rounds"
            failures += 1
    print(line, flush=True)
    return failures


def time_paths(args: argparse.Namespace, fixture: Fixture) -> None:
    round_end = fixture.round_end()
    print(f"{'rounds':>6s} {'path':>10s} {'host ms':>8s} {'wall ms':>8s}")
    for n_rounds in args.rounds:
        logits, states, starts = step_inputs(fixture, n_rounds)
        slots = load_states(fixture.store, states)

        def new_path() -> None:
            round_end.run(logits, None, slots)

        paths: dict[str, Callable[[], object]] = {"base": lambda: fixture.base(logits, starts, states, record=True), "new": new_path}
        for name, path in paths.items():
            for _ in range(5):
                path()
            torch.cuda.synchronize()
            host, wall = [], []
            for _ in range(args.iterations):
                started = time.perf_counter()
                path()
                host.append(time.perf_counter() - started)
                torch.cuda.synchronize()
                wall.append(time.perf_counter() - started)
            print(f"{n_rounds:>6d} {name:>10s} {1e3 * sorted(host)[len(host) // 2]:>8.3f} {1e3 * sorted(wall)[len(wall) // 2]:>8.3f}", flush=True)


def step_inputs(fixture: Fixture, n_rounds: int) -> tuple[torch.Tensor, list[RoundState], list[int]]:
    generator = torch.Generator(device=fixture.lm_head.device).manual_seed(n_rounds)
    logits = make_logits(n_rounds * WIDTH, fixture.lm_head, 1.0, generator, fixture.vocab)
    return logits, make_states(n_rounds, fixture.vocab, fixture.lm_head.device, generator), [WIDTH * index for index in range(n_rounds)]


def profile_paths(args: argparse.Namespace, fixture: Fixture) -> None:
    """Kernel times of both paths at each round count, the new one run eagerly so each kernel shows."""
    round_end = fixture.round_end()
    round_end.use_graphs = False
    for n_rounds in args.rounds:
        logits, states, starts = step_inputs(fixture, n_rounds)
        slots = load_states(fixture.store, states)
        paths: dict[str, Callable[[], object]] = {"base": lambda: fixture.base(logits, starts, states), "new": lambda: round_end.run(logits, None, slots)}
        for name, path in paths.items():
            for _ in range(3):
                path()
            torch.cuda.synchronize()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as profiler:
                for _ in range(10):
                    path()
                torch.cuda.synchronize()
            print(f"=== {name} rounds {n_rounds} (10 calls)")
            print(profiler.key_averages().table(sort_by="self_cuda_time_total", row_limit=25, max_name_column_width=70))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rounds", type=int, nargs="+", default=[1, 4, 16, 64, 149])
    parser.add_argument("--scales", type=float, nargs="+", default=[1.0, 4.0])
    parser.add_argument("--trials", type=int, default=2)
    parser.add_argument("--time", action="store_true")
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--profile", action="store_true", help="kernel tables of both paths instead of the check")
    parser.add_argument("--exact", action="store_true", help="exact matching: no nucleus test in either path")
    args = parser.parse_args()
    # Not inference_mode: vLLM's lm_head is an ordinary parameter, whose version counter keys the score table.
    with torch.no_grad():
        fixture = build_fixture(torch.device("cuda"), None if args.exact else NUCLEUS)
        if args.profile:
            profile_paths(args, fixture)
            return
        failures = check(args, fixture)
        if args.time:
            time_paths(args, fixture)
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
