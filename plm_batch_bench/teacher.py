"""Lockstep comparison of two implementations of a round (``PLM_TEACHER=record:PATH`` or ``replay:PATH``).

Token parity only judges changes that keep every kernel's arithmetic: an fp16 kernel that sums in another order
flips a near-tie argmax somewhere in a 110-row round, and from there the two runs see different inputs. Here a
reference run records, per user and output position, every row's argmax, its largest logit and the verify
decode; a replaying run compares its own against them and then continues with the reference's tokens, so both
runs keep seeing the same inputs and every row of every round is compared, not just the rows before the first
flip. A correct kernel change leaves a few near-tie rows disagreeing and the logits within fp16 noise; a broken
one disagrees on most rows.

With the real outcome (``acceptance.REAL_OUTCOME_ENV``) a round's acceptance of its chain also decides the path, so it is
recorded too and handed back like the tokens; a replay then reports the tokens/call its own acceptance would have given
on the reference's inputs, beside the reference's. A real-outcome replay refuses a reference recorded without it; elsewhere the draw
decides the path, and against such a reference each round keeps its own acceptance.
"""

from __future__ import annotations

import atexit
import json
import os
from pathlib import Path

import torch

from .acceptance import REAL_OUTCOME_ENV, real_outcome

ENV = "PLM_TEACHER"


class Teacher:
    def __init__(self, spec: str) -> None:
        mode, path = spec.split(":", 1)
        if mode not in ("record", "replay"):
            raise ValueError(f"{ENV} must be record:PATH or replay:PATH, got {spec!r}")
        self.recording = mode == "record"
        self.path = Path(path)
        # A key recurs when a later batch serves the same prompt again: matched by occurrence, in order.
        # Each record is (row argmax, row max, verify tokens), plus the chain's acceptance when the round passed one.
        self.records: dict[tuple[int, int, int], list[tuple[torch.Tensor, ...]]] = {} if self.recording else torch.load(self.path)
        if not self.recording and real_outcome() and not self._records_acceptance():
            raise ValueError(f"{self.path} was recorded without each round's acceptance, which {REAL_OUTCOME_ENV}=1 replays; record it again in real mode")
        self.occurrences: dict[tuple[int, int, int], int] = {}
        self.stats = {"rounds": 0, "rows": 0, "argmax_mismatches": 0, "verify_rows": 0, "verify_mismatches": 0, "missing": 0,
                      "max_abs_row_max_diff": 0.0, "sum_abs_row_max_diff": 0.0}
        self.acceptance_stats = {"accept_rounds": 0, "accept_positions": 0, "accept_mismatches": 0, "own_tokens": 0, "reference_tokens": 0}
        atexit.register(self.finish)

    def _records_acceptance(self) -> bool:
        return all(len(record) > 3 for records in self.records.values() for record in records)

    def exchange(self, draw_seeds: torch.Tensor, base_t: torch.Tensor, row_argmax: torch.Tensor, row_max: torch.Tensor,
                 verify_tokens: torch.Tensor, accepted: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """``[requests, rows]`` argmax and max logit, ``[requests, n]`` verify tokens, ``[requests, n - 1]`` acceptance of the chain (or ``None``);
        returns the argmax, verify tokens and acceptance to go on with."""
        keys = [(seed, position, row_argmax.shape[1]) for seed, position in zip(draw_seeds.tolist(), base_t.tolist())]
        argmax_host, max_host, verify_host = row_argmax.cpu(), row_max.float().cpu(), verify_tokens.cpu()
        accepted_host = accepted.bool().cpu() if accepted is not None else None
        if self.recording:
            self._record(keys, argmax_host, max_host, verify_host, accepted_host)
            return row_argmax, verify_tokens, accepted
        self._replay(keys, argmax_host, max_host, verify_host, accepted_host)
        return argmax_host.to(row_argmax.device), verify_host.to(verify_tokens.device), accepted_host.to(accepted.device) if accepted is not None else None

    def _record(self, keys: list[tuple[int, int, int]], argmax: torch.Tensor, row_max: torch.Tensor, verify: torch.Tensor, accepted: torch.Tensor | None) -> None:
        for index, key in enumerate(keys):
            record = (argmax[index].clone(), row_max[index].clone(), verify[index].clone())
            if accepted is not None:
                record += (accepted[index].clone(),)
            self.records.setdefault(key, []).append(record)

    def _replay(self, keys: list[tuple[int, int, int]], argmax: torch.Tensor, row_max: torch.Tensor, verify: torch.Tensor, accepted: torch.Tensor | None) -> None:
        """Compares each round with the reference's, then overwrites it in place with the reference's values."""
        for index, key in enumerate(keys):
            occurrence = self.occurrences.get(key, 0)
            self.occurrences[key] = occurrence + 1
            recorded = self.records.get(key, [])
            reference = recorded[occurrence] if occurrence < len(recorded) else None
            # A request resumed after preemption restarts its chain, so its round at a position can verify fewer rows than the reference's.
            if reference is None or reference[2].shape != verify[index].shape:
                self.stats["missing"] += 1
                continue
            self._compare(argmax[index], row_max[index], verify[index], reference)
            argmax[index], verify[index] = reference[0], reference[2]
            if accepted is not None and len(reference) > 3:
                self._compare_acceptance(accepted[index], reference[3])
                accepted[index] = reference[3]

    def _compare_acceptance(self, accepted: torch.Tensor, reference: torch.Tensor) -> None:
        """Tokens a round emits: its leading accepted chain tokens, then the verify token after them."""
        stats = self.acceptance_stats
        stats["accept_rounds"] += 1
        stats["accept_positions"] += accepted.numel()
        stats["accept_mismatches"] += int((accepted != reference).sum())
        stats["own_tokens"] += int(accepted.to(torch.int64).cumprod(0).sum()) + 1
        stats["reference_tokens"] += int(reference.to(torch.int64).cumprod(0).sum()) + 1

    def _compare(self, argmax: torch.Tensor, row_max: torch.Tensor, verify: torch.Tensor, reference: tuple) -> None:
        difference = (row_max - reference[1]).abs()
        self.stats["rounds"] += 1
        self.stats["rows"] += argmax.numel()
        self.stats["argmax_mismatches"] += int((argmax != reference[0]).sum())
        self.stats["verify_rows"] += verify.numel()
        self.stats["verify_mismatches"] += int((verify != reference[2]).sum())
        self.stats["max_abs_row_max_diff"] = max(self.stats["max_abs_row_max_diff"], float(difference.max()))
        self.stats["sum_abs_row_max_diff"] += float(difference.sum())

    def finish(self) -> None:
        if self.recording:
            torch.save(self.records, self.path)
            print(f"teacher: recorded {sum(map(len, self.records.values()))} rounds to {self.path}", flush=True)
            return
        stats = dict(self.stats)
        stats["argmax_agreement"] = 1 - stats["argmax_mismatches"] / max(stats["rows"], 1)
        stats["verify_agreement"] = 1 - stats["verify_mismatches"] / max(stats["verify_rows"], 1)
        stats["mean_abs_row_max_diff"] = stats.pop("sum_abs_row_max_diff") / max(stats["rows"], 1)
        if self.acceptance_stats["accept_rounds"]:
            stats |= self._acceptance_summary()
        Path(str(self.path) + ".replay.json").write_text(json.dumps(stats, indent=1))
        print("teacher: " + json.dumps(stats), flush=True)

    def _acceptance_summary(self) -> dict[str, float]:
        stats = self.acceptance_stats
        return stats | {"accept_agreement": 1 - stats["accept_mismatches"] / max(stats["accept_positions"], 1),
                        "own_tokens_per_call": stats["own_tokens"] / stats["accept_rounds"],
                        "reference_tokens_per_call": stats["reference_tokens"] / stats["accept_rounds"]}


_TEACHER: Teacher | None = None


def active_teacher() -> Teacher | None:
    global _TEACHER
    spec = os.environ.get(ENV)
    if spec and _TEACHER is None:
        _TEACHER = Teacher(spec)
    return _TEACHER


__all__ = ["ENV", "Teacher", "active_teacher"]
