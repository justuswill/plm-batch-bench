"""Lockstep comparison of two implementations of a round (``PLM_TEACHER=record:PATH`` or ``replay:PATH``).

Token parity only judges changes that keep every kernel's arithmetic: an fp16 kernel that sums in another order
flips a near-tie argmax somewhere in a 110-row round, and from there the two runs see different inputs. Here a
reference run records, per user and output position, every row's argmax, its largest logit and the verify
decode; a replaying run compares its own against them and then continues with the reference's tokens, so both
runs keep seeing the same inputs and every row of every round is compared, not just the rows before the first
flip. A correct kernel change leaves a few near-tie rows disagreeing and the logits within fp16 noise; a broken
one disagrees on most rows.
"""

from __future__ import annotations

import atexit
import json
import os
from pathlib import Path

import torch

ENV = "PLM_TEACHER"


class Teacher:
    def __init__(self, spec: str) -> None:
        mode, path = spec.split(":", 1)
        if mode not in ("record", "replay"):
            raise ValueError(f"{ENV} must be record:PATH or replay:PATH, got {spec!r}")
        self.recording = mode == "record"
        self.path = Path(path)
        # A key recurs when a later batch serves the same prompt again: matched by occurrence, in order.
        self.records: dict[tuple[int, int, int], list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {} if self.recording else torch.load(self.path)
        self.occurrences: dict[tuple[int, int, int], int] = {}
        self.stats = {"rounds": 0, "rows": 0, "argmax_mismatches": 0, "verify_rows": 0, "verify_mismatches": 0, "missing": 0,
                      "max_abs_row_max_diff": 0.0, "sum_abs_row_max_diff": 0.0}
        atexit.register(self.finish)

    def exchange(self, draw_seeds: torch.Tensor, base_t: torch.Tensor, row_argmax: torch.Tensor, row_max: torch.Tensor,
                 verify_tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``[requests, rows]`` argmax and max logit, ``[requests, n]`` verify tokens; returns the argmax and verify tokens to go on with."""
        keys = [(seed, position, row_argmax.shape[1]) for seed, position in zip(draw_seeds.tolist(), base_t.tolist())]
        argmax_host, max_host, verify_host = row_argmax.cpu(), row_max.float().cpu(), verify_tokens.cpu()
        if self.recording:
            for index, key in enumerate(keys):
                self.records.setdefault(key, []).append((argmax_host[index].clone(), max_host[index].clone(), verify_host[index].clone()))
            return row_argmax, verify_tokens
        for index, key in enumerate(keys):
            occurrence = self.occurrences.get(key, 0)
            self.occurrences[key] = occurrence + 1
            recorded = self.records.get(key, [])
            reference = recorded[occurrence] if occurrence < len(recorded) else None
            # A request resumed after preemption restarts its chain, so its round at a position can verify fewer rows than the reference's.
            if reference is None or reference[2].shape != verify_host[index].shape:
                self.stats["missing"] += 1
                continue
            self._compare(argmax_host[index], max_host[index], verify_host[index], reference)
            argmax_host[index], verify_host[index] = reference[0], reference[2]
        return argmax_host.to(row_argmax.device), verify_host.to(verify_tokens.device)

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
        Path(str(self.path) + ".replay.json").write_text(json.dumps(stats, indent=1))
        print("teacher: " + json.dumps(stats), flush=True)


_TEACHER: Teacher | None = None


def active_teacher() -> Teacher | None:
    global _TEACHER
    spec = os.environ.get(ENV)
    if spec and _TEACHER is None:
        _TEACHER = Teacher(spec)
    return _TEACHER


__all__ = ["ENV", "Teacher", "active_teacher"]
