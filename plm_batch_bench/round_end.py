"""The round end of every full round in a step at once, replayed as one CUDA graph per round count.

A full round (``n_hyp == k``) runs the same fixed-shape work whatever its request: the verify decode of its k
verify rows, the nucleus statistics of its k - 1 chained rows, the argmax of its k * k hypothesis rows, then the
acceptance count, the draw, the emitted tokens and the next chain. Outside the graph, the step's request slots
are staged into a persistent buffer, and one kernel copies the verify rows out of this step's logits and takes the
hypothesis argmaxes; the graph does the rest -- it gathers each round's chain, stream position and draw seed from
the round states, writes the next chain and position back, and runs the nucleus statistics on a second stream
beside the decode. A round count runs eagerly the first time it is seen, which compiles and autotunes every kernel
at its shapes, and is captured the second time. Both run on the capture stream in one memory pool, so a capture finds
its temporaries already cached by the eager run: an allocation that misses the cache mid-capture cannot free the
device's other cached blocks to make room, and fails once the KV cache has taken the rest of the device. A lockstep teacher (``teacher.py``) runs every round count eagerly,
since it reads the rows on the host between the decode and the rest.
"""

from __future__ import annotations

import os
from typing import Any, Callable

import torch

from .device_copy import on_device
from .exact_topk import exact_topk
from .exact_topk import supports as exact_topk_supports
from .iterate_fast_ptp import FastVoronoi
from .round import RoundStates
from .round_kernels import SPLIT_SCAN_ENV, assignment_argmin, finish_rounds, gather_rounds, nucleus, row_splits, split_round_logits

GRAPHS_ENV = "PLM_ROUND_END_GRAPHS"
# vLLM pads the lm_head to a multiple of 64 rows; the engine's 64-wide tiles read the padded row in place.
VOCAB_PAD = 64


class RoundVoronoi(FastVoronoi):
    """``FastVoronoi`` with the final argmin as one Triton kernel instead of a shape-specialised ``torch.compile``, the shortlist's
    top-k's as Triton sorts for a few rows, and its scan split over the vocabulary for a few rows."""

    def argmin(self, tokens: torch.Tensor, bias: torch.Tensor, chunk: int = 2048) -> torch.Tensor:
        return assignment_argmin(self.table, tokens, bias)

    def topk(self, x: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The shortlist's two top-k's, as Triton sorts with torch's exact output where a round end has few rows."""
        return exact_topk(x, k) if exact_topk_supports(x, k) else x.topk(k, dim=-1)

    def scan(self, logits: torch.Tensor, tile: int, splits: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """A round end of a few rows splits each row's vocabulary over several programs (``row_splits``), which changes only the order
        of the normaliser's fp32 sum."""
        if splits is None and os.environ.get(SPLIT_SCAN_ENV, "1") != "0":
            splits = row_splits(logits.shape[0], logits.device, self.scan_splits)
        return super().scan(logits, tile, splits)


def use_round_engine(scheme, output_weight: torch.Tensor) -> None:
    """Point an iterate scheme's decode at ``RoundVoronoi``; the tables are built first, so a rebuild would not undo it."""
    scheme.score_table(output_weight)
    if not isinstance(scheme._engine, RoundVoronoi):
        scheme._engine = RoundVoronoi.from_engine(scheme._engine)


class SteadyRoundEnd:
    def __init__(self, k: int, max_rounds: int, vocab_size: int, decode: Callable[[torch.Tensor, torch.Tensor], torch.Tensor], acceptance,
                 nucleus_threshold: float | None, aux_stream: torch.Tensor, store: RoundStates, teacher: Any = None) -> None:
        self.k, self.width, self.vocab_size, self.max_rounds = k, k * k + k, vocab_size, max_rounds
        self.decode = decode
        self.nucleus_threshold = nucleus_threshold
        self.aux_stream = aux_stream
        self.store = store
        self.teacher = teacher
        self.uniforms = acceptance.uniforms
        self.cdf = acceptance.cdfs[k].contiguous()
        self.real_outcome = acceptance.real_outcome
        self.use_graphs = os.environ.get(GRAPHS_ENV, "1") != "0" and teacher is None
        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.warmed: set[int] = set()
        self.pool: torch.cuda.MemPool | None = None
        self.verify_logits: torch.Tensor | None = None

    def run(self, logits: torch.Tensor, starts: list[int] | None, slots: torch.Tensor) -> dict[str, torch.Tensor]:
        """The outputs of the rounds of request ``slots`` whose first logit rows are ``starts`` (``None``: round ``r`` at row
        ``r * width``); each slot's chain and stream position in the round states move on to the next round.

        Views of persistent buffers, valid until the next call: a caller that hands one on clones it.
        """
        n_rounds = slots.shape[0]
        self._allocate(logits)
        self._stage(logits, starts, slots)
        if self.teacher is None:
            self._replay(n_rounds)
        else:
            self._compute(n_rounds, lambda verify_tokens, in_nucleus: self._lockstep(logits, starts, n_rounds, verify_tokens, in_nucleus))
        outputs = {name: buffer[:n_rounds] for name, buffer in self.outputs.items()}
        if self.nucleus_threshold is not None:
            outputs["in_nucleus"] = self.in_nucleus[:n_rounds]
        return outputs

    def _allocate(self, logits: torch.Tensor) -> None:
        if self.verify_logits is not None:
            return
        k, rounds, device = self.k, self.max_rounds, logits.device
        padded_vocab = -(-self.vocab_size // VOCAB_PAD) * VOCAB_PAD
        self.verify_logits = torch.full((rounds * k, padded_vocab), float("-inf"), dtype=logits.dtype, device=device)
        self.hyp_argmax = torch.zeros(rounds, k * k, dtype=torch.int64, device=device)
        self.starts = torch.zeros(rounds, dtype=torch.int64, device=device)
        self.slots = torch.zeros(rounds, dtype=torch.int64, device=device)
        self.pending = torch.zeros(rounds, k - 1, dtype=torch.int64, device=device)
        self.base_t = torch.zeros(rounds, dtype=torch.int64, device=device)
        self.draw_seed = torch.zeros(rounds, dtype=torch.int64, device=device)
        self.values = torch.zeros(rounds, k, dtype=torch.int64, device=device)
        self.in_nucleus = torch.zeros(rounds, k - 1, dtype=torch.int8, device=device)
        self.nucleus_stream = torch.cuda.Stream(device)
        self.capture_stream = torch.cuda.Stream(device)
        self.pool = torch.cuda.MemPool()
        shapes = {"sampled": (rounds, k), "num_sampled": (rounds,), "num_rejected": (rounds,), "model_num_correct": (rounds,), "num_correct": (rounds,),
                  "next_pending": (rounds, k - 1), "next_base_t": (rounds,)}
        self.outputs = {name: torch.zeros(shape, dtype=torch.int32 if name in ("num_sampled", "num_rejected") else torch.int64, device=device)
                        for name, shape in shapes.items()}

    def _stage(self, logits: torch.Tensor, starts: list[int] | None, slots: torch.Tensor) -> None:
        n_rounds = slots.shape[0]
        self.slots[:n_rounds].copy_(slots)
        starts_on_device = None
        if starts is not None:
            starts_on_device = self.starts[:n_rounds]
            starts_on_device.copy_(on_device(starts, logits.device), non_blocking=True)
        split_round_logits(logits, starts_on_device, n_rounds, self.k, self.verify_logits, self.hyp_argmax)

    def _replay(self, n_rounds: int) -> None:
        graph = self.graphs.get(n_rounds)
        if graph is not None:
            graph.replay()
            return
        if not self.use_graphs:
            self._compute(n_rounds)
        elif n_rounds not in self.warmed:
            self._warm(n_rounds)
            self.warmed.add(n_rounds)
        else:
            self.graphs[n_rounds] = self._capture(n_rounds)
            self.graphs[n_rounds].replay()

    def _warm(self, n_rounds: int) -> None:
        self.capture_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.capture_stream), torch.cuda.use_mem_pool(self.pool):
            self._compute(n_rounds)
        torch.cuda.current_stream().wait_stream(self.capture_stream)

    def _capture(self, n_rounds: int) -> torch.cuda.CUDAGraph:
        """Captured without ``torch.cuda.graph``'s cleanup: emptying the device and pinned host caches mid-serving costs every later allocation."""
        graph = torch.cuda.CUDAGraph()
        self.capture_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.capture_stream):
            graph.capture_begin(pool=self.pool.id, capture_error_mode="thread_local")
            try:
                self._compute(n_rounds)
            except BaseException:
                _end_failed_capture(graph)
                raise
            graph.capture_end()
        torch.cuda.current_stream().wait_stream(self.capture_stream)
        return graph

    def _compute(self, n_rounds: int, lockstep: Callable[[torch.Tensor, torch.Tensor | None], torch.Tensor] | None = None) -> None:
        self._gather_states(n_rounds)
        forked = self._fork_nucleus(n_rounds)
        verify_tokens = self._decode_verify_rows(n_rounds)
        if forked:
            torch.cuda.current_stream().wait_stream(self.nucleus_stream)
        in_nucleus = self.in_nucleus[:n_rounds] if forked else None
        if lockstep is not None:
            verify_tokens = lockstep(verify_tokens, in_nucleus)
        outputs = {name: buffer[:n_rounds] for name, buffer in self.outputs.items()}
        # Each slot's next chain and stream position go back into the round states; its chain length stays k - 1, as a full round leaves it.
        finish_rounds(verify_tokens, self.pending[:n_rounds], in_nucleus, self.hyp_argmax[:n_rounds], self.draw_seed[:n_rounds], self.base_t[:n_rounds],
                      self.uniforms, self.cdf, outputs, self.slots[:n_rounds], self.store.pending, self.store.base_t, self.real_outcome)

    def _gather_states(self, n_rounds: int) -> None:
        gather_rounds(self.slots[:n_rounds], self.store.pending, self.store.base_t, self.store.draw_seed, self.aux_stream, self.pending[:n_rounds],
                      self.base_t[:n_rounds], self.draw_seed[:n_rounds], self.values[:n_rounds])

    def _lockstep(self, logits: torch.Tensor, starts: list[int] | None, n_rounds: int, verify_tokens: torch.Tensor, in_nucleus: torch.Tensor | None) -> torch.Tensor:
        """Every row's argmax (the verify rows' by torch, the hypothesis rows' by the split kernel) and each chain token's acceptance to the
        teacher, which hands back the reference's hypothesis argmaxes, verify tokens and acceptance to go on with."""
        first_rows = on_device(starts, logits.device) if starts is not None else torch.arange(n_rounds, device=logits.device) * self.width
        round_logits = logits[first_rows[:, None] + torch.arange(self.width, device=logits.device)]
        verify_argmax = round_logits[:, : self.k].argmax(dim=-1)
        accepted = verify_tokens[:, :-1] == self.pending[:n_rounds]
        if in_nucleus is not None:
            accepted |= in_nucleus.bool()
        row_argmax, verify_tokens, accepted = self.teacher.exchange(self.draw_seed[:n_rounds], self.base_t[:n_rounds],
                                                                    torch.cat([verify_argmax, self.hyp_argmax[:n_rounds]], 1), round_logits.amax(dim=-1),
                                                                    verify_tokens, accepted)
        self.hyp_argmax[:n_rounds].copy_(row_argmax[:, self.k :])
        # The finish kernel accepts a chain token that matches the verify decode or lies in the nucleus: the whole acceptance in the nucleus
        # slot makes it accept exactly what the reference accepted (under exact match the reference's verify tokens already do).
        if in_nucleus is not None:
            in_nucleus.copy_(accepted)
        return verify_tokens

    def _decode_verify_rows(self, n_rounds: int) -> torch.Tensor:
        verify = self.verify_logits[: n_rounds * self.k, : self.vocab_size]
        return self.decode(verify, self.values[:n_rounds].flatten()).view(n_rounds, self.k)

    def _fork_nucleus(self, n_rounds: int) -> bool:
        """The nucleus statistics beside the verify decode: both only read the verify rows, and a few rounds leave the GPU idle."""
        if self.nucleus_threshold is None:
            return False
        self.nucleus_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.nucleus_stream):
            nucleus(self.verify_logits[: n_rounds * self.k], self.vocab_size, self.pending[:n_rounds], self.nucleus_threshold, self.in_nucleus[:n_rounds])
        return True


def _end_failed_capture(graph: torch.cuda.CUDAGraph) -> None:
    """Leaves capture mode, so the error that broke the capture surfaces instead of the next stream sync failing on a capture left open."""
    try:
        graph.capture_end()
    except RuntimeError:
        pass


__all__ = ["RoundVoronoi", "use_round_engine", "SteadyRoundEnd"]
