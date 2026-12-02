"""One kernel for the whole Sinkhorn anneal of ``iterate_assignment_ptp.Voronoi.fit``.

The shipped ``fit`` is a Python loop: each of ``rounds * iterations`` sweeps launches the Triton
sweep kernel plus ten torch elementwise kernels over a ``(N, 128)`` vector, so a 24-sweep fit is
~312 launches of ~1.1 us each for a few microseconds of arithmetic. Inside a captured CUDA graph
that is pure launch cost, and at the 1.3B it is ~13% of the round.

The whole per-problem state -- the condensed ``(K, A)`` candidate table, one factor per target and
one soft load per target -- is small enough for a single CTA, so one program can run every sweep
for one problem and the launches collapse to one.

The arithmetic is kept identical to the reference, element by element: the same packed-key decode,
the same ``(K, BLOCK)`` tile and ``axis=0`` softmax, the same atomic accumulation of the load, the
same clamp/relax/anneal update in float32. ``load`` is accumulated with atomics in the reference
too, so neither version is bitwise reproducible run to run (measured: bias moves ~2.4e-7 between
two calls of the shipped engine on identical input, while sigma does not move at all); the bar the
fused kernel has to clear is therefore the assignment, and `d1/gate_engine.py` checks it.
"""

from __future__ import annotations

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except ImportError:  # pragma: no cover
    HAVE_TRITON = False


from . import iterate_assignment_ptp as _engine
LOAD_FLOOR, STEP_LIMIT, Voronoi = _engine.LOAD_FLOOR, _engine.STEP_LIMIT, _engine.Voronoi

__all__ = ["FusedVoronoi"]


if HAVE_TRITON:

    @triton.jit
    def _fit_kernel(key_ptr, counts_ptr, offset_ptr, unit_ptr, out_ptr, load_ptr, corr_ptr,
                    stride_key_n, stride_m_n,
                    epsilon, anneal, relax, load_floor, step_limit,
                    M: tl.constexpr, K: tl.constexpr, A: tl.constexpr, ITERATIONS: tl.constexpr):
        problem = tl.program_id(0)
        target_row = tl.arange(0, M)
        corr_base = corr_ptr + problem * stride_m_n + target_row
        load_base = load_ptr + problem * stride_m_n + target_row

        counts = tl.load(counts_ptr + problem * stride_m_n + target_row)
        unit = tl.load(unit_ptr + problem)
        share = tl.log(tl.maximum(counts.to(tl.float32), 1e-9))
        temperature = epsilon * unit
        bound = step_limit * unit
        correction = tl.zeros([M], tl.float32)
        tl.store(corr_base, correction, cache_modifier=".cg")

        # The condensed problem never changes during the anneal, so it is decoded once and the
        # sweep reduces to one gather of the factors plus the softmax.
        packed = tl.load(key_ptr + problem * stride_key_n
                         + tl.arange(0, K)[:, None] * A + tl.arange(0, A)[None, :])
        target = packed & 0x7F
        carried = packed & ~0x7F
        base_cost = tl.where(carried >= 0, carried, carried ^ 0x7FFFFFFF).to(tl.float32, bitcast=True)
        scatter = load_ptr + problem * stride_m_n + target
        gather = corr_ptr + problem * stride_m_n + target
        tl.debug_barrier()

        for _ in range(ITERATIONS):
            tl.store(load_base, tl.zeros([M], tl.float32), cache_modifier=".cg")
            tl.debug_barrier()
            # Only this CTA writes the factors, and the barrier orders its stores before these loads, so L1 may serve the gather.
            cost = base_cost + tl.load(gather)
            weight = -cost / temperature
            weight = tl.exp(weight - tl.max(weight, axis=0)[None, :])
            weight = weight / tl.sum(weight, axis=0)[None, :]
            # Relaxed: the barrier after the sweep orders the adds; the default acq_rel fence on each of the ~4k adds costs ~40 us a round.
            tl.atomic_add(scatter, weight, sem="relaxed")
            tl.debug_barrier()

            load = tl.load(load_base, cache_modifier=".cg")
            step = temperature * (tl.log(tl.maximum(load, load_floor)) - share)
            step = tl.minimum(tl.maximum(step, -bound), bound)
            correction = correction + relax * step
            correction = tl.where(counts > 0, correction, 0.0)
            tl.store(corr_base, correction, cache_modifier=".cg")
            tl.debug_barrier()
            temperature *= anneal

        tl.store(out_ptr + problem * stride_m_n + target_row,
                 tl.load(offset_ptr + problem * stride_m_n + target_row) + correction)


class FusedVoronoi(Voronoi):
    """``Voronoi`` whose anneal is one launch per round instead of ~156."""

    # Fewer warps let more problems share an SM; the anneal is bound by the atomics' throughput, not by one problem's latency.
    num_warps = 8

    @classmethod
    def from_engine(cls, engine: Voronoi) -> "FusedVoronoi":
        fused = cls.__new__(cls)
        fused.table = engine.table
        fused.n_items = engine.n_items
        fused._columns = None
        return fused

    def spread(self, tokens: Tensor, sample: int = 64, chunk: int = 4096) -> Tensor:
        """``Voronoi.spread`` with its sampled columns kept, not rebuilt.

        The reference takes ``table[:, :sample].contiguous()`` on every call, which at inference is
        a 6.4 MB copy of a constant once per round. The values are identical, so this is free.
        """
        columns = getattr(self, "_columns", None)
        if columns is None or columns.shape[1] != sample:
            self._columns = columns = self.table[:, :sample].contiguous()
        units = []
        for start in range(0, tokens.shape[0], chunk):
            head = columns[tokens[start:start + chunk].long()]
            units.append((head.amax(1) - head.amin(1)).float().mean(-1))
        return torch.cat(units)[:, None]

    def fit(self, key: Tensor, counts: Tensor, offset: Tensor, unit: Tensor,
            iterations: int, epsilon: float, relax: float = 1.9,
            endpoint: float = 0.0087, limit: float = STEP_LIMIT) -> Tensor:
        n_problems, shortlist, n_items = key.shape
        n_targets = counts.shape[1]
        # Every axis becomes a `tl.arange`, so each has to be a power of two; the scheme already
        # requires that of `top_m` and the shortlist, and A is the auxiliary vocabulary.
        sizes = (n_items, n_targets, shortlist)
        if not HAVE_TRITON or key.device.type != "cuda" or any(size & (size - 1) for size in sizes):
            return super().fit(key, counts, offset, unit, iterations, epsilon, relax, endpoint, limit)

        out = torch.empty(n_problems, n_targets, dtype=torch.float32, device=key.device)
        scratch = torch.empty(2, n_problems, n_targets, dtype=torch.float32, device=key.device)
        _fit_kernel[(n_problems,)](
            key, counts.contiguous(), offset.float().contiguous(), unit.contiguous().view(-1),
            out, scratch[0], scratch[1],
            key.stride(0), n_targets,
            epsilon, (endpoint / epsilon) ** (1.0 / max(iterations, 1)), relax, LOAD_FLOOR, limit,
            M=n_targets, K=shortlist, A=n_items, ITERATIONS=iterations,
            num_warps=self.num_warps,
        )
        return out
