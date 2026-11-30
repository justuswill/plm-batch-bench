"""Proportional nearest-neighbour assignment of an auxiliary vocabulary to a token shortlist.

THE PROBLEM
-----------
A language model head emits dense logits over ``V`` tokens.  For each of ``N``
positions, hand every one of ``A`` auxiliary vectors to one of the ``M``
likeliest tokens, so that

  * each auxiliary vector goes to a token whose embedding it is close to, and
  * the number of auxiliaries per token follows ``softmax(logits)``.

Those two pull against each other: the unconstrained nearest neighbour puts 78%
of the vectors in the wrong cell, and hitting the shares exactly by a greedy
that ignores distance costs 24% of the available transport quality.

THE ANSWER
----------
Always a plain argmin::

    sigma(a) = argmin_m ( C[m, a] + b[m] )

a nearest-neighbour lookup under one additive factor per token.  ``b`` is the
dual variable of the transportation LP: it lifts the distance to a token that
drew more than its share and lowers it for one that drew less, and at the
optimal ``b`` the priced argmin *is* an optimal feasible assignment.  So this is
not a repair step bolted onto a nearest-neighbour rule -- it is the
nearest-neighbour rule, in the right units.  :meth:`Voronoi.certify` checks that
what comes back really is that argmin over all ``M`` targets.

On recorded Qwen-scale data (N=16384, V=151936, M=128, A=1024) the defaults land
within 0.2% of the optimum from a dense LP solve, with 1.4% of vectors in the
wrong cell, in 88 ms on an RTX A6000.

HOW ``b`` IS FOUND
------------------
1. **Cost table** (once, not per batch).  ``C[m, a] = 1 - cos(E[t_m], aux_a)``,
   and the auxiliary vocabulary is the same for every problem, so
   ``-<E[v], aux_a>`` is one fixed ``(V, A)`` table.  A problem's cost matrix is
   then a *gather* of ``M`` of its rows rather than a matmul of its own.  Doing
   it the other way round -- distances for the shortlisted tokens, after the
   shortlist is known -- is ``N*M = 2.1e6`` rows every batch against ``V = 1.5e5``
   rows once.  The constant 1 is dropped: it shifts every cell equally, so it
   changes no argmin, and it keeps the entries near zero where float16 is sharp.

2. **Quota prior**, closed form.  If every auxiliary were equidistant from every
   token, the factors reproducing the shares ``n_m/A`` are ``-eps*log(n_m/A)``.
   Free, and on its own it already cuts the deviation from 0.78 to 0.11.

3. **Condense**, one pass over the cost matrix.  An item only ever lands on one
   of its few best targets, so reduce the problem to each item's ``k`` cheapest
   candidates.  Selection is on cost *plus* the prior, which matters more than
   ``k`` does: an item's four nearest tokens may all be tiny ones that fill up.

4. **Sinkhorn sweeps** on the condensed problem, with the temperature annealed
   down so the soft assignment hardens into the argmin.  Each sweep touches
   ``(N, k, A)`` instead of ``(N, M, A)``.

5. **Repeat 3-4.**  Fitting on candidates chosen before any factor existed
   overfits to them.  Re-selecting under the factors just fitted and refitting
   halves the deviation, and is a better use of one more pass than doubling ``k``.

WHAT NOT TO CHANGE WITHOUT MEASURING
------------------------------------
* ``k = 4`` does not work at any sweep budget -- 22-48% of vectors end up in the
  wrong cell, and *more* sweeps make it worse, because the fit is optimising an
  argmin over a candidate set that cannot express the answer.  ``k = 8`` with
  ``rounds = 2`` is the cheapest setting that never collapses a problem.
* The bound in :data:`STEP_LIMIT`.  Without it an empty token hits the load
  floor, its log-ratio blows up, its factor jumps ten cost-spreads in one sweep,
  and the anneal freezes the damage: 48 of 16384 problems collapsed onto a
  single token before it was added.
* The finite sentinel in :func:`_scan_kernel`.  A shortlisted head is ``-inf``
  almost everywhere, so whole blocks come back all ``-inf`` and rescaling by
  ``exp(largest - peak)`` would be ``exp(-inf - -inf) = nan``.

HARDWARE
--------
Nothing to do: the three kernels are wrapped in ``triton.autotune``, so each
picks its own launch configuration the first time it sees a new problem shape
and caches it for the rest of the process.  This is not a nicety -- on an
RTX A6000 the condense kernel ranged from 3.8 ms to 141 ms across the same grid,
because the ``(M, BLOCK)`` cost tile spills out of registers past a certain
width, and the cliff sits immediately beside the optimum.  Register files and SM
counts differ between architectures, so the cliff moves.

The tuning key deliberately excludes the batch size, so the cost is a one-off
few seconds inside the first :meth:`Voronoi.assign` of the process and a small
batch pays it as cheaply as a large one.  If that latency lands somewhere
awkward, call ``assign`` once on a handful of rows at start-up; nothing else is
needed.

REQUIREMENTS
------------
torch, and optionally triton -- without it the three kernels fall back to torch,
which is correct but roughly 5x slower overall.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except ImportError:  # pragma: no cover
    HAVE_TRITON = False

__all__ = ["Voronoi", "Assignment", "quota"]

# An empty token must not move its factor by more than this many cost spreads in
# one sweep; see the module docstring.
STEP_LIMIT = 0.25
LOAD_FLOOR = 1e-2
# Out-of-reach factor for a token entitled to nothing, in cost spreads.
BLOCKED = 1e3
EMPTY = -1e30  # finite stand-in for -inf inside the streaming scan


# --------------------------------------------------------------------------- #
# packing: a candidate is a cost and a target, and both fit in one int32
# --------------------------------------------------------------------------- #

def pack(cost: Tensor, target: Tensor) -> Tensor:
    """Cost and target as one int32 that orders exactly as the cost does.

    Non-negative floats keep their bit pattern; negative ones get their magnitude
    bits flipped, which is the standard order-preserving float-to-int map.  The
    bottom seven bits carry the target (so ``M <= 128``), costing seven bits of
    mantissa -- 4e-7 against a cost spread of 0.16 -- and making every key
    distinct, so a single ``min`` reduction yields both fields and striking out
    the winner needs no separate argmin.
    """
    bits = cost.float().contiguous().view(torch.int32)
    return (torch.where(bits >= 0, bits, bits ^ 0x7FFFFFFF) & ~0x7F) | target


def unpack(key: Tensor) -> tuple[Tensor, Tensor]:
    """The inverse of :func:`pack`: ``(cost, target)``."""
    bits = (key & ~0x7F).contiguous()
    return torch.where(bits >= 0, bits, bits ^ 0x7FFFFFFF).view(torch.float32), key & 0x7F


# --------------------------------------------------------------------------- #
# kernels
# --------------------------------------------------------------------------- #

if HAVE_TRITON:

    # Launch configurations are chosen per problem shape on first use.  TILE is
    # not among them: it also sets how wide the pool the top-k runs over and how
    # many columns `tile_max` has, so it is a structural choice, not a launch one.
    _SCAN_CONFIGS = [triton.Config({"GROUP": g}, num_warps=w)
                     for g in (8, 16, 32) for w in (4, 8, 16)]
    _CONDENSE_CONFIGS = [triton.Config({"BLOCK": b}, num_warps=w)
                         for b in (16, 32, 64, 128) for w in (1, 2, 4)]

    def _fits_in_registers(configs, named_args, **meta):
        """Drop condense configurations whose cost tile cannot stay in registers.

        The kernel holds an ``(M, BLOCK)`` float32 tile, spread over ``32 *
        num_warps`` threads.  Once that exceeds ~128 registers per thread it
        spills and the kernel falls off a cliff -- on an RTX A6000 the pruned
        configurations measured 23 ms, 26 ms and 141 ms against 6 ms for the
        survivors.  This is a property of the tile, not of the GPU, so it is safe
        to apply before benchmarking, and it removes a third of the compilations
        the first call would otherwise pay for.
        """
        targets = meta.get("M", named_args.get("M"))
        keep = [c for c in configs
                if targets * c.kwargs["BLOCK"] <= 128 * 32 * c.num_warps]
        return keep or configs
    _SWEEP_CONFIGS = [triton.Config({"BLOCK": b}, num_warps=w)
                      for b in (64, 128, 256) for w in (2, 4, 8)]

    @triton.autotune(configs=_SCAN_CONFIGS, key=["n_vocab", "TILE"], warmup=10, rep=40)
    @triton.jit
    def _scan_kernel(logits, tile_max, running_max, running_sum, n_vocab, stride_n,
                     TILE: tl.constexpr, GROUP: tl.constexpr, SENTINEL: tl.constexpr):
        # int64 throughout: N * V is 2.5e9 elements and int32 pointer arithmetic
        # silently wraps past 2.1e9.
        row = tl.program_id(0).to(tl.int64)
        n_tiles = tl.cdiv(n_vocab, TILE)
        largest, total = SENTINEL, 0.0

        for start in range(0, n_vocab, TILE * GROUP):
            offs = start + tl.arange(0, TILE * GROUP)
            block = tl.load(logits + row * stride_n.to(tl.int64) + offs,
                            mask=offs < n_vocab, other=float("-inf")).to(tl.float32)
            block = tl.maximum(block, SENTINEL)
            # Online softmax: rescale the accumulator whenever the running
            # maximum moves, so one pass yields the normaliser exactly.
            peak = tl.maximum(largest, tl.max(block))
            total = total * tl.exp(largest - peak) + tl.sum(tl.exp(block - peak))
            largest = peak

            where = start // TILE + tl.arange(0, GROUP)
            tl.store(tile_max + row * n_tiles + where,
                     tl.max(tl.reshape(block, (GROUP, TILE)), axis=1), mask=where < n_tiles)

        tl.store(running_max + row, largest)
        tl.store(running_sum + row, total)

    @triton.autotune(configs=_CONDENSE_CONFIGS, key=["n_items", "M", "K"],
                     prune_configs_by={"early_config_prune": _fits_in_registers},
                     warmup=10, rep=40)
    @triton.jit
    def _condense_kernel(table, tokens, prior, out_key, n_items,
                         stride_tn, stride_pn, stride_on,
                         M: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr):
        problem = tl.program_id(0)
        item = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = item < n_items
        target = tl.arange(0, M)

        # The problem's whole cost matrix for these BLOCK items, in registers.
        # This (M, BLOCK) tile is the only place the cost matrix ever exists.
        token = tl.load(tokens + problem * stride_tn + target).to(tl.int64)
        offset = tl.load(prior + problem * stride_pn + target)
        tile = tl.load(table + token[:, None] * n_items + item[None, :],
                       mask=mask[None, :], other=float("inf")).to(tl.float32) + offset[:, None]

        bits = tile.to(tl.int32, bitcast=True)
        key = tl.where(bits >= 0, bits, bits ^ 0x7FFFFFFF) & ~0x7F | target[:, None]
        for slot in tl.static_range(K):
            best = tl.min(key, axis=0)
            key = tl.where(key == best[None, :], 0x7FFFFFFF, key)
            tl.store(out_key + problem * stride_on + slot * n_items + item, best, mask=mask)

    # `load` is accumulated into with atomic_add, and the autotuner runs the
    # kernel many times while benchmarking.  Without reset_to_zero the winning
    # config would return the sum over every trial run -- silently wrong, and
    # only on the first call for a shape.
    @triton.autotune(configs=_SWEEP_CONFIGS, key=["n_items", "K"], reset_to_zero=["load"],
                     warmup=10, rep=40)
    @triton.jit
    def _sweep_kernel(key, bias, load, n_items, temperature_ptr, stride_vn, stride_bn,
                      K: tl.constexpr, BLOCK: tl.constexpr):
        problem = tl.program_id(0)
        temperature = tl.load(temperature_ptr + problem)
        item = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = item < n_items
        slot = tl.arange(0, K)

        packed = tl.load(key + problem * stride_vn + slot[:, None] * n_items + item[None, :],
                         mask=mask[None, :], other=0x7FFFFFFF)
        target = packed & 0x7F
        carried = packed & ~0x7F
        cost = tl.where(carried >= 0, carried, carried ^ 0x7FFFFFFF).to(tl.float32, bitcast=True)
        cost += tl.load(bias + problem * stride_bn + target, mask=mask[None, :], other=0.0)

        share = -cost / temperature
        share = tl.exp(share - tl.max(share, axis=0)[None, :])
        share = share / tl.sum(share, axis=0)[None, :]
        tl.atomic_add(load + problem * stride_bn + target, share, mask=mask[None, :])


def _tiled(logits: Tensor, tile: int) -> Tensor:
    """``(N, tiles, tile)`` over the whole vocabulary, ragged tail padded out of contention.

    A vocabulary that is not a multiple of ``tile`` has no tail tile to view, and dropping
    it would lose whatever top logits sit there, so it is padded -- one copy of the logits,
    which is why the divisible case stays a view.
    """
    n_problems, n_vocab = logits.shape
    if n_vocab % tile == 0:
        return logits.view(n_problems, -1, tile)
    padded = torch.nn.functional.pad(logits, (0, tile - n_vocab % tile), value=-torch.inf)
    return padded.view(n_problems, -1, tile)


def scan_logits(logits: Tensor, tile: int = 64):
    """One streaming pass: per-tile maxima and the exact softmax normaliser.

    Both things the shortlist needs from the full vocabulary, for one read of it.
    In torch they are two passes, and the second is waste -- the running maximum
    the normaliser needs is already being computed by the first.
    """
    n_problems, n_vocab = logits.shape
    n_tiles = -(-n_vocab // tile)
    if not HAVE_TRITON or logits.device.type != "cuda":
        padded = torch.full((n_problems, n_tiles * tile), -torch.inf,
                            dtype=logits.dtype, device=logits.device)
        padded[:, :n_vocab] = logits
        return padded.view(n_problems, n_tiles, tile).amax(-1), logits.float().logsumexp(-1)

    # bfloat16 loses nothing when the logits are bfloat16: a maximum of them is
    # exactly representable, and this halves what the topk over it reads.
    tile_max = torch.empty(n_problems, n_tiles, dtype=logits.dtype, device=logits.device)
    largest = torch.empty(n_problems, dtype=torch.float32, device=logits.device)
    total = torch.empty_like(largest)
    _scan_kernel[(n_problems,)](logits, tile_max, largest, total, n_vocab, logits.stride(0),
                                TILE=tile, SENTINEL=EMPTY)
    return tile_max.masked_fill(tile_max < EMPTY / 10, -torch.inf), largest + total.log()


def condense(table: Tensor, tokens: Tensor, prior: Tensor, k: int) -> Tensor:
    """Each item's ``k`` cheapest candidates, packed, as ``(N, k, A)`` int32.

    Selection is on ``cost + prior`` and the returned costs *keep* ``prior``
    folded in -- taking it back out is four more passes -- so callers price
    against ``bias - prior``.
    """
    n_problems, n_targets = tokens.shape
    n_items = table.shape[1]
    if not HAVE_TRITON or table.device.type != "cuda":
        return _condense_torch(table, tokens, prior, k)

    tokens = tokens.to(torch.int64).contiguous()
    prior = prior.float().contiguous()
    key = torch.empty(n_problems, k, n_items, dtype=torch.int32, device=table.device)
    grid = lambda meta: (n_problems, triton.cdiv(n_items, meta["BLOCK"]))  # noqa: E731
    _condense_kernel[grid](table, tokens, prior, key, n_items,
                           tokens.stride(0), prior.stride(0), key.stride(0),
                           M=n_targets, K=k)
    return key


def _condense_torch(table: Tensor, tokens: Tensor, prior: Tensor, k: int, chunk: int = 2048):
    n_problems, n_items = tokens.shape[0], table.shape[1]
    key = torch.empty(n_problems, k, n_items, dtype=torch.int32, device=table.device)
    for start in range(0, n_problems, chunk):
        block = slice(start, min(start + chunk, n_problems))
        priced = table[tokens[block].long()].float() + prior[block][:, :, None]
        best, where = priced.topk(k, dim=1, largest=False, sorted=False)
        key[block] = pack(best, where.to(torch.int32))
    return key


def sinkhorn_load(key: Tensor, correction: Tensor, temperature: Tensor) -> Tensor:
    """Soft load per token: ``sum_a softmax_j(-(C + b)/T)`` scattered onto ``(N, M)``.

    ``temperature`` is ``(N, 1)``: each problem anneals in the units of its own costs.
    """
    n_problems, k, n_items = key.shape
    if not HAVE_TRITON or key.device.type != "cuda":
        value, index = unpack(key)
        flat = index.reshape(n_problems, -1).long()
        cost = value + correction.gather(1, flat).reshape(value.shape)
        weight = torch.softmax(-cost / temperature[:, :, None], dim=1)
        return torch.zeros_like(correction).scatter_add_(1, flat, weight.reshape(flat.shape))

    load = torch.zeros_like(correction)
    grid = lambda meta: (n_problems, triton.cdiv(n_items, meta["BLOCK"]))  # noqa: E731
    _sweep_kernel[grid](key, correction, load, n_items, temperature.contiguous(),
                        key.stride(0), correction.stride(0), K=k)
    return load


# --------------------------------------------------------------------------- #
# the pipeline
# --------------------------------------------------------------------------- #

def quota(weights: Tensor, total: int) -> Tensor:
    """Largest-remainder apportionment: integer counts summing exactly to ``total``.

    ``weights`` must sum to one along the last axis; the caller renormalises.
    """
    exact = weights * total
    counts = exact.floor().to(torch.int64)
    remaining = total - counts.sum(dim=-1, keepdim=True)
    rank = (exact - counts).argsort(dim=-1, descending=True).argsort(dim=-1)
    return counts + (rank < remaining).to(torch.int64)


@dataclass
class Assignment:
    """What :meth:`Voronoi.assign` returns."""

    tokens: Tensor  # (N, M) int64: the candidate token ids, most likely first-ish
    counts: Tensor  # (N, M) int64: how many auxiliaries each candidate asked for
    sigma: Tensor  # (N, A) int64: index into `tokens`, so auxiliary a -> tokens[sigma[a]]
    bias: Tensor  # (N, M) float32: the fitted factors

    @property
    def token_of(self) -> Tensor:
        """``(N, A)`` actual token id per auxiliary vector."""
        return self.tokens.gather(1, self.sigma)

    def load(self) -> Tensor:
        """``(N, M)`` how many auxiliaries each candidate actually received."""
        return torch.zeros_like(self.counts).scatter_add_(
            1, self.sigma, torch.ones_like(self.sigma))

    def deviation(self) -> Tensor:
        """``(N,)`` share of auxiliary vectors in the wrong cell (total variation)."""
        return 0.5 * (self.load() - self.counts).abs().sum(-1) / self.sigma.shape[1]


class Voronoi:
    """Holds the vocabulary-wide cost table; call it once per batch of logits.

    >>> engine = Voronoi(input_embeddings, auxiliary_vocabulary)   # doctest: +SKIP
    >>> result = engine.assign(dense_logits)                       # doctest: +SKIP
    >>> result.token_of.shape                                      # doctest: +SKIP
    torch.Size([16384, 1024])

    The table is ``V x A`` in float16 (311 MB at Qwen scale) and does not depend
    on the logits, so building it is a one-off ~6 ms and every batch reuses it.
    """

    def __init__(self, embeddings: Tensor, auxiliary: Tensor, *,
                 normalize: bool = True, dtype: torch.dtype = torch.float16,
                 chunk: int = 16384) -> None:
        """``embeddings`` is ``(V, D)``, ``auxiliary`` is ``(A, D)``.

        ``normalize`` puts the token embeddings on the sphere the auxiliary
        vectors live on, which is almost certainly what you want: raw Euclidean
        distance compares angles *and* lengths, and with embedding norms spanning
        0.08 to 1.69 the length term wins -- the shortest embedding becomes the
        nearest neighbour of 87% of all auxiliary vectors and the assignment
        collapses onto a handful of tokens.

        float16 rather than bfloat16 at the same two bytes: the entries are
        cosine similarities bounded by ~0.2, so bfloat16's exponent range is no
        use here while its three missing mantissa bits cost an order of magnitude
        of accuracy.  The matmul runs in the table's own dtype -- float32 takes
        4.3x as long and lands on the same table, because the storage is what
        limits it.
        """
        right = auxiliary.float().T.to(dtype).contiguous()
        self.table = torch.empty(embeddings.shape[0], right.shape[1],
                                 dtype=dtype, device=right.device)
        # Chunked so the float32 normalisation never needs a whole-vocabulary
        # temporary: at Qwen scale that would be 1.2 GB of transient for a table
        # of 311 MB.
        for start in range(0, self.table.shape[0], chunk):
            block = slice(start, start + chunk)
            rows = embeddings[block].float()
            if normalize:
                rows = torch.nn.functional.normalize(rows, dim=-1)
            self.table[block] = -(rows.to(dtype) @ right)
        self.n_items = self.table.shape[1]

    @classmethod
    def from_table(cls, table: Tensor) -> "Voronoi":
        """An engine over a cost table built elsewhere: a contiguous ``(V, A)`` whose row
        ``v`` holds the cost of handing each auxiliary to token ``v``."""
        engine = cls.__new__(cls)
        engine.table = table
        engine.n_items = table.shape[1]
        return engine

    # -- stages, exposed so they can be timed or swapped individually -------- #

    def shortlist(self, logits: Tensor, n_targets: int = 128, tile: int = 64):
        """Candidate tokens and their quotas, from the dense logits alone.

        Exact, not approximate: each of the ``n_targets`` largest logits sits in
        some tile whose maximum is at least as large, and there are only
        ``n_targets`` such logits, so at most ``n_targets`` tiles can contain one.
        Taking the top tiles and then the top logits within them cannot miss any.
        ``torch.topk`` over the whole vocabulary agrees exactly, at a sixth of
        the speed.
        """
        n_problems, n_vocab = logits.shape
        tile_max, normaliser = scan_logits(logits, tile)
        # A vocabulary holding fewer tiles than there are targets to fill has nothing to
        # rank: every tile is a candidate.
        candidate = tile_max.topk(min(n_targets, tile_max.shape[1]), dim=-1).indices

        tiles = _tiled(logits, tile)
        pool = tiles.gather(1, candidate[:, :, None].expand(-1, -1, tile)).reshape(n_problems, -1)
        value, position = pool.topk(n_targets, dim=-1)
        tokens = candidate.gather(1, position // tile) * tile + position % tile

        # Renormalise: on a real head this is a no-op, but on a flat distribution
        # the top n_targets can hold a couple of percent of the mass, and
        # largest-remainder only sums to A when handed something summing to one.
        probability = (value.float() - normaliser[:, None]).exp()
        return tokens, quota(probability / probability.sum(-1, keepdim=True), self.n_items)

    def spread(self, tokens: Tensor, sample: int = 64, chunk: int = 4096) -> Tensor:
        """``(N, 1)`` gap between an item's best and worst target: the unit ``b`` lives in.

        Measured per problem, on the same slice of items for all of them: a problem solved
        on its own has to come out where it came out beside its neighbours, which a scale
        read off a sample of the batch would break.  Reduced in the table's own dtype --
        the gather is ``(chunk, M, sample)`` and a scale estimate has no use for the
        mantissa bits that widening it to float32 would buy.
        """
        columns = self.table[:, :sample].contiguous()
        units = []
        for start in range(0, tokens.shape[0], chunk):
            head = columns[tokens[start : start + chunk].long()]
            units.append((head.amax(1) - head.amin(1)).float().mean(-1))
        return torch.cat(units)[:, None]

    def prior(self, counts: Tensor, unit: Tensor, weight: float = 0.1) -> Tensor:
        """The factor a token deserves before any geometry is looked at."""
        share = (counts.float() / self.n_items).clamp_min(1e-9)
        return torch.where(counts > 0, -weight * unit * share.log(),
                           (BLOCKED * unit).expand_as(share))

    def fit(self, key: Tensor, counts: Tensor, offset: Tensor, unit: Tensor,
            iterations: int, epsilon: float, relax: float = 1.9,
            endpoint: float = 0.0087, limit: float = STEP_LIMIT) -> Tensor:
        """Anneal the Sinkhorn sweeps to fit the factors on the condensed problem.

        ``relax`` over-relaxes: convergence is linear and the iterates approach
        from one side, so taking 1.9x the correction asked for buys the same
        deviation in half the iterations.  ``endpoint`` fixes where the anneal
        stops whatever the budget, so ``iterations`` alone controls accuracy.
        """
        anneal = (endpoint / epsilon) ** (1.0 / max(iterations, 1))
        temperature, bound = epsilon * unit, limit * unit
        share = counts.float().clamp_min(1e-9).log()
        # `key` already carries `offset`, so the loop tracks only the correction.
        correction = torch.zeros_like(offset)

        for _ in range(iterations):
            load = sinkhorn_load(key, correction, temperature)
            step = (temperature * (load.clamp_min(LOAD_FLOOR).log() - share)).clamp(-bound, bound)
            correction = correction + relax * step
            # A token with no quota keeps the out-of-reach factor the prior gave it.
            correction = torch.where(counts > 0, correction, torch.zeros_like(correction))
            temperature *= anneal
        return offset + correction

    def argmin(self, tokens: Tensor, bias: Tensor, chunk: int = 2048) -> Tensor:
        """``sigma(a) = argmin_m (C[m, a] + b_m)`` over all ``M`` targets."""
        out = torch.empty(tokens.shape[0], self.n_items, dtype=torch.int64, device=self.table.device)
        for start in range(0, tokens.shape[0], chunk):
            block = slice(start, min(start + chunk, tokens.shape[0]))
            out[block] = _fused_argmin(self.table, tokens[block].long(), bias[block])
        return out

    # -- the whole thing ---------------------------------------------------- #

    def assign(self, logits: Tensor, *, n_targets: int = 128, k: int = 8, rounds: int = 2,
               iterations: int = 12, weight: float = 0.1, epsilon: float = 0.15,
               refocus: float = 0.35, **kwargs) -> Assignment:
        """Dense ``(N, V)`` logits to an assignment.

        The defaults -- ``k=8, rounds=2, iterations=12`` -- are the cheapest
        setting that never collapses a problem; see the module docstring before
        lowering any of them.  Raising ``iterations`` to 24 or 48 buys a little
        more accuracy at proportionally more time.
        """
        tokens, counts = self.shortlist(logits, n_targets)
        unit = self.spread(tokens)
        bias = self.prior(counts, unit, weight)

        for index in range(rounds):
            offset = bias
            key = condense(self.table, tokens, offset, k)
            bias = self.fit(key, counts, offset, unit, iterations,
                            epsilon if index == 0 else epsilon * refocus, **kwargs)

        return Assignment(tokens, counts, self.argmin(tokens, bias), bias)

    def certify(self, result: Assignment) -> float:
        """Fraction of items where ``sigma`` really is the argmin over all ``M`` targets.

        The whole method rests on the answer being a nearest-neighbour lookup, so
        this is 1.0 by construction -- it is here to keep it that way if anyone
        changes :meth:`assign`.
        """
        return (result.sigma == self.argmin(result.tokens, result.bias)).float().mean().item()


def _argmin_impl(table: Tensor, tokens: Tensor, bias: Tensor) -> Tensor:
    return (table[tokens].float() + bias[:, :, None]).argmin(1)


# Uncompiled this materialises the chunk's cost matrix in float32 first, which is
# eight times the traffic of the reduction itself.
_fused_argmin = torch.compile(_argmin_impl, dynamic=False)


# --------------------------------------------------------------------------- #

def _demo() -> None:
    """Self-test on synthetic data of the shape this was written for."""
    import time

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    n, vocab, dim, targets, items = 4096, 151936, 1024, 128, 1024
    print(f"triton: {HAVE_TRITON}   device: {device}")

    embeddings = torch.randn(vocab, dim, device=device, dtype=torch.bfloat16)
    auxiliary = torch.nn.functional.normalize(torch.randn(items, dim, device=device), dim=-1)
    # A plausible head: sparse support, peaked, everything else -inf.
    logits = torch.full((n, vocab), -torch.inf, device=device, dtype=torch.bfloat16)
    picked = torch.randint(0, vocab, (n, targets), device=device)
    logits.scatter_(1, picked, (torch.rand(n, targets, device=device) * 12).bfloat16())

    start = time.perf_counter()
    engine = Voronoi(embeddings, auxiliary)
    if device.type == "cuda":
        torch.cuda.synchronize()
    print(f"table {tuple(engine.table.shape)} {engine.table.dtype} "
          f"({engine.table.numel() * 2 / 1e9:.2f} GB) in {(time.perf_counter() - start) * 1e3:.1f} ms")

    result = engine.assign(logits)
    for _ in range(2):
        result = engine.assign(logits)
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    result = engine.assign(logits)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = (time.perf_counter() - start) * 1e3

    deviation = result.deviation()
    assert result.sigma.shape == (n, items)
    assert bool((result.counts.sum(-1) == items).all()), "quotas must sum to A"
    assert engine.certify(result) == 1.0, "not an argmin"
    print(f"assign {n} problems in {elapsed:.1f} ms")
    print(f"  deviation: mean {deviation.mean():.4f}  worst {deviation.max():.4f}")
    print(f"  every auxiliary placed: {result.token_of.shape}, argmin certified")
    print(f"  kernels autotuned on first use; steady state above")


if __name__ == "__main__":
    _demo()
