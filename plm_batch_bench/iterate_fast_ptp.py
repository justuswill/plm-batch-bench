"""The stages of ``iterate_assignment_ptp.Voronoi`` that are left once the anneal is fused.

``iterate_fused_ptp.FusedVoronoi`` collapsed ``fit`` from ~312 launches to 2 and left the rest of
``assign`` alone: 64 kernels and ~250 us per call, of which ``shortlist`` is ~110 and
``spread``/``prior`` ~30.  Almost all of that is launch cost -- a graph node is ~1.1 us whatever it
moves -- so this subclass fuses the small stages, keeping every arithmetic step element for element
identical to the reference so the assignment cannot move.

What is fused, and why each one is bit-exact:

``shortlist`` / ``_tiled``
    The reference pads the logits because ``50257 % 64 = 17``, which copies the whole ``(N, V)``
    tensor every call purely to get a tile view.  But vLLM's lm_head is padded to
    ``50304 = 64 x 786`` and ``LogitsProcessor._get_logits`` returns a *view* of the first 50257
    columns, so the tile-aligned buffer already exists one stride away.  Writing ``-inf`` into the
    47 padding columns -- 10 KB, one node -- makes the view of that buffer the tensor ``_tiled``
    builds, element for element, and the copy disappears.  Guarded by the stride test in
    :func:`_padded_tiles`: an fp32 or otherwise unpadded logits tensor falls back to ``_tiled``.

``spread``
    ``(head.amax(1) - head.amin(1))`` is a gather plus two reductions plus a subtraction over a
    ``(N, M, 64)`` float16 tile.  Maximum and minimum are exact selections, so their value does not
    depend on the reduction order, and the subtraction is kept in float16.  The ``.float().mean(-1)``
    that follows stays in torch: a mean is a sum, and its order is torch's to choose.

``prior``
    Nine elementwise kernels over ``(N, M)`` in one, with the reference's own association
    (``(-weight * unit) * log(share)``) spelled out.

``quota``
    Largest-remainder apportionment without the two argsorts.  ``rank`` is reproduced by counting,
    for each cell, the remainders strictly above it plus the equal ones at a lower index.  That
    tie order is **CUDA's**: ``torch.argsort(descending=True)`` ranks ties by ascending index on the
    GPU and by descending index on the CPU, which is measured against ``quota`` itself rather than
    assumed (``scratchpad/e3/tieorder.py``).  It is load-bearing: the remainders tie in every real
    row and a tie group straddles the cutoff in ~10% of them.
"""

from __future__ import annotations

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl
    # `tl.exp` is the fast approximation: measured up to 62 ulp from torch's `exp` on this card
    # (`scratchpad/e3/expvariants.py`), which is enough to move a quota and therefore a token.
    # `libdevice.exp` is bit-identical to torch's over every range this engine sees. `tl.log`
    # needs no such care -- it already agrees exactly, which is why D1's fused anneal was safe.
    from triton.language.extra import libdevice

    HAVE_TRITON = True
except ImportError:  # pragma: no cover
    HAVE_TRITON = False


from . import iterate_fused_ptp as _fused
_engine = _fused._engine
FusedVoronoi, BLOCKED, EMPTY = _fused.FusedVoronoi, _engine.BLOCKED, _engine.EMPTY

__all__ = ["FastVoronoi"]

_TRITON_DTYPE = {torch.float16: "float16", torch.bfloat16: "bfloat16", torch.float32: "float32"}
if HAVE_TRITON:
    _TRITON_DTYPE = {key: getattr(tl, name) for key, name in _TRITON_DTYPE.items()}


def _padded_tiles(logits: Tensor, tile: int) -> Tensor | None:
    """``(N, tiles, tile)`` over the tile-aligned buffer ``logits`` is a view of, or ``None``.

    The lm_head GEMM writes ``(rows, pad_vocab_size(V))`` and vLLM hands back the first ``V``
    columns of it, so the row stride is already a multiple of ``tile`` and the columns past ``V``
    exist.  They hold exact zeros (vLLM zero-fills the padded lm_head rows), which would let a
    padding column win a top-k, so they are overwritten with ``-inf`` -- the same value ``_tiled``
    pads with.
    """
    n_problems, n_vocab = logits.shape
    stride = logits.stride(0)
    if logits.stride(1) != 1 or stride % tile or not 0 < stride - n_vocab < tile:
        return None
    end = logits.storage_offset() + (n_problems - 1) * stride + stride
    if logits.untyped_storage().size() < end * logits.element_size():
        return None
    full = logits.as_strided((n_problems, stride), (stride, 1), logits.storage_offset())
    full[:, n_vocab:].fill_(-torch.inf)
    return full.view(n_problems, stride // tile, tile)


if HAVE_TRITON:

    @triton.jit
    def _spread_kernel(columns_ptr, tokens_ptr, out_ptr, stride_tokens,
                       M: tl.constexpr, S: tl.constexpr, NARROW: tl.constexpr):
        problem = tl.program_id(0)
        target, sample = tl.arange(0, M), tl.arange(0, S)
        token = tl.load(tokens_ptr + problem * stride_tokens + target).to(tl.int64)
        tile = tl.load(columns_ptr + token[:, None] * S + sample[None, :])
        # torch computes a half-precision binary op in float and rounds once at the end
        # (`at::opmath_type<Half> == float`); the same two roundings are spelled out here.
        gap = tl.max(tile, axis=0).to(tl.float32) - tl.min(tile, axis=0).to(tl.float32)
        tl.store(out_ptr + problem * S + sample, gap.to(NARROW).to(tl.float32))

    @triton.jit
    def _prior_kernel(counts_ptr, unit_ptr, out_ptr, stride_m, n_items,
                      neg_weight, blocked, share_floor, M: tl.constexpr):
        problem = tl.program_id(0)
        target = tl.arange(0, M)
        counts = tl.load(counts_ptr + problem * stride_m + target)
        unit = tl.load(unit_ptr + problem)
        share = tl.maximum(counts.to(tl.float32) / n_items, share_floor)
        value = tl.where(counts > 0, (neg_weight * unit) * tl.log(share), blocked * unit)
        tl.store(out_ptr + problem * stride_m + target, value)

    @triton.jit
    def _read_off_kernel(value_ptr, position_ptr, candidate_ptr, normaliser_ptr,
                         probability_ptr, token_ptr, stride_m, stride_candidate,
                         TILE: tl.constexpr, M: tl.constexpr):
        """The shortlist's two outputs: which token each slot is, and its unnormalised probability.

        The token arithmetic is exact integer work that the reference spends five elementwise
        kernels on (`candidate.gather(1, position // tile) * tile + position % tile`); it shares a
        grid with the probability, so it costs nothing to do here.
        """
        problem = tl.program_id(0)
        target = tl.arange(0, M)
        base = problem * stride_m + target
        position = tl.load(position_ptr + base)
        candidate = tl.load(candidate_ptr + problem * stride_candidate + position // TILE)
        tl.store(token_ptr + base, candidate * TILE + position % TILE)
        value = tl.load(value_ptr + base).to(tl.float32)
        tl.store(probability_ptr + base, libdevice.exp(value - tl.load(normaliser_ptr + problem)))

    @triton.jit
    def _quota_kernel(weight_ptr, mass_ptr, out_ptr, stride_m, total,
                      M: tl.constexpr, TIE_ASCENDING: tl.constexpr):
        """``quota`` with the two argsorts replaced by a rank count; see the module docstring."""
        problem = tl.program_id(0)
        target = tl.arange(0, M)
        base = problem * stride_m + target
        exact = (tl.load(weight_ptr + base) / tl.load(mass_ptr + problem)) * total
        counts = tl.floor(exact)
        remaining = total - tl.sum(counts.to(tl.int32))
        rest = exact - counts
        # On CUDA, `argsort(descending=True).argsort()` ranks equal remainders by ASCENDING index.
        # The CPU ranks them the other way round -- measured both ways against `quota` itself
        # (`scratchpad/e3/tieorder.py`), and a tie group straddles the cutoff in ~10% of real rows,
        # so this comparison is load-bearing and is device-specific.
        above = tl.sum((rest[None, :] > rest[:, None]).to(tl.int32), axis=1)
        if TIE_ASCENDING:
            order = target[None, :] < target[:, None]
        else:
            order = target[None, :] > target[:, None]
        tied = (rest[None, :] == rest[:, None]) & order
        rank = above + tl.sum(tied.to(tl.int32), axis=1)
        tl.store(out_ptr + base, counts.to(tl.int64) + (rank < remaining).to(tl.int64))

    @triton.jit
    def _scan_split_kernel(logits, tile_max, part_max, part_sum, n_vocab, stride_n,
                           n_tiles, splits, chunk,
                           TILE: tl.constexpr, GROUP: tl.constexpr, SENTINEL: tl.constexpr):
        """``_scan_kernel`` over a slice of the vocabulary; the partials are combined separately."""
        row = tl.program_id(0).to(tl.int64)
        part = tl.program_id(1)
        largest, total = SENTINEL, 0.0

        for step in range(0, chunk, TILE * GROUP):
            start = part * chunk + step
            # A block wholly past the vocabulary would be all-sentinel, and `exp(block - peak)`
            # would then be `exp(0) = 1` per lane rather than zero: the reference never meets one
            # because its loop stops at `n_vocab`, so neither may this one.
            if start < n_vocab:
                offs = start + tl.arange(0, TILE * GROUP)
                block = tl.load(logits + row * stride_n.to(tl.int64) + offs,
                                mask=offs < n_vocab, other=float("-inf")).to(tl.float32)
                block = tl.maximum(block, SENTINEL)
                peak = tl.maximum(largest, tl.max(block))
                total = total * tl.exp(largest - peak) + tl.sum(tl.exp(block - peak))
                largest = peak

                where = start // TILE + tl.arange(0, GROUP)
                tl.store(tile_max + row * n_tiles + where,
                         tl.max(tl.reshape(block, (GROUP, TILE)), axis=1), mask=where < n_tiles)

        tl.store(part_max + row * splits + part, largest)
        tl.store(part_sum + row * splits + part, total)

    @triton.jit
    def _scan_combine_kernel(part_max, part_sum, running_max, running_sum,
                             SPLITS: tl.constexpr, SENTINEL: tl.constexpr):
        row = tl.program_id(0)
        largest, total = SENTINEL, 0.0
        for part in range(SPLITS):
            chunk_max = tl.load(part_max + row * SPLITS + part)
            chunk_sum = tl.load(part_sum + row * SPLITS + part)
            peak = tl.maximum(largest, chunk_max)
            total = total * tl.exp(largest - peak) + chunk_sum * tl.exp(chunk_max - peak)
            largest = peak
        tl.store(running_max + row, largest)
        tl.store(running_sum + row, total)


class FastVoronoi(FusedVoronoi):
    """``FusedVoronoi`` with the stages around the anneal fused as well."""

    pad_tiles: bool = True
    fuse_spread: bool = True
    fuse_prior: bool = True
    fuse_probability: bool = True
    fuse_quota: bool = True
    quota_tie_ascending: bool = True  # CUDA's order; the CPU's is the opposite (see E3.md)
    split_scan: bool = False  # changes the normaliser's low bits; see E3.md before enabling
    scan_splits: int = 16
    scan_group: int = 8
    scan_warps: int = 8

    def _usable(self) -> bool:
        return HAVE_TRITON and self.table.device.type == "cuda"

    # -- stages -------------------------------------------------------------- #

    def scan(self, logits: Tensor, tile: int, splits: int | None = None) -> tuple[Tensor, Tensor]:
        splits = splits or (self.scan_splits if self.split_scan else 1)
        if splits <= 1 or not self._usable():
            return _engine.scan_logits(logits, tile)
        n_problems, n_vocab = logits.shape
        n_tiles = -(-n_vocab // tile)
        chunk = -(-n_tiles // (splits * self.scan_group)) * self.scan_group * tile
        tile_max = torch.empty(n_problems, n_tiles, dtype=logits.dtype, device=logits.device)
        parts = torch.empty(2, n_problems, splits, dtype=torch.float32, device=logits.device)
        largest = torch.empty(n_problems, dtype=torch.float32, device=logits.device)
        total = torch.empty_like(largest)
        _scan_split_kernel[(n_problems, splits)](
            logits, tile_max, parts[0], parts[1], n_vocab, logits.stride(0), n_tiles, splits, chunk,
            TILE=tile, GROUP=self.scan_group, SENTINEL=EMPTY, num_warps=self.scan_warps)
        _scan_combine_kernel[(n_problems,)](parts[0], parts[1], largest, total,
                                            SPLITS=splits, SENTINEL=EMPTY)
        return tile_max.masked_fill(tile_max < EMPTY / 10, -torch.inf), largest + total.log()

    def topk(self, x: Tensor, k: int) -> tuple[Tensor, Tensor]:
        return x.topk(k, dim=-1)

    def shortlist(self, logits: Tensor, n_targets: int = 128, tile: int = 64):
        n_problems = logits.shape[0]
        tile_max, normaliser = self.scan(logits, tile)
        candidate = self.topk(tile_max, min(n_targets, tile_max.shape[1]))[1]

        tiles = _padded_tiles(logits, tile) if self.pad_tiles else None
        if tiles is None:
            tiles = _engine._tiled(logits, tile)
        pool = tiles.gather(1, candidate[:, :, None].expand(-1, -1, tile)).reshape(n_problems, -1)
        value, position = self.topk(pool, n_targets)
        tokens, probability = self._read_off(value, position, candidate, normaliser, tile)
        return tokens, self._quota(probability)

    def _read_off(self, value: Tensor, position: Tensor, candidate: Tensor,
                  normaliser: Tensor, tile: int) -> tuple[Tensor, Tensor]:
        """The shortlisted token ids and ``exp(value - normaliser)``, in one kernel rather than eight.

        Switchable separately from the quota fusion because it is the only place this engine relies
        on ``tl.exp`` agreeing with torch's ``exp`` in the last bit. D1's evidence covers ``tl.log``
        (its fused anneal replaced a torch ``.log()``) but not ``tl.exp``, which its own reference
        already computed in Triton.
        """
        if not (self.fuse_probability and self._usable() and _is_power_of_two(value.shape[1])):
            tokens = candidate.gather(1, position // tile) * tile + position % tile
            return tokens, (value.float() - normaliser[:, None]).exp()
        n_problems, n_targets = value.shape
        probability = torch.empty(n_problems, n_targets, dtype=torch.float32, device=value.device)
        tokens = torch.empty(n_problems, n_targets, dtype=candidate.dtype, device=value.device)
        _read_off_kernel[(n_problems,)](value.contiguous(), position.contiguous(), candidate.contiguous(),
                                        normaliser.contiguous(), probability, tokens, n_targets,
                                        candidate.shape[1], TILE=tile, M=n_targets)
        return tokens, probability

    def _quota(self, probability: Tensor) -> Tensor:
        if not (self.fuse_quota and self._usable() and _is_power_of_two(probability.shape[1])):
            return _engine.quota(probability / probability.sum(-1, keepdim=True), self.n_items)
        n_problems, n_targets = probability.shape
        counts = torch.empty(n_problems, n_targets, dtype=torch.int64, device=probability.device)
        _quota_kernel[(n_problems,)](probability, probability.sum(-1), counts, n_targets,
                                     self.n_items, M=n_targets,
                                     TIE_ASCENDING=self.quota_tie_ascending, num_warps=8)
        return counts

    def spread(self, tokens: Tensor, sample: int = 64, chunk: int = 4096) -> Tensor:
        if not (self.fuse_spread and self._usable() and self.table.dtype in _TRITON_DTYPE
                and _is_power_of_two(tokens.shape[1]) and _is_power_of_two(sample)):
            return super().spread(tokens, sample, chunk)
        columns = getattr(self, "_columns", None)
        if columns is None or columns.shape[1] != sample:
            self._columns = columns = self.table[:, :sample].contiguous()
        n_problems, n_targets = tokens.shape
        gaps = torch.empty(n_problems, sample, dtype=torch.float32, device=columns.device)
        _spread_kernel[(n_problems,)](columns, tokens.contiguous(), gaps, n_targets,
                                      M=n_targets, S=sample, NARROW=_TRITON_DTYPE[columns.dtype])
        return gaps.mean(-1)[:, None]

    def prior(self, counts: Tensor, unit: Tensor, weight: float = 0.1) -> Tensor:
        if not (self.fuse_prior and self._usable() and _is_power_of_two(counts.shape[1])):
            return super().prior(counts, unit, weight)
        n_problems, n_targets = counts.shape
        out = torch.empty(n_problems, n_targets, dtype=torch.float32, device=counts.device)
        _prior_kernel[(n_problems,)](counts.contiguous(), unit.contiguous().view(-1), out,
                                     n_targets, self.n_items, -weight, BLOCKED, 1e-9, M=n_targets)
        return out


def _is_power_of_two(size: int) -> bool:
    return size > 0 and not size & (size - 1)
