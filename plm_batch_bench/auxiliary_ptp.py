"""PTP auxiliary schemes, ported for the HuggingFace model.

Standalone by design: copied into the exported checkpoint directory for
``trust_remote_code``, so nothing here may import Megatron.

Parameter and buffer names deliberately match the Megatron classes in
``megatron/core/models/ptp/auxiliary_schemes.py``, so the exported tensors load straight in
under their original names.

Scope: the logit-Voronoi scheme is complete for the ``reject``, ``approx``, ``approx-triton``
and ``iterate`` backends. ``iterate`` partitions by pricing a per-position assignment and has
to refit it to answer; that engine is ``iterate_assignment_ptp.py``, a verbatim copy of
``megatron/core/models/ptp/iterate_assignment.py`` (torch plus optional Triton, no Megatron
imports). Still deferred: ``ScalarCdfAuxiliary.decode`` (needs ``invert_cdf``) and the
``proportional`` backend (an auction). The autoregressive path reaches none of it.
"""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys
from abc import abstractmethod

import torch
from torch import Tensor, nn


def _voronoi_engine_class():
    """``iterate_assignment_ptp.Voronoi``, imported only when a checkpoint asks for it.

    Lazy on purpose: this module is copied into every export for ``trust_remote_code``, and
    a checkpoint on any other backend must keep loading without the engine file beside it.
    """
    try:
        # Spelled through importlib, not `from .iterate_assignment_ptp import ...`: transformers'
        # remote-code scanner regexes for relative imports and then requires the file to be in its
        # module cache, but its copy pass does not follow this one, so a fresh export fails to load
        # with FileNotFoundError. Keeping it out of the regex leaves the fallbacks below to find it.
        if __package__:
            return importlib.import_module(".iterate_assignment_ptp", __package__).Voronoi
        raise ImportError("not loaded as a package")
    except ImportError:  # loaded as flat modules, e.g. from an exported checkpoint directory
        try:
            from iterate_assignment_ptp import Voronoi
        except ImportError:  # loaded by file path (vllm_ptp._shared), so the sibling is too
            path = pathlib.Path(__file__).with_name("iterate_assignment_ptp.py")
            if not path.exists():
                raise ImportError(
                    f"the iterate backend needs {path.name} beside {pathlib.Path(__file__).name}; "
                    "re-export the checkpoint with convert_ptp_to_hf.py to copy it in"
                ) from None
            spec = importlib.util.spec_from_file_location("iterate_assignment_ptp", path)
            module = importlib.util.module_from_spec(spec)
            # Registered before it runs: `Assignment` is a dataclass, and @dataclass looks its
            # own module up in sys.modules while the class body is being processed.
            sys.modules["iterate_assignment_ptp"] = module
            spec.loader.exec_module(module)
            Voronoi = module.Voronoi
    if os.environ.get("PTP_ITERATE_FAST") == "1":
        return _sibling_engine_class("iterate_fast_ptp", "FastVoronoi", Voronoi)
    if os.environ.get("PTP_ITERATE_FUSED") == "1":
        return _sibling_engine_class("iterate_fused_ptp", "FusedVoronoi", Voronoi)
    return Voronoi


def _sibling_engine_class(module_name: str, class_name: str, fallback):
    """A faster engine that ships beside ``iterate_assignment_ptp.py``, or the shipped one.

    ``iterate_fused_ptp.FusedVoronoi`` puts the whole anneal in one launch;
    ``iterate_fast_ptp.FastVoronoi`` subclasses it and fuses the stages around the anneal too.
    Both are opt-in and default off, and an export that does not carry the file keeps working on
    the shipped ``Voronoi`` rather than failing.
    """
    path = pathlib.Path(__file__).with_name(f"{module_name}.py")
    if not path.exists():
        return fallback
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return getattr(module, class_name)


# approx and approx-triton share one decode path, reject is a full-vocab argmax, and iterate
# refits its priced assignment. proportional partitions by an auction and is not ported.
SUPPORTED_DECODE_BACKENDS = ("reject", "approx", "approx-triton", "iterate")
# The assignment engine packs a candidate index into seven bits (iterate_assignment_ptp.pack).
MAX_ITERATE_TOP_M = 128


class PTPAuxiliaryScheme(nn.Module):
    kind: str
    # Whether the verify rows decode by gathering rows of ``score_table``, which the compiled
    # epilogues trace; any other scheme's tokens are decoded with ``decode_unmasked`` ahead of them.
    decodes_by_score_table: bool = False

    @property
    @abstractmethod
    def masked_value(self) -> int | None:
        """Auxiliary value meaning "no auxiliary describes this position", if the scheme has one."""

    @property
    @abstractmethod
    def placeholder_token_id(self) -> int:
        """Lowest token id that marks an auxiliary slot in the input grid."""

    @abstractmethod
    def encode(self, values: Tensor) -> Tensor:
        """Token ids that carry these auxiliary values in the input grid."""

    @abstractmethod
    def sample_prior(self, shape: tuple[int, ...], *, device: torch.device | str = "cpu", generator: torch.Generator | None = None) -> Tensor:
        """Draw auxiliary values from the scheme's prior, with no target to condition on."""

    @abstractmethod
    def embed(self, input_ids: Tensor, values: Tensor | None, aux_mask: Tensor) -> Tensor:
        """Embedding vectors that replace the token embedding at auxiliary positions."""

    def decode(self, logits: Tensor, hidden_states: Tensor, output_weight: Tensor, values: Tensor) -> Tensor:
        raise NotImplementedError(self._decode_todo())

    @abstractmethod
    def _decode_todo(self) -> str:
        """Where to find the Megatron implementation this scheme's decode must reproduce."""


class LogitVoronoiAuxiliary(PTPAuxiliaryScheme):
    kind = "logit_voronoi"

    def __init__(
        self,
        auxiliary_vocab_size: int,
        hidden_size: int,
        text_vocab_size: int,
        *,
        seed: int = 17,
        top_m: int = 128,
        geometric_top_m: int = 0,
        geometry: str = "additive",
        beta: float = 1.0,
        backend: str = "reject",
        iterate_shortlist: int = 8,
        iterate_rounds: int = 2,
        iterate_sweeps: int = 12,
        position_chunk_size: int = 512,
        mask_every_position: bool = False,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.mask_every_position = bool(mask_every_position)
        self.auxiliary_vocab_size = int(auxiliary_vocab_size)
        self.hidden_size = int(hidden_size)
        self.text_vocab_size = int(text_vocab_size)
        self.seed = int(seed)
        self.top_m = int(top_m)
        self.geometric_top_m = int(geometric_top_m)
        self.geometry = str(geometry)
        self.beta = float(beta)
        self.backend = str(backend)
        # The fit's knobs are part of the cell partition: a draw made under one setting only
        # decodes back under the same one (auxiliary_schemes.py's iterate_* defaults).
        self.iterate_shortlist = int(iterate_shortlist)
        self.iterate_rounds = int(iterate_rounds)
        self.iterate_sweeps = int(iterate_sweeps)
        self.position_chunk_size = int(position_chunk_size)
        if self.backend == "iterate":
            if self.top_m > MAX_ITERATE_TOP_M or self.top_m & (self.top_m - 1):
                raise ValueError(f"iterate needs top_m a power of two <= {MAX_ITERATE_TOP_M}, got {self.top_m}")
            if self.iterate_shortlist & (self.iterate_shortlist - 1):
                raise ValueError(f"iterate needs a power-of-two shortlist, got {self.iterate_shortlist}")
        self._engine = None
        # Persistent although fully determined by the seed: a checkpoint must keep the
        # auxiliaries it trained with even if the generator, device or dtype that produced
        # them changes (auxiliary_schemes.py:397).
        self.register_buffer(
            "auxiliary_vocabulary", torch.zeros(self.auxiliary_vocab_size, self.hidden_size, dtype=dtype), persistent=True
        )
        self.mask_auxiliary = nn.Parameter(torch.zeros(self.hidden_size, dtype=dtype))
        self._cached_key = None
        self._scores = None
        self._mask_scores = None

    @property
    def decodes_by_score_table(self) -> bool:
        return self.backend != "iterate"

    @property
    def masked_value(self) -> int:
        return self.auxiliary_vocab_size

    @property
    def placeholder_token_id(self) -> int:
        return self.text_vocab_size

    def encode(self, values: Tensor) -> Tensor:
        # No token id can carry a fixed vector, so every auxiliary position gets the same id
        # and the vector itself travels in `values`.
        return torch.full_like(values, self.text_vocab_size)

    @torch.no_grad()
    def sample_prior(self, shape: tuple[int, ...], *, device: torch.device | str = "cpu", generator: torch.Generator | None = None) -> Tensor:
        return torch.randint(self.auxiliary_vocab_size, tuple(shape), device=device, generator=generator, dtype=torch.long)

    def embed(self, input_ids: Tensor, values: Tensor | None, aux_mask: Tensor) -> Tensor:
        if values is None:
            raise ValueError("logit-Voronoi auxiliaries are not carried by token ids and must be passed as aux_values")
        sphere_values = values.reshape(-1).long().clamp(max=self.auxiliary_vocab_size - 1)
        vectors = self.embedding_vocabulary.index_select(0, sphere_values).view(*values.shape, -1)
        masked = (values == self.masked_value).unsqueeze(-1)
        return torch.where(masked, self.mask_auxiliary.to(dtype=vectors.dtype), vectors)

    @property
    def embedding_vocabulary(self) -> Tensor:
        """What a slot reads for each auxiliary value; ``auxiliary_vocabulary`` still defines the cells a verify row samples from.

        The [MASK] ablation (megatron ``--ptp-mask-auxiliaries``) trained every completion slot on the mask
        auxiliary alone, so its drafts must read that vector whatever value the verify row was sampled with.
        """
        if self.mask_every_position:
            return self.mask_auxiliary.expand(self.auxiliary_vocab_size, -1)
        return self.auxiliary_vocabulary

    @property
    def weight_scale(self) -> float:
        """How much this geometry weights ``logits / ||hidden||`` against the allocation term."""
        if self.geometry == "additive":
            return 1.0
        if self.geometry == "multiplicative":
            if self.beta <= 0.0:
                raise ValueError(f"multiplicative beta must be positive, got {self.beta}")
            return float(self.beta)
        raise ValueError(f"unknown Voronoi geometry {self.geometry!r}")

    def _geometry_embeddings(self, output_weight: Tensor) -> Tensor:
        if self.geometry == "additive":
            return output_weight
        return torch.nn.functional.normalize(output_weight.float(), dim=-1).to(dtype=output_weight.dtype)

    def _allocation_scores(self, similarity: Tensor) -> Tensor:
        if self.geometry == "additive":
            return similarity
        return (1.0 - similarity.float()).clamp_min_(1e-7).log_().neg_().to(similarity.dtype)

    def _table_key(self, output_weight: Tensor):
        """Identity of the projection the cached tables were built from.

        ``_version`` bumps on any in-place write, so a weight that moves -- during training,
        or if someone mutates it -- invalidates the cache while a frozen one never does.
        Megatron keys its own cache the same way (auxiliary_schemes.py:478).
        """
        return (output_weight.data_ptr(), output_weight._version, tuple(output_weight.shape))

    def _rebuild_tables(self, output_weight: Tensor) -> None:
        embeddings = self._geometry_embeddings(output_weight)
        vocabulary = self.auxiliary_vocabulary.to(device=embeddings.device, dtype=embeddings.dtype)
        mask = self.mask_auxiliary.detach().to(dtype=embeddings.dtype)
        # Drop the previous table before allocating its replacement: it is K x V, which for
        # a 1024-auxiliary Voronoi over a 50k vocabulary is ~100 MB.
        self._scores = None
        self._engine = None
        self._scores = self._allocation_scores(torch.nn.functional.linear(vocabulary, embeddings))
        self._mask_scores = self._allocation_scores(torch.nn.functional.linear(mask, embeddings))
        if self.backend == "iterate":
            # The engine minimizes what the scheme maximizes and reads the table as [V, K]
            # (iterate_voronoi.py:151). Built once with the tables: Megatron rebuilds it per
            # decode call, which at inference would be a V x K negation every round.
            self._engine = _voronoi_engine_class().from_table(self._scores.t().contiguous().neg())
        self._cached_key = self._table_key(output_weight)

    def score_table(self, output_weight: Tensor) -> Tensor:
        """The K x V allocation table: what each auxiliary is worth against each token.

        Cached on the projection's identity. Rebuilding it is a K x H x V matmul, which at
        inference would otherwise run once per decoded token and dominate the forward it is
        supposed to be reading -- measured at 278 tok/s uncached against 469 for the same
        model decoding by argmax.

        Megatron stores this transposed for its Triton backends and indexes columns instead
        (auxiliary_schemes.py:541); the values are the same either way, so this always
        builds it row-major.
        """
        if getattr(self, "_cached_key", None) != self._table_key(output_weight):
            self._rebuild_tables(output_weight)
        return self._scores

    def mask_score_row(self, output_weight: Tensor) -> Tensor:
        """The row the mask auxiliary would occupy, cached alongside the table."""
        if getattr(self, "_cached_key", None) != self._table_key(output_weight):
            self._rebuild_tables(output_weight)
        return self._mask_scores

    def _decode_rows(self, flat_logits: Tensor, hidden_norms: Tensor, rows: Tensor) -> Tensor:
        """The token these score rows win, over whichever candidates the backend weighs."""
        rows = rows[:, : flat_logits.shape[-1]]
        if self.backend == "reject":
            # Scaling each row by its own positive hidden norm leaves the argmax unchanged
            # and avoids materializing a normalized copy of the logits.
            scores = rows.to(dtype=flat_logits.dtype) * hidden_norms[:, None].to(dtype=flat_logits.dtype)
            scores.add_(flat_logits, alpha=self.weight_scale)
            return scores.argmax(dim=-1)

        top_logits, top_indices = flat_logits.topk(self.top_m, dim=-1)
        weights = top_logits.float() / hidden_norms[:, None].float()
        weights.mul_(self.weight_scale)
        candidate_scores = rows.gather(1, top_indices).float()
        winner = (candidate_scores + weights).argmax(dim=-1, keepdim=True)
        return top_indices.gather(1, winner).squeeze(1)

    @torch.no_grad()
    def decode(self, logits: Tensor, hidden_states: Tensor, output_weight: Tensor, values: Tensor) -> Tensor:
        """The token each position's auxiliary was drawn for.

        Read back under the same rule the sampler drew it under, so an auxiliary a backend
        drew for a target decodes to that target. ``hidden_states`` must be the
        **post-final-norm** tensor -- the one feeding the output layer -- because that is
        what the norm in the sampler's weighting refers to.

        Ported from LogitVoronoiScheme.decode (auxiliary_schemes.py:737). The two
        assignment backends are not supported: they partition by an auction or a sweep and
        have to rebuild that assignment to answer, which is a substantially larger port.
        """
        if self.backend not in SUPPORTED_DECODE_BACKENDS:
            raise NotImplementedError(
                f"backend {self.backend!r} decode is not ported; supported: "
                f"{', '.join(SUPPORTED_DECODE_BACKENDS)}. Port "
                "megatron/core/models/ptp/{proportional,iterate}_voronoi.py:decode_auxiliary_tokens."
            )

        vocab_size = logits.shape[-1]
        flat_logits = logits.reshape(-1, vocab_size)
        hidden_norms = self._hidden_norms(hidden_states)
        flat_values = values.reshape(-1).long()

        cells = self._decode_cells(
            flat_logits, hidden_norms, flat_values.clamp(max=self.auxiliary_vocab_size - 1), output_weight
        )
        # A position no auxiliary describes has no cell to be faithful to, so the mask
        # competes wherever the backend's own candidates do (Megatron does the same for the
        # assignment backends: auxiliary_schemes.py _decode_mask_auxiliary).
        unmatched = self._decode_rows(
            flat_logits, hidden_norms, self.mask_score_row(output_weight)[None].expand(flat_logits.shape[0], -1)
        )
        return torch.where(flat_values == self.masked_value, unmatched, cells).view(values.shape)

    def decode_unmasked(self, logits: Tensor, hidden_states: Tensor, output_weight: Tensor, values: Tensor) -> Tensor:
        """``decode`` for positions the caller knows carry a real auxiliary, never the sentinel.

        ``decode`` scores the masked-sentinel branch for every row as well and picks with
        ``torch.where``, which doubles the top-k work. A caller whose values come straight
        from the prior -- PTP's verify rows -- can skip it. Precondition, not checked here
        because checking would be a device sync: no value equals ``masked_value``.
        """
        if self.backend not in SUPPORTED_DECODE_BACKENDS:
            raise NotImplementedError(
                f"backend {self.backend!r} decode is not ported; supported: {', '.join(SUPPORTED_DECODE_BACKENDS)}."
            )
        vocab_size = logits.shape[-1]
        flat_logits = logits.reshape(-1, vocab_size)
        # `iterate` fits from the logits alone, so its hidden norms are three kernels of dead work
        # in every steady round (iterate_voronoi.py's module docstring); the other backends need them.
        hidden_norms = None if self.backend == "iterate" else self._hidden_norms(hidden_states)
        flat_values = values.reshape(-1).long().clamp(max=self.auxiliary_vocab_size - 1)
        return self._decode_cells(flat_logits, hidden_norms, flat_values, output_weight).view(values.shape)

    @staticmethod
    def _hidden_norms(hidden_states: Tensor) -> Tensor:
        return hidden_states.reshape(-1, hidden_states.shape[-1]).float().norm(dim=-1).clamp_min_(1e-12)

    def _decode_cells(self, flat_logits: Tensor, hidden_norms: Tensor, flat_values: Tensor, output_weight: Tensor) -> Tensor:
        """The token each auxiliary's cell holds, under the rule its backend drew it with."""
        # Also what refreshes ``_engine`` when the projection moves, so it precedes the branch.
        table = self.score_table(output_weight)
        if self.backend == "iterate":
            return self._decode_iterate(flat_logits, flat_values)
        return self._decode_rows(flat_logits, hidden_norms, table.index_select(0, flat_values))

    def _decode_iterate(self, flat_logits: Tensor, flat_values: Tensor) -> Tensor:
        """Port of iterate_voronoi.decode_auxiliary_tokens: refit the priced assignment and read the cell.

        The fit reads nothing but the position's logits, so hidden norms play no part here
        (iterate_voronoi.py's module docstring). ``position_chunk_size`` bounds the per-position
        shortlist and assignment buffers, which at the handful of verify rows a round decodes
        never comes into play.
        """
        engine = self._engine
        if flat_logits.shape[-1] != engine.table.shape[0]:
            raise ValueError(
                f"logits cover {flat_logits.shape[-1]} tokens but the score table was built over "
                f"{engine.table.shape[0]}; slice both to the text vocabulary"
            )
        # A round decodes a handful of verify rows, far inside one chunk, so the usual path is a
        # single window; taking it directly saves a whole-tensor copy in every steady round.
        if flat_values.shape[0] <= self.position_chunk_size:
            return self._iterate_window(engine, flat_logits, flat_values)
        tokens = torch.empty_like(flat_values)
        for start in range(0, flat_values.shape[0], self.position_chunk_size):
            window = slice(start, min(start + self.position_chunk_size, flat_values.shape[0]))
            tokens[window] = self._iterate_window(engine, flat_logits[window], flat_values[window])
        return tokens

    def _iterate_window(self, engine, flat_logits: Tensor, flat_values: Tensor) -> Tensor:
        assignment = self._iterate_assign(engine, flat_logits)
        slots = assignment.sigma.gather(1, flat_values[:, None])
        return assignment.tokens.gather(1, slots).squeeze(1)

    def _iterate_assign(self, engine, flat_logits: Tensor):
        return engine.assign(
            flat_logits, n_targets=self.top_m, k=min(self.iterate_shortlist, self.top_m),
            rounds=self.iterate_rounds, iterations=self.iterate_sweeps,
        )

    def iterate_assignment(self, logits: Tensor, output_weight: Tensor):
        """The whole priced partition at each row, for a caller that needs every cell's size and not just one cell."""
        if self.backend != "iterate":
            raise NotImplementedError(f"iterate_assignment needs the iterate backend, not {self.backend!r}")
        self.score_table(output_weight)
        return self._iterate_assign(self._engine, logits.reshape(-1, logits.shape[-1]))

    def _decode_todo(self) -> str:  # pragma: no cover - decode is implemented
        return "LogitVoronoiAuxiliary.decode is implemented"


class BinaryFloatEmbedding(nn.Module):
    """Port of megatron/core/models/ptp/u_embeddings.py:19."""

    def __init__(self, embedding_dim: int, num_bits: int = 32, dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.num_bits = int(num_bits)
        self.u_adapter = nn.Linear(self.num_bits, embedding_dim, dtype=dtype)

    def forward(self, u: Tensor) -> Tensor:
        u = u.to(torch.float32).clamp(0.0, 1.0)
        powers = 2.0 ** torch.arange(1, self.num_bits + 1, device=u.device, dtype=torch.float32)
        bits = torch.floor(u.unsqueeze(-1) * powers) % 2.0
        return self.u_adapter(bits.to(self.u_adapter.weight.dtype))


class ScalarCdfAuxiliary(PTPAuxiliaryScheme):
    kind = "scalar_cdf"

    def __init__(
        self,
        hidden_size: int,
        text_vocab_size: int,
        aux_vocab_size: int,
        *,
        u_embed_type: str = "binary_float",
        num_bits: int = 32,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if u_embed_type != "binary_float":
            raise NotImplementedError(
                f"u_embed_type={u_embed_type!r} is not ported; port the matching class from "
                "megatron/core/models/ptp/u_embeddings.py:130 (each is ~10 lines)"
            )
        self.u_embed_type = u_embed_type
        self.text_vocab_size = int(text_vocab_size)
        self.aux_vocab_size = int(aux_vocab_size)
        self.u_embedding_model = BinaryFloatEmbedding(int(hidden_size), num_bits=num_bits, dtype=dtype)

    @property
    def masked_value(self) -> None:
        # The auxiliary value *is* the token id here, so there is no out-of-band sentinel.
        return None

    @property
    def placeholder_token_id(self) -> int:
        return self.text_vocab_size

    def encode(self, values: Tensor) -> Tensor:
        buckets = torch.clamp((values * self.aux_vocab_size).floor().long(), 0, self.aux_vocab_size - 1)
        return buckets + self.text_vocab_size

    @torch.no_grad()
    def sample_prior(self, shape: tuple[int, ...], *, device: torch.device | str = "cpu", generator: torch.Generator | None = None) -> Tensor:
        return torch.rand(tuple(shape), device=device, generator=generator)

    def decode_values(self, token_ids: Tensor, aux_mask: Tensor) -> Tensor:
        """Bucket centre of each auxiliary token id, which is the value the model reads."""
        bucket_ids = torch.where(aux_mask, token_ids - self.text_vocab_size, torch.zeros_like(token_ids))
        return (bucket_ids.to(torch.float32) + 0.5) / float(self.aux_vocab_size)

    def embed(self, input_ids: Tensor, values: Tensor | None, aux_mask: Tensor) -> Tensor:
        # The model reads the quantized bucket, never the exact draw: the token id is the
        # whole channel (auxiliary_schemes.py:251).
        return self.u_embedding_model(self.decode_values(input_ids, aux_mask))

    def _decode_todo(self) -> str:
        return (
            "ScalarCdfAuxiliary.decode is not ported yet (NOTES.md step A). Port "
            "ScalarCdfScheme.decode (auxiliary_schemes.py:239), which is invert_cdf over the "
            "text-only logit columns -- see megatron/core/models/ptp/logit_cdf.py."
        )


class LinearInterpolationAuxiliary(PTPAuxiliaryScheme):
    """mandt-lab/ptp's auxiliary: u in [0, 1] blends learned vectors, and decodes by inverse CDF.

    Port of ``ptp.auxiliary_embed.LinearInterpolationEmbedding`` and of the verify side of
    ``ParallelSamplingLightningModule.generate``: the teacher's top-k probabilities at temperature 1,
    renormalised and ordered by token id, and the token is the bin that holds u.
    """

    kind = "linear_interpolation"

    def __init__(self, hidden_size: int, text_vocab_size: int, *, num_embeddings: int = 3, top_k: int = 128) -> None:
        super().__init__()
        self.text_vocab_size = int(text_vocab_size)
        self.top_k = int(top_k)
        # float32 like the checkpoint: the blend is cast to the model's dtype only once it is made
        self.embedding = nn.Embedding(int(num_embeddings), int(hidden_size), dtype=torch.float32)

    @property
    def masked_value(self) -> None:
        return None

    @property
    def placeholder_token_id(self) -> int:
        return self.text_vocab_size

    def encode(self, values: Tensor) -> Tensor:
        return torch.full(values.shape, self.text_vocab_size, dtype=torch.long, device=values.device)

    @torch.no_grad()
    def sample_prior(self, shape: tuple[int, ...], *, device: torch.device | str = "cpu", generator: torch.Generator | None = None) -> Tensor:
        return torch.rand(tuple(shape), device=device, generator=generator, dtype=torch.float32)

    def embed(self, input_ids: Tensor, values: Tensor | None, aux_mask: Tensor) -> Tensor:
        scaled = values.to(torch.float32) * (self.embedding.num_embeddings - 1)
        lower_f = torch.floor(scaled)
        lower = lower_f.long().clamp(0, self.embedding.num_embeddings - 1)
        upper = torch.clamp(lower + 1, max=self.embedding.num_embeddings - 1)
        frac = (scaled - lower_f).unsqueeze(-1)
        return self.embedding(lower) * (1.0 - frac) + self.embedding(upper) * frac

    @torch.no_grad()
    def decode(self, logits: Tensor, hidden_states: Tensor, output_weight: Tensor, values: Tensor) -> Tensor:
        return self.decode_unmasked(logits, hidden_states, output_weight, values)

    def decode_unmasked(self, logits: Tensor, hidden_states: Tensor, output_weight: Tensor, values: Tensor) -> Tensor:
        probs = torch.softmax(logits.reshape(-1, logits.shape[-1]).float(), dim=-1)
        top_probs, top_indices = probs.topk(self.top_k, dim=-1)
        order = top_indices.argsort(dim=-1)
        probs_by_id = top_probs.gather(1, order)
        right_edges = (probs_by_id / probs_by_id.sum(dim=-1, keepdim=True)).cumsum(dim=-1)
        right_edges[:, -1] = 1.0
        bins = (right_edges > values.reshape(-1, 1).float()).to(torch.int8).argmax(dim=-1, keepdim=True)
        return top_indices.gather(1, order).gather(1, bins).squeeze(1).view(values.shape)

    def _decode_todo(self) -> str:  # pragma: no cover - decode is implemented
        return "LinearInterpolationAuxiliary.decode is implemented"


def build_auxiliary_scheme(config, dtype: torch.dtype | None = None) -> PTPAuxiliaryScheme:
    spec = dict(getattr(config, "auxiliary_scheme", None) or {})
    kind = spec.pop("kind", "scalar_cdf")
    spec.pop("masked_value", None)
    if kind == "logit_voronoi":
        return LogitVoronoiAuxiliary(
            auxiliary_vocab_size=spec.pop("auxiliary_vocab_size"),
            hidden_size=config.hidden_size,
            text_vocab_size=config.text_vocab_size,
            dtype=dtype,
            **spec,
        )
    if kind == "scalar_cdf":
        spec.pop("sampling_approach", None)
        spec.pop("beta_concentration", None)
        spec.pop("use_center_auxiliaries", None)
        return ScalarCdfAuxiliary(
            hidden_size=config.hidden_size,
            text_vocab_size=config.text_vocab_size,
            aux_vocab_size=spec.pop("aux_vocab_size", config.num_aux_tokens),
            dtype=dtype,
            **spec,
        )
    if kind == "linear_interpolation":
        return LinearInterpolationAuxiliary(hidden_size=config.hidden_size, text_vocab_size=config.text_vocab_size, **spec)
    raise ValueError(f"unknown auxiliary scheme kind {kind!r}")


__all__ = ["PTPAuxiliaryScheme", "LogitVoronoiAuxiliary", "ScalarCdfAuxiliary", "LinearInterpolationAuxiliary", "build_auxiliary_scheme"]
