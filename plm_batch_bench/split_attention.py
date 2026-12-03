"""Attention split at each request's offset: the confirmed prefix on FlashAttention 3 or 4, the step's own keys on a small kernel.

Every row of a step -- a PTP round, a prefill chunk -- sees all of its request's keys before the request's
offset, so that half needs no mask: FlashAttention's paged varlen kernel reads each request's prefix once per
KV head for all its rows and query heads. Only the keys this step writes need the round mask, and
``round_attention`` does them and the log-sum-exp merge in one launch. A step with no round in it is plain
causal attention and runs as one FlashAttention call.

Under FlexAttention the mask ran on every key a 16-row query block could reach, once per query head, so a
round re-read its whole prefix 28 times per layer, and a query block shared by two requests read both
prefixes. FlexAttention's BlockMask is not built at all: the builder hands the forward this module's metadata.

On by default for PTP; ``PTP_ATTENTION=flex`` keeps FlexAttention for the whole step, and ``PTP_ATTENTION=check``
also runs FlexAttention and an fp32 reference beside every layer call (``attention_check``; eager runs only). The KV
cache keeps the FlexAttention backend's layout (K and V interleaved per head), which FlashAttention reads through strides.
"""

from __future__ import annotations

import functools
import math
import os
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

import torch
from vllm.vllm_flash_attn import flash_attn_interface  # noqa: F401  (registers torch.ops._vllm_fa3_C, called directly below)

from . import fa4_prefix
from .pdl import use_pdl
from .paged_round_attention import SplitScratch, paged_round_attention, paged_round_attention_split
from .round_attention import round_attention

ENV = "PTP_ATTENTION"
PREFIX_KERNEL_ENV = "PTP_PREFIX_KERNEL"  # auto (default), fa3, fa4 or fused (paged_round_attention: both halves in one kernel)
# FlashAttention 4 takes 9-37% less GPU time on the prefix than FlashAttention 3 but ~35 us more host time a call, so it runs
# where the GPU time dominates: under a FULL cudagraph, for a few requests, or at long context. Its 128-row tiles hold a k=10
# request's 440 packed GQA rows in 4 tiles (86% full) and a k=4 request's 80 rows in one (192-row tiles: 76% and 42%): as fast or
# faster wherever FlashAttention 4 runs (64 users at 4k: 0.67 against 0.80 ms a layer; k=4, 64 users at 16k: 0.87 against 1.10).
FA4_TILE = (128, 128)
# Where 128-row tiles leave much of the last tile empty, a request's packed rows take other tiles (prefix GPU time a layer):
# - at most 64 rows (k <= 3) fill a 64-row tile, one MMA warpgroup, instead of half a 128-row one, and the prefix then reads the KV
#   near AR's decode rate (k=3, 64 users at 16k: 713 -> 617 us; 16 users at 64k: 844 -> 623; AR 606 and 620);
# - beyond that, 192-row tiles (three MMA warpgroups) where they pad less (k=6: 168 rows in one, 16 users at 16k: 363 -> 255 us) or as
#   little (k=8 and k=9: 288 and 360 rows in two, 5-8% less time); k=4, 5, 7 and 10 stay on 128-row tiles (k=10: 707 against 778 us).
FA4_SMALL_TILE = (64, 128)
FA4_LARGE_TILE = (192, 128)
# FlashAttention 4 splits the keys only to fill a single wave of CTAs, so between one and two waves the last one runs a quarter to
# two thirds empty (k=4 with 24 users, 192 CTAs on 132 SMs). Below two waves this picks the fewest splits that fill the last wave to
# 90%, each split keeping at least 8 key tiles: 24 k=4 users at 64k 1.49 -> 1.27 ms a layer, 5 k=10 users 1.18 -> 0.92.
FA4_WAVE_FILL = 0.9
FA4_MIN_TILES_PER_SPLIT = 8
# From a full wave on, at long context, the split count minimises a cost model fitted to sustained, power-capped sweeps of the kernel alone
# (k=3, 5 and 7 at 16-28 users and 64k, k=5 at 24-111 users and 16k): a CTA costs its key tiles plus FA4_SPLIT_OVERHEAD_TILES, and an SM
# left idle in the last wave costs FA4_IDLE_SM_WEIGHT of a busy one, because the busy SMs clock up at the power cap. Sustained, a layer:
# k=7 at 64k, 20 users (320 CTAs) 2208 -> 1955 us at 2 splits, 28 users 3010 -> 2742; k=5 at 64k, 20 users 1144 -> 1106 at 4 splits
# instead of 3. Not for a nano-batch's half: at 16k, 111 users (halves of 55 and 56, 839 -> 809 us alone at 2 splits) the step took 3% longer.
FA4_SPLIT_OVERHEAD_TILES = 3
FA4_IDLE_SM_WEIGHT = 0.5
FA4_MODEL_MIN_KEY_TILES = 128
FA4_MAX_REQUESTS = 16
FA4_MIN_CONTEXT = 8192
# Under a FULL cudagraph the host cost is gone, but beyond this many requests at short context FlashAttention 3 is the faster prefix
# kernel on the GPU (820 rounds of k=4: 109 against 121 ms a step). It is one of bench.round_capture_sizes' round counts, so a graph's
# capture (at its own request count) and each replay (at most that many requests, more than the next smaller count) pick the same
# kernel. From FA4_MIN_GRAPH_CONTEXT (the engine's max_model_len, the same at capture and replay) FlashAttention 4 is faster at any
# count: 149 k=10 rounds over 2k keys 0.86 against 1.05 ms a layer, 256 k=4 rounds over 4k keys 0.97 against 1.27.
FA4_MAX_GRAPH_REQUESTS = 64
FA4_MIN_GRAPH_CONTEXT = 2048
# The fused kernel (paged_round_attention) takes 20-35% less GPU time than FlashAttention 3 plus the round kernel at 1k context (149 rounds of
# k=10: 486 against 632 us a layer; 820 of k=4: 792 against 1092) but up to 20% more from ~4k keys on, where FlashAttention's long key loops
# pay off. A FULL cudagraph records one kernel for every context it replays, so the context bound is the engine's max_model_len.
FUSED_MAX_MODEL_LEN = 2048
# Its tiles are 16 rows of one KV head. With few of them it splits each tile's keys over up to FUSED_TARGET_PROGRAMS programs, each keeping at
# least 256 keys: one k=10 round at 1k 15.5 (FlashAttention 4 plus the round kernel) -> 11.6 us a layer, one k=4 round 13.3 -> 8.3, 4 k=4 rounds
# 16.1 -> 11.0. Unsplit, it needs about three tiles an SM to beat FlashAttention 4 in the engine (8 k=10 rounds 5.60 -> 5.52 ms a step, 32 k=4
# rounds 4.95 -> 4.86); at two (4 k=10 rounds, 16 k=4 rounds) the step was 3-5% slower, so those keep FlashAttention.
FUSED_TARGET_PROGRAMS = 336
FUSED_MIN_SPLIT_KEYS = 256
FUSED_MIN_TILES_PER_SM = 3
FUSED_BLOCK_ROWS = 16
# Beside a prefill chunk the rounds alone take the fused kernel from this many round rows (k=4, 1024 users: 2% more e2e tok/s); a few rounds
# beside a long chunk would leave its SMs idle (k=4, 64 users: 0.8-2.5% slower when gated on the step's tokens instead).
FUSED_MIN_MIXED_ROUND_ROWS = 1024
# vLLM's own bound for FlashAttention 3 under a FULL cudagraph (AttentionConfig.flash_attn_max_num_splits_for_cuda_graph).
MAX_SPLITS_UNDER_GRAPHS = 32
# A graph allocates the split accumulators for its bound, splits x tokens x 8 KB: keep them near 128 MB at any capture size.
SPLIT_TOKENS_UNDER_GRAPHS = 16384


def enabled() -> bool:
    return os.environ.get(ENV, "split") != "flex"


def checking() -> bool:
    return os.environ.get(ENV) == "check"


@dataclass
class RoundTables:
    """``BatchedRoundMask``'s device tables, indexed by a request's row in the batch."""

    is_round: torch.Tensor
    depth: torch.Tensor
    own_start: torch.Tensor


class Path(Enum):
    CAUSAL = "causal"  # no round in the step: FlashAttention alone, causally
    ROUNDS = "rounds"  # rounds and short rows: FlashAttention over every prefix, the round kernel over every request's step keys
    MIXED = "mixed"    # rounds beside a prefill chunk: FlashAttention causally for the chunks, the round path for the rounds only


@dataclass
class SplitAttentionMetadata:
    num_actual_tokens: int
    num_reqs: int
    max_query_len: int
    max_seq_len: int
    max_model_len: int
    query_start_loc: torch.Tensor
    seq_lens: torch.Tensor
    prefix_lens: torch.Tensor
    block_table: torch.Tensor
    num_splits: int
    prefix_on_fa4: bool
    fused_splits: int  # key splits of the fused kernel (paged_round_attention) for a ROUNDS step; 0 runs FlashAttention and the round kernel
    tables: RoundTables
    schedule_for: Callable[["SplitAttentionMetadata", str, bool], torch.Tensor]
    fused_scratch: SplitScratch
    # Set by the model state: a graph records the round path once, so it must be the one every replay runs.
    under_graph: bool = False
    # One of two nano-batches whose kernels share the GPU (nano_batch): the other half's kernels fill an idle SM, so waves are not modelled.
    nano_half: bool = False
    path: Path | None = None
    round_rows: int | None = None
    lengths: dict[str, torch.Tensor] = field(default_factory=dict)
    schedules: dict[str, torch.Tensor] = field(default_factory=dict)

    def key_lengths(self, keys: str) -> torch.Tensor:
        """Keys per request for one FlashAttention call: ``prefix`` or ``all``, of every request or of those in (or out of) a round."""
        if keys not in self.lengths:
            self.lengths[keys] = _key_lengths(self, keys)
        return self.lengths[keys]

    def schedule(self, keys: str, causal: bool) -> torch.Tensor:
        """FlashAttention 3's tile schedule for one kind of call, made once per step and shared by every layer."""
        if keys not in self.schedules:
            self.schedules[keys] = self.schedule_for(self, keys, causal)
        return self.schedules[keys]


def _key_lengths(metadata: SplitAttentionMetadata, keys: str) -> torch.Tensor:
    num_reqs = metadata.num_reqs
    if keys == "prefix":
        return metadata.prefix_lens[:num_reqs]
    if keys == "all":
        return metadata.seq_lens[:num_reqs]
    is_round = metadata.tables.is_round[:num_reqs]
    if keys == "round prefix":
        return torch.where(is_round, metadata.prefix_lens[:num_reqs], 0)
    return torch.where(is_round, 0, metadata.seq_lens[:num_reqs])


_TABLES: list[RoundTables] = []


def bind_round_tables(tables: RoundTables) -> None:
    _TABLES[:] = [tables]


def install() -> None:
    """Idempotent: route the FlexAttention backend's builder and forward through the split once round tables are bound."""
    from vllm.v1.attention.backends.flex_attention import FlexAttentionImpl, FlexAttentionMetadataBuilder

    if getattr(FlexAttentionMetadataBuilder.build, "_ptp_split", False):
        return
    original_build = FlexAttentionMetadataBuilder.build
    original_forward = FlexAttentionImpl.forward

    def build(self: Any, common_prefix_len: int, common_attn_metadata: Any, fast_build: bool = False) -> Any:
        if not _TABLES:
            return original_build(self, common_prefix_len, common_attn_metadata, fast_build)
        metadata = _SplitBuilder.of(self).build(common_attn_metadata)
        if checking():
            metadata.flex = original_build(self, common_prefix_len, common_attn_metadata, fast_build)
        return metadata

    def forward(self: Any, layer: Any, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, kv_cache: torch.Tensor, attn_metadata: Any,
                output: torch.Tensor, output_scale: Any = None, output_block_scale: Any = None) -> torch.Tensor:
        if not isinstance(attn_metadata, SplitAttentionMetadata):
            return original_forward(self, layer, query, key, value, kv_cache, attn_metadata, output, output_scale, output_block_scale)
        if checking():
            from .attention_check import check_layer

            return check_layer(self, layer, query, key, value, kv_cache, attn_metadata, output, split_forward, original_forward, _path(attn_metadata).value)
        return split_forward(self, query, key, value, kv_cache, attn_metadata, output)

    build._ptp_split = True  # type: ignore[attr-defined]
    FlexAttentionMetadataBuilder.build = build
    FlexAttentionImpl.forward = forward


class _SplitBuilder:
    """Per FlexAttention builder: persistent buffers, so a FULL cudagraph reads each step's values at replay."""

    def __init__(self, builder: Any) -> None:
        config = builder.vllm_config
        self.block_size = builder.block_size
        self.num_heads_q, self.num_heads_kv, self.head_dim = builder.num_heads_q, builder.num_heads_kv, builder.headdim
        self.dtype = config.model_config.dtype
        self.max_model_len = config.model_config.max_model_len
        self.max_graph_tokens = config.compilation_config.max_cudagraph_capture_size or 0
        self.full_graphs = config.compilation_config.cudagraph_mode.has_full_cudagraphs()
        max_reqs = config.scheduler_config.max_num_seqs
        self.prefix_lens = torch.zeros(max_reqs, dtype=torch.int32, device=builder.device)
        # FlashAttention 3's scheduler metadata: a semaphore plus four vectors per request, padded to 4 (as vLLM's FlashAttention backend sizes it).
        size = 1 + -(-max(max_reqs, self.max_graph_tokens) // 4) * 4 * 4
        self.schedule_buffers = {keys: torch.zeros(size, dtype=torch.int32, device=builder.device) for keys in ("prefix", "all", "round prefix", "chunk all")}
        # A split never runs more than FUSED_TARGET_PROGRAMS programs.
        packed_rows = self.num_heads_q // self.num_heads_kv * FUSED_BLOCK_ROWS
        self.fused_scratch = SplitScratch.allocate(FUSED_TARGET_PROGRAMS, packed_rows, self.head_dim, builder.device)

    @classmethod
    def of(cls, builder: Any) -> "_SplitBuilder":
        if not hasattr(builder, "_ptp_split_builder"):
            builder._ptp_split_builder = cls(builder)
        return builder._ptp_split_builder

    def build(self, common: Any) -> SplitAttentionMetadata:
        from vllm.v1.attention.backends.flex_attention import copy_to_persistent

        prefix_lens = copy_to_persistent(self.prefix_lens, common.compute_num_computed_tokens().clamp(min=0).to(torch.int32))
        num_splits = graph_splits(common.num_actual_tokens) if self.full_graphs and common.num_actual_tokens <= self.max_graph_tokens else 0
        return SplitAttentionMetadata(
            num_actual_tokens=common.num_actual_tokens, num_reqs=common.num_reqs, max_query_len=common.max_query_len, max_seq_len=common.max_seq_len,
            max_model_len=self.max_model_len,
            query_start_loc=common.query_start_loc, seq_lens=common.seq_lens, prefix_lens=prefix_lens, block_table=common.block_table_tensor[: common.num_reqs],
            num_splits=num_splits, prefix_on_fa4=prefix_on_fa4(common.num_reqs, common.max_seq_len),
            fused_splits=fused_splits(common.num_reqs, common.max_query_len, self.num_heads_kv, self.max_model_len, _num_sms(self.prefix_lens.device)),
            tables=_TABLES[0], schedule_for=self.schedule, fused_scratch=self.fused_scratch,
        )

    def schedule(self, metadata: SplitAttentionMetadata, keys: str, causal: bool) -> torch.Tensor:
        from vllm.vllm_flash_attn.flash_attn_interface import get_scheduler_metadata

        schedule = get_scheduler_metadata(
            batch_size=metadata.num_reqs, max_seqlen_q=metadata.max_query_len, max_seqlen_k=metadata.max_seq_len, num_heads_q=self.num_heads_q,
            num_heads_kv=self.num_heads_kv, headdim=self.head_dim, cache_seqlens=metadata.key_lengths(keys), qkv_dtype=self.dtype,
            cu_seqlens_q=metadata.query_start_loc, page_size=self.block_size, causal=causal, num_splits=metadata.num_splits,
        )
        # The tail is zeroed as vLLM's backend does: a FULL graph's stale entries would send thread blocks to write outputs.
        buffer = self.schedule_buffers[keys]
        buffer[: schedule.shape[0]].copy_(schedule)
        buffer[schedule.shape[0]:].zero_()
        return buffer[: schedule.shape[0]]


def prefix_on_fa4(num_reqs: int, max_seq_len: int) -> bool:
    choice = os.environ.get(PREFIX_KERNEL_ENV, "auto")
    if choice != "auto":
        return choice == "fa4"
    return num_reqs <= FA4_MAX_REQUESTS or max_seq_len >= FA4_MIN_CONTEXT


def fused_splits(num_reqs: int, max_query_len: int, num_kv_heads: int, max_model_len: int, num_sms: int) -> int:
    """Key splits of the fused kernel, 0 for FlashAttention. From the step's shape and the engine's max_model_len, which a FULL cudagraph's
    capture and its replays share."""
    choice = os.environ.get(PREFIX_KERNEL_ENV, "auto")
    if not fused_allowed(max_model_len):
        return 0
    num_tiles = num_reqs * num_kv_heads * -(-max_query_len // FUSED_BLOCK_ROWS)
    splits = max(1, min(FUSED_TARGET_PROGRAMS // num_tiles, max_model_len // FUSED_MIN_SPLIT_KEYS))
    if choice == "auto" and splits == 1 and num_tiles < FUSED_MIN_TILES_PER_SM * num_sms:
        return 0
    return splits


def fused_allowed(max_model_len: int) -> bool:
    choice = os.environ.get(PREFIX_KERNEL_ENV, "auto")
    return choice == "fused" or (choice == "auto" and max_model_len <= FUSED_MAX_MODEL_LEN)


def fa4_splits(num_ctas: int, num_key_tiles: int, num_sms: int, alone: bool = True) -> int:
    """KV splits for ``num_ctas`` unsplit CTAs: 0 leaves the choice to FlashAttention 4's own heuristic where it fills its waves.
    ``alone``: no other kernel runs beside it."""
    if alone and num_ctas >= num_sms and num_key_tiles >= FA4_MODEL_MIN_KEY_TILES:
        return _modelled_splits(num_ctas, num_key_tiles, num_sms)
    if num_ctas >= 2 * num_sms or _wave_fill(num_ctas * max(1, num_sms // num_ctas), num_sms) >= FA4_WAVE_FILL:
        return 0
    for splits in range(2, num_key_tiles // FA4_MIN_TILES_PER_SPLIT + 1):
        if _wave_fill(num_ctas * splits, num_sms) >= FA4_WAVE_FILL:
            return splits
    return 0


def _modelled_splits(num_ctas: int, num_key_tiles: int, num_sms: int) -> int:
    return min(range(1, num_key_tiles // FA4_MIN_TILES_PER_SPLIT + 1), key=lambda splits: (_split_cost(num_ctas, num_key_tiles, num_sms, splits), splits))


def _split_cost(num_ctas: int, num_key_tiles: int, num_sms: int, splits: int) -> float:
    """Key tiles an SM works through, the idle SMs of the last wave weighted by FA4_IDLE_SM_WEIGHT."""
    waves = num_ctas * splits / num_sms
    return (waves + FA4_IDLE_SM_WEIGHT * (math.ceil(waves) - waves)) * (-(-num_key_tiles // splits) + FA4_SPLIT_OVERHEAD_TILES)


def _wave_fill(num_ctas: int, num_sms: int) -> float:
    return num_ctas / (-(-num_ctas // num_sms) * num_sms)


def graph_splits(num_tokens: int) -> int:
    """FlashAttention 3's split bound for a step a FULL cudagraph may run: splits only pay when a few requests leave SMs idle."""
    return max(1, min(MAX_SPLITS_UNDER_GRAPHS, SPLIT_TOKENS_UNDER_GRAPHS // max(num_tokens, 1)))


def prepare_for_graph(metadata: SplitAttentionMetadata) -> None:
    """A FULL cudagraph runs the round path and reads its schedule from the persistent buffer: write it now, outside the graph."""
    metadata.under_graph = True
    if metadata.fused_splits:
        return
    choice = os.environ.get(PREFIX_KERNEL_ENV, "auto")
    few_or_long = metadata.num_reqs <= FA4_MAX_GRAPH_REQUESTS or metadata.max_model_len >= FA4_MIN_GRAPH_CONTEXT
    metadata.prefix_on_fa4 = choice == "fa4" or (choice == "auto" and few_or_long)
    if not metadata.prefix_on_fa4:
        # Enough requests fill the GPU without splits, and an unsplit kernel needs no accumulators sized at capture.
        if metadata.num_reqs > FA4_MAX_GRAPH_REQUESTS:
            metadata.num_splits = 1
        metadata.schedule("prefix", False)


def split_forward(impl: Any, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, kv_cache: torch.Tensor,
                  metadata: SplitAttentionMetadata, output: torch.Tensor) -> torch.Tensor:
    num_tokens = metadata.num_actual_tokens
    key_cache, value_cache = _cache_views(impl, kv_cache)
    path = _path(metadata)
    if path is Path.CAUSAL:
        _flash_attention(impl, query[:num_tokens], key_cache, value_cache, metadata, "all", True, out=output[:num_tokens])
        return output
    if path is Path.MIXED:
        # Rows of the requests in a round get FlashAttention's empty causal result here; the round kernel overwrites them.
        _flash_attention(impl, query[:num_tokens], key_cache, value_cache, metadata, "chunk all", True, out=output[:num_tokens])
    tables = metadata.tables
    if path is Path.ROUNDS and metadata.fused_splits:
        _fused_attention(query, key, value, kv_cache, metadata, output, impl.scale)
        return output
    if path is Path.MIXED and fused_allowed(metadata.max_model_len) and _round_rows(metadata) >= FUSED_MIN_MIXED_ROUND_ROWS:
        # None of the rounds is longer than a round, so the grid covers one round's width.
        paged_round_attention(query, key, value, kv_cache, metadata.block_table, output, metadata.query_start_loc, metadata.prefix_lens, tables.is_round,
                              tables.depth, tables.own_start, metadata.num_reqs, tables.depth.shape[1], impl.scale, block_rows=FUSED_BLOCK_ROWS, rounds_only=True)
        return output
    prefix_keys = "round prefix" if path is Path.MIXED else "prefix"
    prefix_out, prefix_lse = _prefix_attention(impl, query[:num_tokens], key_cache, value_cache, metadata, prefix_keys)
    round_attention(query, key, value, prefix_out, prefix_lse, output, metadata.query_start_loc, metadata.prefix_lens,
                    tables.is_round, tables.depth, tables.own_start, metadata.num_reqs, metadata.max_query_len, impl.scale, rounds_only=path is Path.MIXED)
    return output


def _fused_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, kv_cache: torch.Tensor, metadata: SplitAttentionMetadata,
                     output: torch.Tensor, scale: float) -> None:
    tables = metadata.tables
    arguments = (query, key, value, kv_cache, metadata.block_table, output, metadata.query_start_loc, metadata.prefix_lens, tables.is_round, tables.depth,
                 tables.own_start, metadata.num_reqs, metadata.max_query_len, scale)
    splits = metadata.fused_splits
    if splits == 1:
        paged_round_attention(*arguments, block_rows=FUSED_BLOCK_ROWS)
    else:
        paged_round_attention_split(*arguments, splits, metadata.fused_scratch, block_rows=FUSED_BLOCK_ROWS)


def _round_rows(metadata: SplitAttentionMetadata) -> int:
    """Rows of the step's requests in a round, counted once per step."""
    if metadata.round_rows is None:
        from .batched import ROUND, active_plan

        metadata.round_rows = int((active_plan().kinds == ROUND).sum()) * metadata.tables.depth.shape[1]
    return metadata.round_rows


def _path(metadata: SplitAttentionMetadata) -> Path:
    if metadata.under_graph:
        return Path.ROUNDS
    if metadata.path is None:
        from .batched import ROUND, active_plan

        kinds = active_plan().kinds
        if kinds is None or not (kinds == ROUND).any():
            metadata.path = Path.CAUSAL
        else:
            # A chunk longer than a round would run causally through the round kernel, which is built for a round's rows.
            metadata.path = Path.MIXED if metadata.max_query_len > metadata.tables.depth.shape[1] else Path.ROUNDS
    return metadata.path


def _cache_views(impl: Any, kv_cache: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The layer's KV cache as FlashAttention's paged ``[pages, page, kv heads, head_dim]`` keys and values, made once per layer."""
    views = getattr(impl, "_ptp_cache_views", None)
    if views is None or views[0] is not kv_cache:
        views = (kv_cache, *kv_cache.transpose(1, 2).split(impl.head_size, dim=-1))
        impl._ptp_cache_views = views
    return views[1], views[2]


def _prefix_attention(impl: Any, query: torch.Tensor, key_cache: torch.Tensor, value_cache: torch.Tensor, metadata: SplitAttentionMetadata,
                      keys: str) -> tuple[torch.Tensor, torch.Tensor]:
    if not metadata.prefix_on_fa4:
        return _flash_attention(impl, query, key_cache, value_cache, metadata, keys, False)
    # FlashAttention 4 picks its KV splits on the host from max_seqlen_k. A capture sees the dummy batch's few keys, so a graph is
    # told the longest context it may replay: it then records enough splits, and each replay divides the real keys among them.
    max_seqlen_k = metadata.max_model_len if metadata.under_graph else metadata.max_seq_len
    tile = fa4_tile(metadata.max_query_len * (query.shape[1] // key_cache.shape[2]))
    num_splits = fa4_splits(_fa4_ctas(metadata, query.shape[1], key_cache.shape[2], tile[0]), -(-max_seqlen_k // tile[1]), _num_sms(query.device),
                            alone=not metadata.nano_half)
    return fa4_prefix.forward(query, key_cache, value_cache, metadata.query_start_loc, metadata.key_lengths(keys), metadata.max_query_len, max_seqlen_k,
                              metadata.block_table, impl.scale, tile, num_splits, use_pdl(query.shape[0]))


def fa4_tile(packed_rows: int) -> tuple[int, int]:
    if packed_rows <= FA4_SMALL_TILE[0]:
        return FA4_SMALL_TILE
    return min((FA4_LARGE_TILE, FA4_TILE), key=lambda tile: -(-packed_rows // tile[0]) * tile[0])


def _fa4_ctas(metadata: SplitAttentionMetadata, num_heads: int, num_kv_heads: int, tile_rows: int) -> int:
    """FlashAttention 4's unsplit CTAs: one per KV head and tile of packed rows of the longest request (its query heads share a CTA)."""
    return metadata.num_reqs * num_kv_heads * -(-metadata.max_query_len * (num_heads // num_kv_heads) // tile_rows)


@functools.cache
def _num_sms(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def _flash_attention(impl: Any, query: torch.Tensor, key_cache: torch.Tensor, value_cache: torch.Tensor, metadata: SplitAttentionMetadata,
                     keys: str, causal: bool, out: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """FlashAttention 3's varlen paged forward, called as vLLM's ``flash_attn_varlen_func`` calls it, minus its 10 us of Python a layer."""
    out, lse, _, _ = torch.ops._vllm_fa3_C.fwd(
        query, key_cache, value_cache, None, None, None, out, metadata.query_start_loc, None, None, None, metadata.key_lengths(keys),
        metadata.max_query_len, metadata.max_seq_len, metadata.block_table, None, None, None, None, None, None, None, None,
        impl.scale, causal, -1, -1, 0.0, True, metadata.schedule(keys, causal), metadata.num_splits, None, 0, None, 1, 0, None,
    )
    return out, lse


__all__ = ["enabled", "install", "bind_round_tables", "prepare_for_graph", "RoundTables", "SplitAttentionMetadata", "split_forward"]
