"""A long-context round step of many requests as two nano-batches on two streams, so one half's GEMMs can run beside the other half's attention.

At long context a layer is GEMMs (compute) and then attention (mostly KV reads), one after the other, for the whole step.
Here the step's requests are split into two halves, each on its own stream with no ordering between them beyond the start
and the end, and the GPU interleaves their kernels. Every half computes what the whole step does for its rows, on the same
kernels; only the row count of each GEMM and attention call changes.

It pays only where the GEMMs are a large share of the step. The GPU runs at its power cap there and FlashAttention fills every
SM, so the overlap is small: 16k context, k=5, 96 users 42.69 -> 42.20 ms a step, 64 users 28.94 -> 28.84; at 16-32 users and
at 64k context the halves' smaller attention calls cost more than the overlap gives (64k, 24 users: 33.0 -> 33.5), so the
split needs MIN_REQUESTS. Making the halves' attention calls take turns (each waiting for the other half's previous one) was
slower still.

The decoder runs eagerly here: it is only taken under a FULL cudagraph (``SplitAttentionMetadata.under_graph``), whose capture
records the kernels and both streams once. The residual add and RMS norm are one Triton kernel with vLLM's native arithmetic
(fp32, the residual rounded once), where the compiled step fuses them in inductor's kernel: an arithmetic change, judged by
the teacher.

``PLM_NANO_BATCH=0`` keeps vLLM's compiled forward everywhere; ``force`` splits every FULL-graph step of two or more requests.
"""

from __future__ import annotations

import dataclasses
import functools
import os
from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention.attention import get_attention_context

from . import small_gemm
from .rope_kv import _fused_forward, _paged_key_value, rope_and_write_cache
from .split_attention import RoundTables, SplitAttentionMetadata, split_forward

ENV = "PLM_NANO_BATCH"
MIN_REQUESTS = 64
# Narrow rounds need more requests: k=3 (12 rows a request) at 64 requests lost 0.9% (19.65 against 19.47 ms) and broke even at 96, while 111 gained 2.3%.
MIN_ROWS = 1024
# Measured at 16k context; at short context the step is GEMM bound and the round path differs.
MIN_MODEL_LEN = 8192


@dataclass
class NanoBatch:
    rows: slice
    metadata: SplitAttentionMetadata


def nano_batches(model: torch.nn.Module, num_tokens: int) -> list[NanoBatch] | None:
    """The step's two halves, or ``None`` where the step runs as one batch."""
    choice = os.environ.get(ENV, "1")
    if choice == "0" or not all(type(layer.self_attn).forward is _fused_forward for layer in model.layers):
        return None
    metadata = _step_metadata()
    if metadata is None or not metadata.under_graph or metadata.fused_splits or not metadata.prefix_on_fa4 or metadata.num_reqs < 2:
        return None
    if choice != "force" and (metadata.num_reqs < MIN_REQUESTS or num_tokens < MIN_ROWS or metadata.max_model_len < MIN_MODEL_LEN):
        return None
    width = num_tokens // metadata.num_reqs
    if num_tokens != metadata.num_reqs * metadata.max_query_len:  # the half boundary assumes every request has the same rows
        return None
    first_half = metadata.num_reqs // 2
    return [_half(metadata, 0, first_half, 0, first_half * width), _half(metadata, first_half, metadata.num_reqs, first_half * width, num_tokens)]


def _step_metadata() -> SplitAttentionMetadata | None:
    attn_metadata = get_forward_context().attn_metadata
    if not isinstance(attn_metadata, dict) or not attn_metadata:
        return None
    distinct = {id(metadata): metadata for metadata in attn_metadata.values()}
    if len(distinct) != 1:
        return None
    metadata = next(iter(distinct.values()))
    return metadata if isinstance(metadata, SplitAttentionMetadata) else None


def _half(metadata: SplitAttentionMetadata, first_request: int, end_request: int, first_row: int, end_row: int) -> NanoBatch:
    requests = slice(first_request, end_request)
    query_start_loc = metadata.query_start_loc[first_request : end_request + 1]
    tables = metadata.tables
    half_metadata = dataclasses.replace(
        metadata, num_actual_tokens=end_row - first_row, num_reqs=end_request - first_request, query_start_loc=query_start_loc - query_start_loc[:1],
        seq_lens=metadata.seq_lens[requests], prefix_lens=metadata.prefix_lens[requests], block_table=metadata.block_table[requests],
        tables=RoundTables(tables.is_round[requests], tables.depth[requests], tables.own_start[requests]), lengths={}, schedules={}, nano_half=True,
    )
    return NanoBatch(slice(first_row, end_row), half_metadata)


@functools.cache
def _side_stream(device: torch.device) -> torch.cuda.Stream:
    return torch.cuda.Stream(device)


def forward(model: torch.nn.Module, positions: torch.Tensor, inputs_embeds: torch.Tensor, halves: list[NanoBatch]) -> torch.Tensor:
    """``LlamaModel.forward`` for the two halves, half 0 on the current stream and half 1 on a side stream."""
    out = torch.empty_like(inputs_embeds)
    streams = (torch.cuda.current_stream(), _side_stream(inputs_embeds.device))
    streams[1].wait_stream(streams[0])
    states = [_HalfState(half, positions[half.rows], inputs_embeds[half.rows]) for half in halves]
    for index, layer in enumerate(model.layers):
        for state, stream in zip(states, streams):
            with torch.cuda.stream(stream):
                if index:
                    state.leave_layer(model.layers[index - 1])
                state.enter_layer(layer)
                state.attend(layer)
    for state, stream in zip(states, streams):
        with torch.cuda.stream(stream):
            state.leave_layer(model.layers[-1])
            add_rms_norm(state.hidden, state.residual, model.norm, out=out[state.half.rows])
    streams[0].wait_stream(streams[1])
    return out


class _HalfState:
    def __init__(self, half: NanoBatch, positions: torch.Tensor, inputs_embeds: torch.Tensor) -> None:
        self.half, self.positions = half, positions
        self.hidden: torch.Tensor = inputs_embeds
        self.residual: torch.Tensor | None = None
        self.attention_out: torch.Tensor | None = None

    def enter_layer(self, layer: torch.nn.Module) -> None:
        """The layer's norm, qkv projection, rotary embedding and KV write."""
        self.hidden, self.residual = add_rms_norm(self.hidden, self.residual, layer.input_layernorm)
        attention = layer.self_attn
        qkv = small_gemm.linear(self.hidden, attention.qkv_proj)
        _, attention_layer, kv_cache, slot_mapping = get_attention_context(attention.attn.layer_name)
        key_cache, value_cache = _paged_key_value(kv_cache, attention_layer.impl.head_size)
        self.query, self.key = rope_and_write_cache(qkv, self.positions, attention.rotary_emb.cos_sin_cache, key_cache, value_cache, slot_mapping[self.half.rows],
                                                    attention_layer.impl.num_heads, attention_layer.impl.num_kv_heads, attention_layer.impl.head_size)
        self.value = qkv[:, attention.q_size + attention.kv_size :]
        self.kv_cache = kv_cache

    def attend(self, layer: torch.nn.Module) -> None:
        attention_layer = layer.self_attn.attn
        impl = attention_layer.impl
        heads, kv_heads, head_size = impl.num_heads, impl.num_kv_heads, impl.head_size
        output = torch.empty(self.query.shape[0], heads * head_size, dtype=self.query.dtype, device=self.query.device)
        split_forward(impl, self.query.view(-1, heads, head_size), self.key.view(-1, kv_heads, head_size), self.value.view(-1, kv_heads, head_size), self.kv_cache,
                      self.half.metadata, output.view(-1, heads, head_size))
        self.attention_out = output

    def leave_layer(self, layer: torch.nn.Module) -> None:
        hidden = small_gemm.linear(self.attention_out, layer.self_attn.o_proj)
        hidden, self.residual = add_rms_norm(hidden, self.residual, layer.post_attention_layernorm)
        self.hidden = layer.mlp(hidden)


@triton.jit
def _add_rms_norm_kernel(x_ptr, residual_ptr, weight_ptr, out_ptr, residual_out_ptr, x_stride, residual_stride, out_stride, residual_out_stride, epsilon,
                         HIDDEN: tl.constexpr, HIDDEN_PADDED: tl.constexpr, HAS_RESIDUAL: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    columns = tl.arange(0, HIDDEN_PADDED)
    inside = columns < HIDDEN  # hidden sizes need not be powers of two (plm-3b: 3072)
    x = tl.load(x_ptr + row * x_stride + columns, mask=inside, other=0.0).to(tl.float32)
    if HAS_RESIDUAL:
        x = x + tl.load(residual_ptr + row * residual_stride + columns, mask=inside, other=0.0).to(tl.float32)
        tl.store(residual_out_ptr + row * residual_out_stride + columns, x.to(residual_out_ptr.dtype.element_ty), mask=inside)
    variance = tl.sum(x * x, axis=0) / HIDDEN
    # vLLM's native order: normalize in fp32, round to the weight's dtype, then scale by the weight.
    normed = (x * tl.math.rsqrt(variance + epsilon)).to(out_ptr.dtype.element_ty).to(tl.float32)
    weight = tl.load(weight_ptr + columns, mask=inside, other=0.0).to(tl.float32)
    tl.store(out_ptr + row * out_stride + columns, (normed * weight).to(out_ptr.dtype.element_ty), mask=inside)


def add_rms_norm(x: torch.Tensor, residual: torch.Tensor | None, norm: torch.nn.Module, out: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """vLLM's ``RMSNorm(x, residual)``: ``(norm(x + residual), x + residual)``, or ``(norm(x), x)`` without a residual."""
    rows, hidden = x.shape
    out = torch.empty_like(x) if out is None else out
    residual_out = x if residual is None else torch.empty_like(x)
    source = x if residual is None else residual
    if rows:
        _add_rms_norm_kernel[(rows,)](x, source, norm.weight, out, residual_out, x.stride(0), source.stride(0), out.stride(0), residual_out.stride(0),
                                      norm.variance_epsilon, HIDDEN=hidden, HIDDEN_PADDED=triton.next_power_of_2(hidden), HAS_RESIDUAL=residual is not None, num_warps=8)
    return out, residual_out
