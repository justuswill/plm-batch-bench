"""The rotary embedding and the paged KV write of a layer in one Triton kernel.

vLLM rotates the queries and keys in one kernel, then ``reshape_and_cache_flash`` reads the keys and values
back and scatters them into the paged cache: at a 16k-row step that is about 150 us a layer, the KV write
alone running at a tenth of the memory bandwidth. The rotated keys are only ever read back from the cache,
so one kernel can rotate the queries into a new tensor and write the rotated keys and the values straight
into their cache slots. The rotated keys also go to a small tensor of their own: the split attention reads a
step's own keys from there rather than through the page table. The rotation is the same fp32 arithmetic in the same order as the native rope
inductor compiles, so the queries and the cache are bit-identical to vLLM's.

The fused op sits inside the compiled pieces, where vLLM's own KV write is a splitting op that runs eagerly
between them; the slot mapping it reads is the runner's persistent buffer, so graph replays see each step's.
"""

from typing import Any

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding
from vllm.utils.torch_utils import LayerNameType, _encode_layer_name, _resolve_layer_name, direct_register_custom_op

from . import small_gemm
from .pdl import use_pdl


@triton.jit
def _rotate(x_low, x_high, cos, sin):
    x_low = x_low.to(tl.float32)
    x_high = x_high.to(tl.float32)
    return x_low * cos - x_high * sin, x_high * cos + x_low * sin


@triton.jit
def _rope_kv_kernel(qkv_ptr, positions_ptr, cos_sin_ptr, query_ptr, key_ptr, key_cache_ptr, value_cache_ptr, slot_ptr, num_slots, qkv_row_stride, block_size,
                    key_block_stride, key_slot_stride, key_head_stride, value_block_stride, value_slot_stride, value_head_stride,
                    NUM_HEADS: tl.constexpr, NUM_KV_HEADS: tl.constexpr, NUM_HEADS_PADDED: tl.constexpr, NUM_KV_HEADS_PADDED: tl.constexpr, HEAD_SIZE: tl.constexpr,
                    PDL: tl.constexpr):
    if PDL:
        # Before the wait: a kernel that waits on this one waits for its completion, which follows this wait, so the attention
        # kernel can start prefetching its prefix pages while the qkv projection finishes.
        gdc_launch_dependents()
        gdc_wait()
    HALF: tl.constexpr = HEAD_SIZE // 2
    row = tl.program_id(0).to(tl.int64)
    position = tl.load(positions_ptr + row)
    half = tl.arange(0, HALF)[None, :]
    cos = tl.load(cos_sin_ptr + position * HEAD_SIZE + half).to(tl.float32)
    sin = tl.load(cos_sin_ptr + position * HEAD_SIZE + HALF + half).to(tl.float32)

    # Head counts need not be powers of two (the 3B has 48 query and 12 KV heads): pad the range and mask.
    query_head = tl.arange(0, NUM_HEADS_PADDED)[:, None]
    query_mask = (query_head < NUM_HEADS) & (half < HALF)
    query_offsets = query_head * HEAD_SIZE + half
    query_in = qkv_ptr + row * qkv_row_stride + query_offsets
    query_low, query_high = _rotate(tl.load(query_in, mask=query_mask), tl.load(query_in + HALF, mask=query_mask), cos, sin)
    query_out = query_ptr + row * (NUM_HEADS * HEAD_SIZE) + query_offsets
    tl.store(query_out, query_low.to(query_ptr.dtype.element_ty), mask=query_mask)
    tl.store(query_out + HALF, query_high.to(query_ptr.dtype.element_ty), mask=query_mask)

    kv_head = tl.arange(0, NUM_KV_HEADS_PADDED)[:, None]
    kv_mask = (kv_head < NUM_KV_HEADS) & (half < HALF)
    key_in = qkv_ptr + row * qkv_row_stride + NUM_HEADS * HEAD_SIZE + kv_head * HEAD_SIZE + half
    key_low, key_high = _rotate(tl.load(key_in, mask=kv_mask), tl.load(key_in + HALF, mask=kv_mask), cos, sin)
    key_rotated = key_ptr + row * (NUM_KV_HEADS * HEAD_SIZE) + kv_head * HEAD_SIZE + half
    tl.store(key_rotated, key_low.to(key_ptr.dtype.element_ty), mask=kv_mask)
    tl.store(key_rotated + HALF, key_high.to(key_ptr.dtype.element_ty), mask=kv_mask)
    if row >= num_slots:
        return
    slot = tl.load(slot_ptr + row)
    if slot < 0:
        return
    block, offset = slot // block_size, slot % block_size
    key_out = key_cache_ptr + block * key_block_stride + offset * key_slot_stride + kv_head * key_head_stride + half
    tl.store(key_out, key_low.to(key_cache_ptr.dtype.element_ty), mask=kv_mask)
    tl.store(key_out + HALF, key_high.to(key_cache_ptr.dtype.element_ty), mask=kv_mask)

    dim = tl.arange(0, HEAD_SIZE)[None, :]
    value_mask = (kv_head < NUM_KV_HEADS) & (dim < HEAD_SIZE)
    value = tl.load(qkv_ptr + row * qkv_row_stride + (NUM_HEADS + NUM_KV_HEADS) * HEAD_SIZE + kv_head * HEAD_SIZE + dim, mask=value_mask)
    tl.store(value_cache_ptr + block * value_block_stride + offset * value_slot_stride + kv_head * value_head_stride + dim, value, mask=value_mask)


def rope_and_write_cache(qkv: torch.Tensor, positions: torch.Tensor, cos_sin_cache: torch.Tensor, key_cache: torch.Tensor, value_cache: torch.Tensor,
                         slot_mapping: torch.Tensor, num_heads: int, num_kv_heads: int, head_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The rotated queries ``[rows, num_heads * head_size]`` and keys ``[rows, num_kv_heads * head_size]``; rotated keys and the
    values also go to ``key_cache``/``value_cache`` (``[blocks, block_size, kv_heads, head_size]`` views, any strides) at
    ``slot_mapping``. Rows past the mapping's end and negative slots are padding: rotated, not written."""
    rows = qkv.shape[0]
    query = torch.empty(rows, num_heads * head_size, dtype=qkv.dtype, device=qkv.device)
    key = torch.empty(rows, num_kv_heads * head_size, dtype=qkv.dtype, device=qkv.device)
    if rows:
        _rope_kv_kernel[(rows,)](
            qkv, positions, cos_sin_cache, query, key, key_cache, value_cache, slot_mapping, slot_mapping.shape[0], qkv.stride(0), key_cache.shape[1],
            *key_cache.stride()[:3], *value_cache.stride()[:3],
            NUM_HEADS=num_heads, NUM_KV_HEADS=num_kv_heads, NUM_HEADS_PADDED=triton.next_power_of_2(num_heads),
            NUM_KV_HEADS_PADDED=triton.next_power_of_2(num_kv_heads), HEAD_SIZE=head_size, PDL=use_pdl(rows), num_warps=4, launch_pdl=use_pdl(rows),
        )
    return query, key


def _paged_key_value(kv_cache: torch.Tensor, head_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``[blocks, block_size, kv_heads, head_size]`` key and value views of a layer's cache, as its backend writes them."""
    if kv_cache.dim() == 5:
        return kv_cache.unbind(0)  # FlashAttention: [2, blocks, block_size, heads, hs]
    return kv_cache.transpose(1, 2).split(head_size, dim=-1)  # FlexAttention: [blocks, heads, block_size, 2 * hs] with keys then values


def _rope_and_cache(qkv: torch.Tensor, positions: torch.Tensor, cos_sin_cache: torch.Tensor, query_size: int, key_size: int,
                    layer_name: LayerNameType) -> tuple[torch.Tensor, torch.Tensor]:
    _, layer, kv_cache, slot_mapping = get_attention_context(_resolve_layer_name(layer_name))
    impl = layer.impl
    if slot_mapping is None or kv_cache.numel() == 0:
        slot_mapping, kv_cache = positions[:0], torch.empty(1, 1, 1, 2 * impl.head_size, dtype=qkv.dtype, device=qkv.device)
    key_cache, value_cache = _paged_key_value(kv_cache, impl.head_size)
    return rope_and_write_cache(qkv, positions, cos_sin_cache, key_cache, value_cache, slot_mapping, impl.num_heads, impl.num_kv_heads, impl.head_size)


def _rope_and_cache_fake(qkv: torch.Tensor, positions: torch.Tensor, cos_sin_cache: torch.Tensor, query_size: int, key_size: int,
                         layer_name: LayerNameType) -> tuple[torch.Tensor, torch.Tensor]:
    return qkv.new_empty(qkv.shape[0], query_size), qkv.new_empty(qkv.shape[0], key_size)


def _attend(attention: Any, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """``Attention.forward`` without its KV write, which the fused kernel has done."""
    output = torch.empty(query.shape[0], attention.num_heads * attention.head_size_v, dtype=query.dtype, device=query.device)
    torch.ops.vllm.unified_attention_with_output(
        query.view(-1, attention.num_heads, attention.head_size), key.view(-1, attention.num_kv_heads, attention.head_size),
        value.view(-1, attention.num_kv_heads, attention.head_size_v), output.view(-1, attention.num_heads, attention.head_size_v),
        _encode_layer_name(attention.layer_name),
    )
    return output


def _fused_forward(self: Any, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
    qkv = small_gemm.linear(hidden_states, self.qkv_proj)
    value = qkv[:, self.q_size + self.kv_size :]
    query, key = torch.ops.vllm.plm_rope_and_cache(qkv, positions, self.rotary_emb.cos_sin_cache, self.q_size, self.kv_size, _encode_layer_name(self.attn.layer_name))
    return small_gemm.linear(_attend(self.attn, query, key, value), self.o_proj)


def _fusable(attention: Any, dtype: torch.dtype) -> bool:
    rope, layer = attention.rotary_emb, attention.attn
    plain_rope = type(rope) is RotaryEmbedding and rope.is_neox_style and rope.rotary_dim == rope.head_size and rope.cos_sin_cache.dtype == dtype
    plain_cache = layer.kv_cache_dtype == "auto" and layer.kv_sharing_target_layer_name is None and not layer.calculate_kv_scales
    return plain_rope and plain_cache and not layer.attn_backend.forward_includes_kv_cache_update


_FUSED_CLASSES: dict[type, type] = {}


def fuse_rope_and_kv_write(decoder: torch.nn.Module, dtype: torch.dtype) -> None:
    """Swap each eligible Llama attention's forward for the fused rope + KV write; any other layer keeps vLLM's path."""
    if not hasattr(torch.ops.vllm, "plm_rope_and_cache"):
        direct_register_custom_op(op_name="plm_rope_and_cache", op_func=_rope_and_cache, fake_impl=_rope_and_cache_fake, mutates_args=[])
    small_gemm.register()
    for layer in decoder.layers:
        attention = layer.self_attn
        if _fusable(attention, dtype):
            base = type(attention)
            attention.__class__ = _FUSED_CLASSES.setdefault(base, type(f"FusedRopeKV{base.__name__}", (base,), {"forward": _fused_forward}))
