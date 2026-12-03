"""Checks the fused rope + KV write against a torch reference for a model's head counts (powers of two or not)."""

import sys

import torch

sys.path.insert(0, ".")
from plm_batch_bench.rope_kv import rope_and_write_cache


def reference_rotate(x: torch.Tensor, positions: torch.Tensor, cos_sin_cache: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    cos, sin = cos_sin_cache[positions].float().chunk(2, dim=-1)
    cos, sin = cos[:, None, :], sin[:, None, :]
    low, high = x[..., :half].float(), x[..., half:].float()
    return torch.cat([low * cos - high * sin, high * cos + low * sin], dim=-1).to(x.dtype)


def check(num_heads: int, num_kv_heads: int, head_size: int = 64, rows: int = 37, block_size: int = 16, blocks: int = 8) -> None:
    torch.manual_seed(0)
    qkv = torch.randn(rows, (num_heads + 2 * num_kv_heads) * head_size, dtype=torch.bfloat16, device="cuda")
    positions = torch.randint(0, 4096, (rows,), device="cuda")
    cos_sin_cache = torch.randn(4096, head_size, dtype=torch.bfloat16, device="cuda")
    key_cache = torch.zeros(blocks, block_size, num_kv_heads, head_size, dtype=torch.bfloat16, device="cuda")
    value_cache = torch.zeros_like(key_cache)
    slots = torch.randperm(blocks * block_size, device="cuda")[: rows - 5]
    slots[3] = -1
    query, key = rope_and_write_cache(qkv, positions, cos_sin_cache, key_cache, value_cache, slots, num_heads, num_kv_heads, head_size)
    q_in, k_in, v_in = qkv.split([num_heads * head_size, num_kv_heads * head_size, num_kv_heads * head_size], dim=-1)
    query_ref = reference_rotate(q_in.view(rows, num_heads, head_size), positions, cos_sin_cache).view(rows, -1)
    key_ref = reference_rotate(k_in.view(rows, num_kv_heads, head_size), positions, cos_sin_cache)
    key_cache_ref, value_cache_ref = torch.zeros_like(key_cache), torch.zeros_like(value_cache)
    written = slots >= 0
    rows_written = torch.arange(slots.shape[0], device="cuda")[written]
    key_cache_ref.view(-1, num_kv_heads, head_size)[slots[written]] = key_ref[rows_written]
    value_cache_ref.view(-1, num_kv_heads, head_size)[slots[written]] = v_in.view(rows, num_kv_heads, head_size)[rows_written]
    errors = {name: (a.float() - b.float()).abs().max().item() for name, a, b in [
        ("query", query, query_ref), ("key", key, key_ref.view(rows, -1)), ("key_cache", key_cache, key_cache_ref), ("value_cache", value_cache, value_cache_ref)]}
    print(f"heads {num_heads}/{num_kv_heads}: max abs error {errors}")
    assert max(errors.values()) <= 1e-2, errors


if __name__ == "__main__":
    check(32, 8)
    check(48, 12)
    print("rope_kv check passed")
