"""Component check of the split attention: FlashAttention 3 prefix + round kernel against an fp32 reference, and its GPU time per layer.

    python scripts/check_split_attention.py --users 4 --context 16384
    python scripts/check_split_attention.py --users 4 --context 300 --causal-chunk 512    # one request prefilling a chunk
    python scripts/check_split_attention.py --users 64 --context 1024 --pack-gqa 1 --page 128

Builds a paged KV cache in the FlexAttention backend's layout, random queries and keys, each user in a full k x k
round (the ``round.Layout`` of a chained round) at a random page placement, and compares the layer output with
dense fp32 attention under the same mask. Times are GPU times from CUDA graph replays, so host launch cost is
left out; ``host us`` is the Python time to issue one layer's calls.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from plm_batch_bench.attention_check import dense_reference  # noqa: E402
from plm_batch_bench.mask import BatchedRoundMask  # noqa: E402
from plm_batch_bench.round import build_layout  # noqa: E402
from plm_batch_bench.round_attention import round_attention  # noqa: E402

HEADS, KV_HEADS, HEAD_DIM = 32, 8, 64


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--users", type=int, default=4)
    parser.add_argument("--context", type=int, default=16384, help="confirmed tokens before each user's round")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--page", type=int, default=64, help="KV block size")
    parser.add_argument("--causal-chunk", type=int, default=0, help="add one request prefilling this many tokens causally")
    parser.add_argument("--first-round", action="store_true", help="users in their first round (one verify row) instead of a chained one")
    parser.add_argument("--block-rows", type=int, default=16)
    parser.add_argument("--block-keys", type=int, default=16)
    parser.add_argument("--pack-gqa", type=int, choices=(-1, 0, 1), default=-1, help="FlashAttention 3's pack_gqa: -1 its heuristic")
    parser.add_argument("--num-splits", type=int, default=0)
    parser.add_argument("--wrapper", action="store_true", help="call FlashAttention through vLLM's flash_attn_varlen_func, as the engine does")
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--skip-reference", action="store_true")
    return parser.parse_args()


def build_batch(args: argparse.Namespace, device: torch.device) -> dict:
    width = args.k * args.k + args.k
    layout = build_layout(1, [width - 1], device) if args.first_round else build_layout(args.k, [args.k] * args.k, device)
    query_lens = [width] * args.users + ([args.causal_chunk] if args.causal_chunk else [])
    prefix_lens = [args.context] * args.users + ([args.context] if args.causal_chunk else [])
    num_reqs = len(query_lens)
    pages_per_req = [-(-(p + q) // args.page) for p, q in zip(prefix_lens, query_lens)]
    num_pages = sum(pages_per_req) + 8
    generator = torch.Generator(device="cpu").manual_seed(0)
    order = (torch.randperm(num_pages - 1, generator=generator) + 1).tolist()
    block_table = torch.zeros(num_reqs, max(pages_per_req) + 4, dtype=torch.int32)
    cursor = 0
    for request, count in enumerate(pages_per_req):
        block_table[request, :count] = torch.tensor(order[cursor : cursor + count], dtype=torch.int32)
        cursor += count
    # Logical shape (pages, kv heads, page, 2 * head_dim), stored as (pages, page, kv heads, 2 * head_dim), as the FlexAttention backend allocates it.
    kv_cache = torch.randn(num_pages, args.page, KV_HEADS, 2 * HEAD_DIM, device=device, dtype=torch.float16).transpose(1, 2)
    num_tokens = sum(query_lens)
    qkv = torch.randn(num_tokens, (HEADS + 2 * KV_HEADS) * HEAD_DIM, device=device, dtype=torch.float16)
    query = qkv[:, : HEADS * HEAD_DIM].view(num_tokens, HEADS, HEAD_DIM)
    key = qkv[:, HEADS * HEAD_DIM : (HEADS + KV_HEADS) * HEAD_DIM].view(num_tokens, KV_HEADS, HEAD_DIM)
    value = qkv[:, (HEADS + KV_HEADS) * HEAD_DIM :].view(num_tokens, KV_HEADS, HEAD_DIM)
    query_start = [0]
    for length in query_lens:
        query_start.append(query_start[-1] + length)
    write_step_keys(kv_cache, block_table.to(device), query_start, prefix_lens, key, value)
    mask = BatchedRoundMask(num_reqs, width, device, offset=torch.tensor(prefix_lens, dtype=torch.int64, device=device))
    layout_ids = np.array([1 if args.first_round else args.k] * args.users + [0] * (num_reqs - args.users), dtype=np.int64)
    mask.set_rows(layout_ids, {int(layout_ids[0]): layout})
    mask.is_round.copy_(torch.from_numpy(layout_ids != 0))
    return {"query": query, "key": key, "value": value, "kv_cache": kv_cache, "block_table": block_table.to(device),
            "query_start": torch.tensor(query_start, dtype=torch.int32, device=device), "query_start_host": query_start,
            "prefix_lens": torch.tensor(prefix_lens, dtype=torch.int32, device=device), "prefix_host": prefix_lens, "mask": mask,
            "num_reqs": num_reqs, "max_query_len": max(query_lens), "num_tokens": num_tokens, "page": args.page}


def write_step_keys(kv_cache: torch.Tensor, block_table: torch.Tensor, query_start: list[int], prefix_lens: list[int], key: torch.Tensor, value: torch.Tensor) -> None:
    cache = kv_cache.transpose(1, 2)
    page = cache.shape[1]
    for request, prefix in enumerate(prefix_lens):
        start, end = query_start[request], query_start[request + 1]
        positions = torch.arange(prefix, prefix + end - start, device=key.device)
        pages, slots = block_table[request, positions // page].long(), positions % page
        cache[pages, slots, :, :HEAD_DIM] = key[start:end]
        cache[pages, slots, :, HEAD_DIM:] = value[start:end]


class PrefixAttention:
    """FlashAttention 3 over each request's prefix, with its schedule made once as the engine does per step."""

    def __init__(self, batch: dict, scale: float, pack_gqa: bool | None, num_splits: int, wrapper: bool) -> None:
        from vllm.vllm_flash_attn.flash_attn_interface import get_scheduler_metadata

        self.batch, self.scale, self.pack_gqa, self.num_splits, self.wrapper = batch, scale, pack_gqa, num_splits, wrapper
        self.max_seqlen_k = max(batch["prefix_host"]) + batch["max_query_len"]
        self.key_cache, self.value_cache = batch["kv_cache"].transpose(1, 2).split(HEAD_DIM, dim=-1)
        self.schedule = get_scheduler_metadata(batch_size=batch["num_reqs"], max_seqlen_q=batch["max_query_len"], max_seqlen_k=self.max_seqlen_k, num_heads_q=HEADS,
                                               num_heads_kv=KV_HEADS, headdim=HEAD_DIM, cache_seqlens=batch["prefix_lens"], qkv_dtype=torch.float16,
                                               cu_seqlens_q=batch["query_start"], page_size=batch["page"], causal=False, num_splits=num_splits, pack_gqa=pack_gqa)

    def __call__(self) -> tuple[torch.Tensor, torch.Tensor]:
        batch = self.batch
        if self.wrapper:
            from vllm.vllm_flash_attn import flash_attn_varlen_func

            return flash_attn_varlen_func(q=batch["query"], k=self.key_cache, v=self.value_cache, max_seqlen_q=batch["max_query_len"], cu_seqlens_q=batch["query_start"],
                                          max_seqlen_k=self.max_seqlen_k, seqused_k=batch["prefix_lens"], softmax_scale=self.scale, causal=False,
                                          block_table=batch["block_table"], return_softmax_lse=True, scheduler_metadata=self.schedule, num_splits=self.num_splits, fa_version=3)
        out, lse, _, _ = torch.ops._vllm_fa3_C.fwd(
            batch["query"], self.key_cache, self.value_cache, None, None, None, None, batch["query_start"], None, None, None, batch["prefix_lens"],
            batch["max_query_len"], self.max_seqlen_k, batch["block_table"], None, None, None, None, None, None, None, None, self.scale, False, -1, -1,
            0.0, True, self.schedule, self.num_splits, self.pack_gqa, 0, None, 1, 0, None,
        )
        return out, lse


def step_attention(batch: dict, prefix: tuple[torch.Tensor, torch.Tensor], out: torch.Tensor, scale: float, block_rows: int, block_keys: int) -> torch.Tensor:
    mask = batch["mask"]
    round_attention(batch["query"], batch["key"], batch["value"], prefix[0], prefix[1], out, batch["query_start"], batch["prefix_lens"],
                    mask.is_round, mask.depth, mask.own_start, batch["num_reqs"], batch["max_query_len"], scale, block_rows, block_keys)
    return out


def gpu_ms(function, iters: int) -> float:
    """GPU time per call from a CUDA graph of ``iters`` calls: no launch gaps between them."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            function()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(iters):
            function()
    graph.replay()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    for _ in range(5):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / (5 * iters)


def host_us(function, iters: int) -> float:
    torch.cuda.synchronize()
    started = time.perf_counter()
    for _ in range(iters):
        function()
    elapsed = time.perf_counter() - started
    torch.cuda.synchronize()
    return 1e6 * elapsed / iters


def warm_up_on_another_batch(args: argparse.Namespace, scale: float) -> None:
    """Compile the round kernel on a batch of another token count, so the checked call runs the cached launch with a new log-sum-exp stride."""
    other = build_batch(argparse.Namespace(**{**vars(args), "users": args.users + 1}), torch.device("cuda"))
    other_out = torch.empty(other["num_tokens"], HEADS, HEAD_DIM, device="cuda", dtype=torch.float16)
    step_attention(other, PrefixAttention(other, scale, None, 0, False)(), other_out, scale, args.block_rows, args.block_keys)


def main() -> None:
    args = parse_args()
    device = torch.device("cuda")
    batch = build_batch(args, device)
    scale = HEAD_DIM ** -0.5
    prefix = PrefixAttention(batch, scale, None if args.pack_gqa < 0 else bool(args.pack_gqa), args.num_splits, args.wrapper)
    out = torch.empty(batch["num_tokens"], HEADS, HEAD_DIM, device=device, dtype=torch.float16)

    def layer() -> torch.Tensor:
        return step_attention(batch, prefix(), out, scale, args.block_rows, args.block_keys)

    label = f"users {args.users} context {args.context} chunk {args.causal_chunk} page {args.page}"
    if not args.skip_reference:
        warm_up_on_another_batch(args, scale)
        layer()
        expected = dense_reference(batch["query"], batch["kv_cache"].transpose(1, 2), batch["block_table"], batch["query_start_host"], batch["prefix_host"],
                                   batch["mask"].view, scale)
        error = (out.float() - expected).abs()
        print(f"{label}: max abs error {error.max().item():.2e} (mean {error.mean().item():.2e}), "
              f"fp16 rounding of the reference {(expected.half().float() - expected).abs().max().item():.2e}, output scale {expected.abs().max().item():.2f}")
    prefix_out = prefix()
    prefix_ms, step_ms = gpu_ms(prefix, args.iters), gpu_ms(lambda: step_attention(batch, prefix_out, out, scale, args.block_rows, args.block_keys), args.iters)
    flops = 4 * HEADS * HEAD_DIM * sum(length * (batch["query_start_host"][r + 1] - batch["query_start_host"][r]) for r, length in enumerate(batch["prefix_host"]))
    print(f"{label} pack_gqa {args.pack_gqa} splits {args.num_splits} rows {args.block_rows} keys {args.block_keys}: GPU {1e3 * (prefix_ms + step_ms):.1f} us/layer "
          f"(FlashAttention {1e3 * prefix_ms:.1f} us = {flops / prefix_ms / 1e9:.0f} TFLOP/s, round kernel {1e3 * step_ms:.1f} us), host {host_us(layer, args.iters):.1f} us/layer "
          f"(FlashAttention {host_us(prefix, args.iters):.1f}, round kernel {host_us(lambda: step_attention(batch, prefix_out, out, scale, args.block_rows, args.block_keys), args.iters):.1f}), "
          f"{24 * (prefix_ms + step_ms):.2f} ms GPU per 24-layer step")


if __name__ == "__main__":
    main()
