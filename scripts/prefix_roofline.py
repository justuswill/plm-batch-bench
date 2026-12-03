"""Roofline of the long-context prefix attention: achieved KV TB/s and TFLOP/s of each kernel configuration, beside the KV-read floor and AR's decode.

    python scripts/prefix_roofline.py --cells 5:16:16384 5:4:65536 3:64:16384 --configs ar fa3 128x128 64x128 round

A cell is ``k:users:context``. Every call reads its own copy of the KV (enough copies to exceed L2 several times over, as 24 layers do), and
times are CUDA-graph replays. A config is ``fa3``, ``ar`` (FlashAttention 3's decode of one row per user over the same keys, as AR runs it),
``round`` (the round kernel and the merge alone), ``copy`` (a plain read of the same bytes), or FlashAttention 4 as
``[o]<tile_m>x<tile_n>[x<splits>]`` (splits default to the engine's choice; ``o`` runs ``fa4_offset``'s max-free softmax).
"""

from __future__ import annotations

import argparse
import contextlib
import os
import re
import statistics
import sys
from pathlib import Path
from typing import Callable, Iterator

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from check_split_attention import HEAD_DIM, HEADS, KV_HEADS, gpu_ms  # noqa: E402

from plm_batch_bench import fa4_offset, fa4_prefix  # noqa: E402
from plm_batch_bench.decode_splits import decode_sm_margin  # noqa: E402
from plm_batch_bench.round_attention import round_attention  # noqa: E402
from plm_batch_bench.mask import BatchedRoundMask  # noqa: E402
from plm_batch_bench.round import build_layout  # noqa: E402
from plm_batch_bench.split_attention import _num_sms, fa4_splits  # noqa: E402

KV_BYTES_PER_TOKEN = KV_HEADS * HEAD_DIM * 2 * 2
_NUM_SMS = 132
L2_COVER_BYTES = 1 << 30


def build_cell(k: int, users: int, context: int, page: int, device: torch.device, kv_layout: str = "nhd") -> dict:
    width = k * k + k
    pages_per_user = -(-(context + width) // page)
    copies = max(1, min(24, -(-L2_COVER_BYTES // (users * context * KV_BYTES_PER_TOKEN))))
    num_pages = copies * users * pages_per_user + 1
    order = torch.randperm(num_pages - 1, device=device).to(torch.int32) + 1
    block_tables = order.view(copies, users, pages_per_user)
    if kv_layout == "hnd":
        kv_cache = torch.randn(num_pages, KV_HEADS, page, 2 * HEAD_DIM, device=device, dtype=torch.float16)
    else:
        kv_cache = torch.randn(num_pages, page, KV_HEADS, 2 * HEAD_DIM, device=device, dtype=torch.float16).transpose(1, 2)
    num_tokens = users * width
    qkv = torch.randn(num_tokens, (HEADS + 2 * KV_HEADS) * HEAD_DIM, device=device, dtype=torch.float16)
    layout = build_layout(k, [k] * k, device)
    offsets = torch.full((users,), context, dtype=torch.int64, device=device)
    mask = BatchedRoundMask(users, width, device, offset=offsets)
    import numpy as np

    layout_ids = np.full(users, k, dtype=np.int64)
    mask.set_rows(layout_ids, {k: layout})
    mask.is_round.fill_(True)
    return {"k": k, "users": users, "context": context, "width": width, "copies": copies, "kv_cache": kv_cache, "block_tables": block_tables,
            "query": qkv[:, : HEADS * HEAD_DIM].view(num_tokens, HEADS, HEAD_DIM),
            "key": qkv[:, HEADS * HEAD_DIM : (HEADS + KV_HEADS) * HEAD_DIM].view(num_tokens, KV_HEADS, HEAD_DIM),
            "value": qkv[:, (HEADS + KV_HEADS) * HEAD_DIM :].view(num_tokens, KV_HEADS, HEAD_DIM),
            "query_start": torch.arange(0, num_tokens + 1, width, dtype=torch.int32, device=device),
            "prefix_lens": torch.full((users,), context, dtype=torch.int32, device=device), "mask": mask, "num_tokens": num_tokens}


def cache_views(cell: dict) -> tuple[torch.Tensor, torch.Tensor]:
    return cell["kv_cache"].transpose(1, 2).split(HEAD_DIM, dim=-1)


@contextlib.contextmanager
def prefix_softmax(choice: str) -> Iterator[None]:
    previous = os.environ.get(fa4_offset.ENV)
    os.environ[fa4_offset.ENV] = choice
    try:
        yield
    finally:
        if previous is None:
            del os.environ[fa4_offset.ENV]
        else:
            os.environ[fa4_offset.ENV] = previous


def fa4_call(cell: dict, config: str, scale: float) -> Callable[[], None]:
    match = re.fullmatch(r"(o?)(\d+)x(\d+)(?:x(\d+))?", config)
    softmax = "offset" if match[1] else "max"
    tile_m, tile_n = int(match[2]), int(match[3])
    key_cache, value_cache = cache_views(cell)
    max_seqlen_k = cell["context"] + 512
    ctas = cell["users"] * KV_HEADS * -(-cell["width"] * (HEADS // KV_HEADS) // tile_m)
    num_splits = int(match[4]) if match[4] else fa4_splits(ctas, -(-max_seqlen_k // tile_n), _num_sms(key_cache.device))

    def call() -> tuple[torch.Tensor, torch.Tensor]:
        for copy in range(cell["copies"]):
            with prefix_softmax(softmax):
                result = fa4_prefix.forward(cell["query"], key_cache, value_cache, cell["query_start"], cell["prefix_lens"], cell["width"], max_seqlen_k,
                                            cell["block_tables"][copy], scale, (tile_m, tile_n), num_splits, pdl=False)
        return result
    return call


def first_user_error(cell: dict, out: torch.Tensor, scale: float) -> float:
    """Largest |error| of the first user's prefix attention (last copy's pages) against fp32."""
    pages = cell["kv_cache"].transpose(1, 2)[cell["block_tables"][-1][0].long()].reshape(-1, KV_HEADS, 2 * HEAD_DIM)[: cell["context"]].float()
    keys = pages[..., :HEAD_DIM].repeat_interleave(HEADS // KV_HEADS, dim=1)
    values = pages[..., HEAD_DIM:].repeat_interleave(HEADS // KV_HEADS, dim=1)
    query = cell["query"][: cell["width"]].float()
    probs = (torch.einsum("qhd,khd->hqk", query, keys) * scale).softmax(-1)
    reference = torch.einsum("hqk,khd->qhd", probs, values)
    return (out[: cell["width"]].float() - reference).abs().max().item()


def fa3_call(cell: dict, scale: float, decode: bool, sm_margin: int = 0, forward_margin: bool = False) -> Callable[[], None]:
    from vllm.vllm_flash_attn.flash_attn_interface import get_scheduler_metadata

    key_cache, value_cache = cache_views(cell)
    users = cell["users"]
    rows = 1 if decode else cell["width"]
    query = cell["query"][: users * rows]
    query_start = torch.arange(0, users * rows + 1, rows, dtype=torch.int32, device=query.device)
    key_lens = cell["prefix_lens"] + (1 if decode else 0)
    max_seqlen_k = cell["context"] + 512
    num_splits = 32 if decode else 0
    schedule = get_scheduler_metadata(batch_size=users, max_seqlen_q=rows, max_seqlen_k=max_seqlen_k, num_heads_q=HEADS, num_heads_kv=KV_HEADS, headdim=HEAD_DIM,
                                      cache_seqlens=key_lens, qkv_dtype=torch.float16, cu_seqlens_q=query_start, page_size=key_cache.shape[1], causal=decode,
                                      num_splits=num_splits, sm_margin=sm_margin)

    def call() -> None:
        for copy in range(cell["copies"]):
            torch.ops._vllm_fa3_C.fwd(query, key_cache, value_cache, None, None, None, None, query_start, None, None, None, key_lens, rows, max_seqlen_k,
                                      cell["block_tables"][copy], None, None, None, None, None, None, None, None, scale, decode, -1, -1, 0.0, True, schedule,
                                      num_splits, None, sm_margin if forward_margin else 0, None, 1, 0, None)
    return call


def round_call(cell: dict, scale: float) -> Callable[[], None]:
    key_cache, value_cache = cache_views(cell)
    prefix_out, prefix_lse = fa4_prefix.forward(cell["query"], key_cache, value_cache, cell["query_start"], cell["prefix_lens"], cell["width"],
                                                cell["context"] + 512, cell["block_tables"][0], scale, (128, 128), 0, pdl=False)
    out = torch.empty_like(cell["query"])
    mask = cell["mask"]
    return lambda: round_attention(cell["query"], cell["key"], cell["value"], prefix_out, prefix_lse, out, cell["query_start"], cell["prefix_lens"], mask.is_round,
                                   mask.depth, mask.own_start, cell["users"], cell["width"], scale)


def copy_call(cell: dict) -> Callable[[], None]:
    pages = cell["kv_cache"]
    used = cell["users"] * cell["context"] * KV_BYTES_PER_TOKEN * cell["copies"] // 2
    flat = pages.transpose(1, 2).reshape(-1)[:used].view(-1, 4096)
    return lambda: torch.amax(flat, dim=0)


def report(cell: dict, name: str, microseconds: float, rows_per_user: int, error: str) -> None:
    per_call_us = microseconds / cell["copies"]
    kv_bytes = cell["users"] * cell["context"] * KV_BYTES_PER_TOKEN
    flops = 4 * cell["users"] * rows_per_user * HEADS * cell["context"] * HEAD_DIM
    floor_us = kv_bytes / 3.8e6
    print(f"k={cell['k']} users {cell['users']} context {cell['context']} {name:>16}: {per_call_us:8.1f} us  {kv_bytes / per_call_us / 1e6:5.2f} TB/s  "
          f"{flops / per_call_us / 1e6:6.1f} TFLOP/s  floor(3.8TB/s) {floor_us:7.1f} us  x{per_call_us / floor_us:4.2f}{error}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cells", nargs="+", default=["5:16:16384", "5:64:16384", "5:4:65536", "5:16:65536"])
    parser.add_argument("--configs", nargs="+", default=["copy", "ar", "fa3", "128x128", "round"])
    parser.add_argument("--page", type=int, default=128)
    parser.add_argument("--layout", choices=("nhd", "hnd"), default="nhd", help="physical KV layout: page-major (the engine's) or head-major")
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    scale = HEAD_DIM ** -0.5
    device = torch.device("cuda")
    for spec in args.cells:
        k, users, context = (int(part) for part in spec.split(":"))
        cell = build_cell(k, users, context, args.page, device, args.layout)
        calls = {}
        for config in args.configs:
            try:
                calls[config] = build_call(cell, config, scale)
            except Exception as error:  # noqa: BLE001  (a config the kernel cannot build is reported, the sweep goes on)
                print(f"k={k} users {users} context {context} {config}: failed: {type(error).__name__}: {str(error)[:300]}", flush=True)
        # Round-robin repeats: the clock drifts as the GPU heats up to its power cap, so every config sees every phase.
        times: dict[str, list[float]] = {config: [] for config in calls}
        for _ in range(args.repeats):
            for config, (call, rows, factor, error) in calls.items():
                times[config].append(1e3 * gpu_ms(call, args.iters) * factor)
        for config, (call, rows, factor, error) in calls.items():
            report(cell, config, statistics.median(times[config]), rows, error + "  runs " + " ".join(f"{value / cell['copies']:.1f}" for value in times[config]))
        del cell, calls
        torch.cuda.empty_cache()


def build_call(cell: dict, config: str, scale: float) -> tuple[Callable[[], None], int, float, str]:
    if config == "copy":
        return copy_call(cell), 0, 1.0, ""
    if config == "arw":
        # AR's decode as the engine runs it with plm_batch_bench.decode_splits.
        call = {"batch_size": cell["users"], "max_seqlen_q": 1, "max_seqlen_k": cell["context"] + 512, "num_heads_q": HEADS, "num_heads_kv": KV_HEADS, "num_splits": 32}
        margin = decode_sm_margin(call)
        return fa3_call(cell, scale, decode=True, sm_margin=margin), 1, 1.0, f"  margin {margin}"
    ar = re.fullmatch(r"ar(?:m(-?\d+))?(?:t(\d+))?(b?)", config)
    if ar:
        # ``ar`` is the engine's decode (at most 32 splits under FULL graphs). ``armM`` passes FlashAttention 3's scheduler an SM margin of M
        # (negative: more SMs than the GPU has, so its dynamic split count rises); ``artS`` the margin that aims at S splits a request.
        # A trailing ``b`` passes the margin to the forward too (its persistent grid then has that many CTAs).
        margin = int(ar[1] or 0) if not ar[2] else _NUM_SMS - int(1.1 * cell["users"] * KV_HEADS * int(ar[2]))
        return fa3_call(cell, scale, decode=True, sm_margin=margin, forward_margin=ar[3] == "b"), 1, 1.0, f"  margin {margin}"
    if config == "fa3":
        return fa3_call(cell, scale, decode=False), cell["width"], 1.0, ""
    if config == "round":
        return round_call(cell, scale), 0, float(cell["copies"]), ""
    call = fa4_call(cell, config, scale)
    return call, cell["width"], 1.0, f"  max err {first_user_error(cell, call()[0], scale):.2e}"


if __name__ == "__main__":
    main()
