"""GPU time and error of a whole PTP attention layer call: FlashAttention 4 plus the round kernel, the fused kernel, and the split fused kernel.

    python scripts/time_round_attention.py --cells 10:1:1000 10:4:4096 4:16:1000 --splits 1 2 4 8

A cell is ``k:users:context``. Times are CUDA-graph replays of 20 calls; errors are against dense fp32 attention under the round mask.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from check_split_attention import HEAD_DIM, HEADS, build_batch, gpu_ms  # noqa: E402

from plm_batch_bench.attention_check import dense_reference  # noqa: E402
from plm_batch_bench.paged_round_attention import SplitScratch, paged_round_attention, paged_round_attention_split  # noqa: E402
from plm_batch_bench.round_attention import round_attention  # noqa: E402
from plm_batch_bench.split_attention import FA4_TILE, _num_sms, fa4_splits  # noqa: E402


def fa4_and_round(batch: dict, out: torch.Tensor, scale: float, max_model_len: int) -> Callable[[], None]:
    from vllm.vllm_flash_attn.cute.interface import _flash_attn_fwd

    key_cache, value_cache = batch["kv_cache"].transpose(1, 2).split(HEAD_DIM, dim=-1)
    ctas = batch["num_reqs"] * key_cache.shape[2] * -(-batch["max_query_len"] * (HEADS // key_cache.shape[2]) // FA4_TILE[0])
    num_splits = fa4_splits(ctas, -(-max_model_len // FA4_TILE[1]), _num_sms(out.device))
    mask = batch["mask"]

    def call() -> None:
        prefix_out, prefix_lse = _flash_attn_fwd(batch["query"], key_cache, value_cache, cu_seqlens_q=batch["query_start"], seqused_k=batch["prefix_lens"],
                                                 max_seqlen_q=batch["max_query_len"], max_seqlen_k=max_model_len, page_table=batch["block_table"], softmax_scale=scale,
                                                 causal=False, tile_mn=FA4_TILE, return_lse=True, num_splits=num_splits)[:2]
        round_attention(batch["query"], batch["key"], batch["value"], prefix_out, prefix_lse, out, batch["query_start"], batch["prefix_lens"], mask.is_round,
                        mask.depth, mask.own_start, batch["num_reqs"], batch["max_query_len"], scale)
    return call


def fused(batch: dict, out: torch.Tensor, scale: float, splits: int, block_keys: int, num_warps: int, num_stages: int, block_rows: int = 16) -> Callable[[], None]:
    mask = batch["mask"]
    common = (batch["query"], batch["key"], batch["value"], batch["kv_cache"], batch["block_table"], out, batch["query_start"], batch["prefix_lens"], mask.is_round,
              mask.depth, mask.own_start, batch["num_reqs"], batch["max_query_len"], scale)
    if splits == 0:
        return lambda: paged_round_attention(*common)
    tiles = batch["num_reqs"] * batch["key"].shape[1] * -(-batch["max_query_len"] // block_rows)
    scratch = SplitScratch.allocate(tiles * splits, block_rows * HEADS // batch["key"].shape[1], HEAD_DIM, out.device)
    return lambda: paged_round_attention_split(*common, splits, scratch, block_rows=block_rows, block_keys=block_keys, num_warps=num_warps, num_stages=num_stages)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cells", nargs="+", default=["10:1:1000", "10:4:1000", "4:1:1000", "4:16:1000"])
    parser.add_argument("--splits", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--block-keys", type=int, nargs="+", default=[64])
    parser.add_argument("--num-warps", type=int, nargs="+", default=[4])
    parser.add_argument("--num-stages", type=int, nargs="+", default=[3])
    parser.add_argument("--block-rows", type=int, nargs="+", default=[16])
    parser.add_argument("--baselines", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--page", type=int, default=0, help="KV block size; 0 picks the bench default for the context")
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--skip-reference", action="store_true")
    args = parser.parse_args()
    scale = HEAD_DIM ** -0.5
    for cell in args.cells:
        k, users, context = (int(part) for part in cell.split(":"))
        page = args.page or (128 if context >= 1800 else 64)
        batch = build_batch(argparse.Namespace(users=users, context=context, k=k, page=page, causal_chunk=0, first_round=False), torch.device("cuda"))
        out = torch.zeros(batch["num_tokens"], HEADS, HEAD_DIM, device="cuda", dtype=torch.float16)
        reference = None
        if not args.skip_reference:
            reference = dense_reference(batch["query"], batch["kv_cache"].transpose(1, 2), batch["block_table"], batch["query_start_host"], batch["prefix_host"],
                                        batch["mask"].view, scale)
        variants = [("fa4+round", fa4_and_round(batch, out, scale, context + 400)), ("fused", fused(batch, out, scale, 0, 64, 4, 3))] if args.baselines else []
        variants += [(f"split {splits} rows {rows} keys {block_keys} warps {warps} stages {stages}", fused(batch, out, scale, splits, block_keys, warps, stages, rows))
                     for splits in args.splits for rows in args.block_rows for block_keys in args.block_keys for warps in args.num_warps
                     for stages in args.num_stages]
        for name, call in variants:
            out.zero_()
            microseconds = 1e3 * gpu_ms(call, args.iters)
            # After the graph's replays: a split counter left unreset would show here.
            error = "" if reference is None else f", max err {(out.float() - reference).abs().max().item():.2e} mean {(out.float() - reference).abs().mean().item():.2e}"
            print(f"k={k} users {users} context {context} page {page} {name}: {microseconds:.1f} us{error}", flush=True)
        del batch
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
