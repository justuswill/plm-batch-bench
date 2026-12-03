"""Correctness of the wave changes on real kernels.

    python scripts/diag/check_waves.py --cells 5:20:65536 5:55:16384 7:20:65536

- FA4's split-KV combine as one batch against vLLM's varlen combine: bitwise, every row (the same splits and partials);
- FA4 at the modelled split count against no splits: largest |difference| of out and lse over every user's rows;
- AR's FA3 decode with decode_splits' SM margin against vLLM's: largest |difference|.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from prefix_roofline import HEADS, KV_HEADS, build_cell, cache_views  # noqa: E402

from plm_batch_bench import fa4_prefix  # noqa: E402
from plm_batch_bench.decode_splits import decode_sm_margin  # noqa: E402
from plm_batch_bench.split_attention import _num_sms, fa4_splits  # noqa: E402

HEAD_DIM = 64


def fa4(cell: dict, splits: int) -> tuple[torch.Tensor, torch.Tensor]:
    key_cache, value_cache = cache_views(cell)
    out, lse = fa4_prefix.forward(cell["query"], key_cache, value_cache, cell["query_start"], cell["prefix_lens"], cell["width"], cell["context"] + 512,
                                  cell["block_tables"][0], HEAD_DIM ** -0.5, (128, 128) if cell["width"] * 4 > 64 else (64, 128), splits, pdl=False)
    return out.clone(), lse.clone()


def check_fa4(cell: dict) -> None:
    rows = cell["width"] * HEADS // KV_HEADS
    ctas = cell["users"] * KV_HEADS * -(-rows // (128 if rows > 64 else 64))
    splits = max(2, fa4_splits(ctas, -(-(cell["context"] + 512) // 128), _num_sms(cell["query"].device)))
    interface = fa4_prefix._patched_interface()
    one_batch = interface._flash_attn_fwd_combine
    out_new, lse_new = fa4(cell, splits)
    interface._flash_attn_fwd_combine = one_batch.__wrapped__
    try:
        out_old, lse_old = fa4(cell, splits)
    finally:
        interface._flash_attn_fwd_combine = one_batch
    out_one, lse_one = fa4(cell, 1)
    num_tokens = cell["num_tokens"]
    same = torch.equal(out_new[:num_tokens], out_old[:num_tokens]) and torch.equal(lse_new[:num_tokens], lse_old[:num_tokens])
    print(f"{cell['k']}:{cell['users']}:{cell['context']} FA4 {splits} splits: combine bitwise equal to vLLM's: {same}; "
          f"vs unsplit max |out| diff {(out_new - out_one).abs().max().item():.2e} max |lse| diff {(lse_new - lse_one).abs().max().item():.2e}", flush=True)


def fa3_decode(cell: dict, margin: int) -> torch.Tensor:
    from vllm.vllm_flash_attn.flash_attn_interface import get_scheduler_metadata

    key_cache, value_cache = cache_views(cell)
    users = cell["users"]
    query = cell["query"][:users]
    query_start = torch.arange(0, users + 1, dtype=torch.int32, device=query.device)
    key_lens = cell["prefix_lens"] + 1
    max_seqlen_k = cell["context"] + 512
    schedule = get_scheduler_metadata(batch_size=users, max_seqlen_q=1, max_seqlen_k=max_seqlen_k, num_heads_q=HEADS, num_heads_kv=KV_HEADS, headdim=HEAD_DIM,
                                      cache_seqlens=key_lens, qkv_dtype=torch.float16, cu_seqlens_q=query_start, page_size=key_cache.shape[1], causal=True,
                                      num_splits=32, sm_margin=margin)
    out = torch.ops._vllm_fa3_C.fwd(query, key_cache, value_cache, None, None, None, None, query_start, None, None, None, key_lens, 1, max_seqlen_k,
                                    cell["block_tables"][0], None, None, None, None, None, None, None, None, HEAD_DIM ** -0.5, True, -1, -1, 0.0, True, schedule,
                                    32, None, 0, None, 1, 0, None)[0]
    return out.clone()


def check_ar(cell: dict) -> None:
    margin = decode_sm_margin({"batch_size": cell["users"], "max_seqlen_q": 1, "max_seqlen_k": cell["context"] + 512, "num_heads_q": HEADS,
                               "num_heads_kv": KV_HEADS, "num_splits": 32})
    difference = (fa3_decode(cell, margin) - fa3_decode(cell, 0)).abs().max().item()
    print(f"{cell['k']}:{cell['users']}:{cell['context']} AR margin {margin}: max |out| diff vs vLLM's splits {difference:.2e}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cells", nargs="+", required=True)
    args = parser.parse_args()
    for spec in args.cells:
        k, users, context = (int(part) for part in spec.split(":"))
        cell = build_cell(k, users, context, 128, torch.device("cuda"))
        check_fa4(cell)
        check_ar(cell)
        del cell
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
