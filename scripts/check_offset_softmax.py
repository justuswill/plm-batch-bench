"""Component check of ``fa4_offset``'s max-free softmax: FlashAttention 4's prefix output and LSE, base and offset softmax, against fp32.

    python scripts/check_offset_softmax.py --cells 5:4:16384 3:4:16384 10:2:16384 5:1:65536

For each cell (``k:users:context``, as scripts/prefix_roofline.py builds it) and each score pattern it prints the largest |error| of the
prefix output and of the LSE of every user against dense fp32 attention, for the base kernel (``max``) and the offset softmax, and the
largest |difference| between the two. Patterns:
- ``random``: N(0, 1) queries and keys, the offset never moves after the first block;
- ``rising``: keys that score higher the earlier they sit (blocks run from the last key to the first), so the offset moves many times;
- ``sink``: one key at position 0 scoring ~25 nats above the rest (the slow path, finite exponentials);
- ``overflow``: that key ~100 nats above the rest, so exp2 overflows at the offset and the block is redone from its GEMM.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prefix_roofline import HEAD_DIM, HEADS, KV_HEADS, build_cell, fa4_call  # noqa: E402

from plm_batch_bench.split_attention import fa4_tile  # noqa: E402

PATTERNS = ("random", "rising", "sink", "overflow")


def key_rows(cell: dict, user: int, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(page, slot) of a user's positions in the last copy's block table, the one the check reads."""
    pages = cell["block_tables"][-1][user].long()
    page_size = cell["kv_cache"].shape[2]
    return pages[positions // page_size], positions % page_size


def apply_pattern(cell: dict, pattern: str) -> None:
    query = cell["query"]
    query.copy_(torch.randn_like(query))
    if pattern == "random":
        return
    query.add_(1.0)
    device = query.device
    for user in range(cell["users"]):
        if pattern == "rising":
            positions = torch.arange(0, cell["context"], 37, device=device)
            boosts = torch.linspace(4.0, 0.0, positions.numel(), device=device)
        else:
            positions = torch.zeros(1, dtype=torch.long, device=device)
            boosts = torch.full((1,), 3.0 if pattern == "sink" else 12.0, device=device)
        pages, slots = key_rows(cell, user, positions)
        cell["kv_cache"][pages, :, slots, :HEAD_DIM] = (boosts[:, None, None] * torch.ones(1, KV_HEADS, HEAD_DIM, device=device)).half()


def reference(cell: dict, user: int, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    pages = cell["kv_cache"].transpose(1, 2)[cell["block_tables"][-1][user].long()].reshape(-1, KV_HEADS, 2 * HEAD_DIM)[: cell["context"]].float()
    keys = pages[..., :HEAD_DIM].repeat_interleave(HEADS // KV_HEADS, dim=1)
    values = pages[..., HEAD_DIM:].repeat_interleave(HEADS // KV_HEADS, dim=1)
    rows = slice(user * cell["width"], (user + 1) * cell["width"])
    scores = torch.einsum("qhd,khd->hqk", cell["query"][rows].float(), keys) * scale
    out = torch.einsum("hqk,khd->qhd", scores.softmax(-1), values)
    return out, scores.logsumexp(-1)


def check(cell: dict, pattern: str, scale: float) -> None:
    apply_pattern(cell, pattern)
    tile = fa4_tile(cell["width"] * (HEADS // KV_HEADS))
    config = f"{tile[0]}x{tile[1]}"
    results = {}
    for name in ("max", "offset"):
        out, lse = fa4_call(cell, ("o" if name == "offset" else "") + config, scale)()
        results[name] = (out.float(), lse.float())
    errors = {name: [0.0, 0.0] for name in results}
    for user in range(cell["users"]):
        ref_out, ref_lse = reference(cell, user, scale)
        rows = slice(user * cell["width"], (user + 1) * cell["width"])
        for name, (out, lse) in results.items():
            errors[name][0] = max(errors[name][0], (out[rows] - ref_out).abs().max().item())
            lse_rows = lse[:, rows] if lse.shape[0] == HEADS else lse[rows].transpose(0, 1)
            errors[name][1] = max(errors[name][1], (lse_rows - ref_lse).abs().max().item())
    difference = (results["max"][0] - results["offset"][0]).abs().max().item()
    finite = all(torch.isfinite(tensor).all().item() for pair in results.values() for tensor in pair)
    print(f"k={cell['k']} users {cell['users']} context {cell['context']} tile {config} {pattern:>8}: out err max {errors['max'][0]:.2e} offset {errors['offset'][0]:.2e}  "
          f"lse err max {errors['max'][1]:.2e} offset {errors['offset'][1]:.2e}  |max - offset| {difference:.2e}  finite {finite}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cells", nargs="+", default=["5:4:16384", "3:4:16384", "10:2:16384", "5:1:65536"])
    parser.add_argument("--patterns", nargs="+", default=list(PATTERNS))
    args = parser.parse_args()
    scale = HEAD_DIM ** -0.5
    for spec in args.cells:
        k, users, context = (int(part) for part in spec.split(":"))
        cell = build_cell(k, users, context, 128, torch.device("cuda"))
        for pattern in args.patterns:
            check(cell, pattern, scale)
        del cell
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
