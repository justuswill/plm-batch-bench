"""Verification of the split attention inside the engine (``PTP_ATTENTION=check``).

Every layer call computes the split attention (which the step goes on with), FlexAttention on the same query,
keys and cache, and dense fp32 attention under the same round mask, and keeps the largest differences per kind
of step. The parity test flips on any fp16 reordering (FlexAttention eager against compiled already moves most
users), so this is the comparison that tells a correct kernel from a broken one: at every layer of every step
the split output should sit as close to the fp32 reference as FlexAttention's does.
"""

from __future__ import annotations

import atexit
from collections import defaultdict
from typing import Any, Callable

import torch


def dense_reference(query: torch.Tensor, kv_pages: torch.Tensor, block_table: torch.Tensor, query_start: list[int], prefix_lens: list[int],
                    mask_view: Callable, scale: float) -> torch.Tensor:
    """fp32 attention of each request's rows over its paged keys, under ``mask_view`` (``mask._BatchedRoundView``)."""
    num_kv_heads, head_dim = kv_pages.shape[2], kv_pages.shape[3] // 2
    group = query.shape[1] // num_kv_heads
    page = kv_pages.shape[1]
    out = torch.zeros(query_start[-1], query.shape[1], head_dim, device=query.device)
    for request, prefix in enumerate(prefix_lens):
        start, end = query_start[request], query_start[request + 1]
        if end == start:
            continue
        length = prefix + end - start
        rows = kv_pages[block_table[request, : -(-length // page)].long()].reshape(-1, num_kv_heads, 2 * head_dim)[:length].float()
        keys, values = rows[..., :head_dim].repeat_interleave(group, dim=1), rows[..., head_dim:].repeat_interleave(group, dim=1)
        q_positions = torch.arange(prefix, length, device=query.device)
        visible = mask_view(torch.full_like(q_positions, request)[:, None], None, q_positions[:, None], torch.arange(length, device=query.device)[None, :])
        scores = torch.einsum("qhd,khd->hqk", query[start:end].float(), keys) * scale
        out[start:end] = torch.einsum("hqk,khd->qhd", scores.masked_fill(~visible[None], float("-inf")).softmax(-1), values)
    return out


class AttentionCheck:
    def __init__(self) -> None:
        self.largest: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self.calls: dict[str, int] = defaultdict(int)
        atexit.register(self.report)

    def record(self, kind: str, split_out: torch.Tensor, flex_out: torch.Tensor, reference: torch.Tensor) -> None:
        split_out, flex_out = split_out.float(), flex_out.float()
        largest = self.largest[kind]
        for name, difference in (("split-ref", split_out - reference), ("flex-ref", flex_out - reference), ("split-flex", split_out - flex_out)):
            largest[name] = max(largest[name], difference.abs().max().item())
        largest["ref-fp16-rounding"] = max(largest["ref-fp16-rounding"], (reference.half().float() - reference).abs().max().item())
        largest["output-scale"] = max(largest["output-scale"], reference.abs().max().item())
        self.calls[kind] += 1

    def report(self) -> None:
        for kind, largest in self.largest.items():
            print(f"attention check [{kind}] over {self.calls[kind]} layer calls: " + ", ".join(f"max |{name}| {value:.3e}" for name, value in largest.items()), flush=True)


_CHECK: list[AttentionCheck] = []


def check_layer(impl: Any, layer: Any, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, kv_cache: torch.Tensor, metadata: Any,
                output: torch.Tensor, split_forward: Callable, flex_forward: Callable, path: str) -> torch.Tensor:
    if not _CHECK:
        _CHECK.append(AttentionCheck())
    num_tokens = metadata.num_actual_tokens
    flex_out = torch.zeros_like(output)
    flex_forward(impl, layer, query, key, value, kv_cache, metadata.flex, flex_out)
    split_forward(impl, query, key, value, kv_cache, metadata, output)
    query_start = metadata.query_start_loc[: metadata.num_reqs + 1].tolist()
    reference = dense_reference(query[:num_tokens], kv_cache.transpose(1, 2), metadata.block_table, query_start,
                                metadata.prefix_lens[: metadata.num_reqs].tolist(), layer.logical_mask_mod, impl.scale)
    _CHECK[0].record(path, output[:num_tokens], flex_out[:num_tokens], reference)
    return output


__all__ = ["dense_reference", "check_layer", "AttentionCheck"]
