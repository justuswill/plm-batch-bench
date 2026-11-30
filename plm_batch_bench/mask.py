"""PTP's round mask for a step carrying many requests, in vLLM's logical coordinates.

vLLM's FlexAttention backend converts paged-physical indices to logical ones before it calls
``logical_mask_mod``, and ``patches.pass_request_index_to_mask_mod`` hands it the request's row in the
batch. A verify row ``i`` sees the prefix up to itself; hypothesis block ``d`` sees the prefix up to verify
row ``d`` plus its own block, causally. A request that is not in a round this step attends causally.
"""

from __future__ import annotations

import torch

from .device_copy import on_device

UNREACHABLE = 1 << 30


class _BatchedRoundView:
    """A callable over the persistent tables; vLLM collects one mask mod for every layer."""

    def __init__(self, tables: "BatchedRoundMask") -> None:
        self.tables = tables

    def __call__(self, request_index: torch.Tensor, head_index: torch.Tensor, logical_q_idx: torch.Tensor, logical_kv_idx: torch.Tensor) -> torch.Tensor:
        del head_index
        tables = self.tables
        offset = tables.offset[request_index]
        row = (logical_q_idx - offset).clamp(0, tables.width - 1)
        key = logical_kv_idx - offset
        causal = logical_kv_idx <= logical_q_idx
        in_round = (key <= tables.depth[request_index, row]) | ((key >= tables.own_start[request_index, row]) & causal)
        return torch.where(tables.is_round[request_index], in_round, causal)


class BatchedRoundMask:
    def __init__(self, max_num_reqs: int, width: int, device: torch.device) -> None:
        self.width = width
        self.depth = torch.zeros(max_num_reqs, width, dtype=torch.int64, device=device)
        self.own_start = torch.full((max_num_reqs, width), UNREACHABLE, dtype=torch.int64, device=device)
        self.offset = torch.zeros(max_num_reqs, dtype=torch.int64, device=device)
        self.is_round = torch.zeros(max_num_reqs, dtype=torch.bool, device=device)
        self.row_layouts: list[tuple | None] = [None] * max_num_reqs
        self.view = _BatchedRoundView(self)

    def set_rows(self, offsets: list[int], round_layouts: dict) -> _BatchedRoundView:
        """``round_layouts`` maps a batch row in a round to its ``round.Layout``; every other row is causal."""
        stale: dict[tuple, list[int]] = {}
        for row, layout in round_layouts.items():
            if self.row_layouts[row] != layout.key:
                stale.setdefault(layout.key, []).append(row)
        for rows in stale.values():
            layout = round_layouts[rows[0]]
            index = on_device(rows, self.depth.device)
            self.depth[index] = layout.depth
            self.own_start[index] = layout.own_start
            for row in rows:
                self.row_layouts[row] = layout.key
        num_rows = len(offsets)
        self.offset[:num_rows].copy_(on_device(offsets, self.offset.device))
        self.is_round[:num_rows].copy_(on_device([row in round_layouts for row in range(num_rows)], self.offset.device, torch.bool))
        return self.view
