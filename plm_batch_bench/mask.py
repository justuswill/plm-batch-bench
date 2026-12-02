"""PTP's round mask for a step carrying many requests, in vLLM's logical coordinates.

vLLM's FlexAttention backend converts paged-physical indices to logical ones before it calls
``logical_mask_mod``, and ``patches.pass_request_index_to_mask_mod`` hands it the request's row in the
batch. A verify row ``i`` sees the prefix up to itself; hypothesis block ``d`` sees the prefix up to verify
row ``d`` plus its own block, causally. A request that is not in a round this step attends causally.
"""

from __future__ import annotations

import numpy as np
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
    def __init__(self, max_num_reqs: int, width: int, device: torch.device, offset: torch.Tensor | None = None) -> None:
        """``offset``: a persistent ``[max_num_reqs]`` int64 buffer holding each row's first query position, shared with
        whoever writes it; a fresh one by default."""
        self.width = width
        self.depth = torch.zeros(max_num_reqs, width, dtype=torch.int64, device=device)
        self.own_start = torch.full((max_num_reqs, width), UNREACHABLE, dtype=torch.int64, device=device)
        self.offset = torch.zeros(max_num_reqs, dtype=torch.int64, device=device) if offset is None else offset
        self.is_round = torch.zeros(max_num_reqs, dtype=torch.bool, device=device)
        # The layout id each row's depth and own_start tables hold, 0 for none.
        self.row_layout_ids = np.zeros(max_num_reqs, dtype=np.int64)
        self.view = _BatchedRoundView(self)

    def set_rows(self, layout_ids: np.ndarray, layouts: dict) -> None:
        """Row ``r`` holds a round laid out as ``layouts[layout_ids[r]]`` (a ``round.Layout``), or attends causally where
        ``layout_ids[r]`` is 0. Each row's first query position and ``is_round`` are written by their owner."""
        num_rows = len(layout_ids)
        stale = (layout_ids != 0) & (layout_ids != self.row_layout_ids[:num_rows])
        for layout_id in np.unique(layout_ids[stale]).tolist():
            rows = np.flatnonzero(stale & (layout_ids == layout_id))
            index = on_device(rows, self.depth.device)
            self.depth[index] = layouts[layout_id].depth
            self.own_start[index] = layouts[layout_id].own_start
            self.row_layout_ids[rows] = layout_id
