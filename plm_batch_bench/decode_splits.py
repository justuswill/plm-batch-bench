"""KV splits of vLLM's FlashAttention 3 decode (AR) that fill the GPU's SM waves.

Under a FULL cudagraph vLLM lets FlashAttention 3 split each request's keys dynamically, up to 32 ways, by its own rule:
about ``num_sms / (1.1 * tiles)`` splits for ``tiles`` (request, KV head) pairs. From 120 tiles (15 requests) that is one
split, so its persistent CTAs take 1.2-2 waves of whole-context tiles and the last wave runs mostly empty. Sustained at the
power cap, a layer at 64k context: 20 requests 1164 -> 898 us, 24 requests 1226 -> 1020, 28 requests 1321 -> 1196; at 16k,
24 requests 333 -> 272, 40 requests 493 -> 441. Where one split already fills the last wave to WAVE_FILL (16 requests at 64k,
64 at 16k) more splits cost 1-3%, so it stays at one.

FlashAttention 3 takes no split count, only an SM margin for its split rule: a negative margin of the scheduler metadata
alone makes its rule pick the splits chosen here, while the forward keeps its grid of one persistent CTA per SM.
``PLM_DECODE_SPLITS=0`` keeps vLLM's own choice.
"""

from __future__ import annotations

import functools
import os
import sys
from typing import Any

ENV = "PLM_DECODE_SPLITS"
WAVE_FILL = 0.9
# Long splits only: the measurements covered 16k-64k context.
MIN_KEYS_PER_SPLIT = 4096
# FlashAttention 3's decode packs a request's query heads of one KV head into one 64-row tile.
DECODE_TILE_ROWS = 64
# The margin FlashAttention 3's dynamic split rule builds in (prepare_varlen_num_blocks: blocks per SM from 1.1x the tiles).
FA3_SPLIT_MARGIN = 1.1


def enabled() -> bool:
    return os.environ.get(ENV, "1") != "0"


def install() -> None:
    """Idempotent: wrap the scheduler-metadata call of vLLM's FlashAttention backend (bound by name where the backend is already imported)."""
    if not enabled():
        return
    from vllm.v1.attention.backends import fa_utils

    original = fa_utils.get_scheduler_metadata
    if getattr(original, "_ptp_waves", False):
        return

    def get_scheduler_metadata(*args: Any, **kwargs: Any) -> Any:
        if not args and kwargs.get("sm_margin", 0) == 0:
            kwargs["sm_margin"] = decode_sm_margin(kwargs)
        return original(*args, **kwargs)

    get_scheduler_metadata._ptp_waves = True  # type: ignore[attr-defined]
    fa_utils.get_scheduler_metadata = get_scheduler_metadata
    backend = sys.modules.get("vllm.v1.attention.backends.flash_attn")
    if backend is not None and hasattr(backend, "get_scheduler_metadata"):
        backend.get_scheduler_metadata = get_scheduler_metadata


def decode_sm_margin(call: dict[str, Any]) -> int:
    """The SM margin that makes FlashAttention 3 pick ``wave_splits`` for a decode step under a split bound, 0 for anything else."""
    max_splits = call.get("num_splits", 0)
    rows = call["max_seqlen_q"] * call["num_heads_q"] // call["num_heads_kv"]
    if max_splits <= 1 or rows > DECODE_TILE_ROWS:
        return 0
    num_tiles = call["batch_size"] * call["num_heads_kv"]
    num_sms = _num_sms()
    if FA3_SPLIT_MARGIN * num_tiles < num_sms:
        return 0  # its own rule splits already
    splits = wave_splits(num_tiles, call["max_seqlen_k"], num_sms, max_splits)
    return 0 if splits == 1 else num_sms - round(FA3_SPLIT_MARGIN * num_tiles * splits)


def wave_splits(num_tiles: int, num_keys: int, num_sms: int, max_splits: int) -> int:
    """The fewest splits whose CTAs fill the last SM wave to WAVE_FILL, each keeping MIN_KEYS_PER_SPLIT keys; 1 where none does."""
    for splits in range(1, max_splits + 1):
        if splits > 1 and num_keys < splits * MIN_KEYS_PER_SPLIT:
            break
        ctas = num_tiles * splits
        if ctas / (-(-ctas // num_sms) * num_sms) >= WAVE_FILL:
            return splits
    return 1


@functools.cache
def _num_sms() -> int:
    import torch

    return torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
