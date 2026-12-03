"""vLLM patches PTP needs: the V2 runner for a custom speculator, the request index in the mask, full prefix KV blocks."""

from __future__ import annotations

from typing import Any

_METHOD = "custom_class"


def install() -> None:
    """Idempotent; vLLM may load plugins once per spawned process."""
    from . import decode_splits

    _allow_custom_class_on_v2()
    _allow_async_scheduling()
    _route_init_speculator()
    decode_splits.install()


def _allow_async_scheduling() -> None:
    """Let ``async_scheduling`` run with a ``custom_class`` speculator.

    vLLM allows it for speculators whose drafts stay on the device, so that the scheduler only counts
    placeholders; PTP's drafts do (``PTPSpeculator.propose`` hands the runner a device tensor), and everything
    the round reads from the previous step -- offsets, chains, the auxiliary position -- is read on the device.
    The check reads the allowed methods by name from ``vllm.config.vllm``, so listing ``custom_class`` there is
    the whole change. Not upstream-shaped: upstream would ask the speculator class whether it drafts on device.
    """
    import typing

    import vllm.config.vllm as config_module

    allowed = typing.get_args(config_module.NgramGPUTypes)
    if _METHOD not in allowed:
        config_module.NgramGPUTypes = typing.Literal[(*allowed, _METHOD)]


def _allow_custom_class_on_v2() -> None:
    from vllm.config.vllm import VllmConfig

    original = VllmConfig._get_v2_model_runner_unsupported_features
    if getattr(original, "_ptp_patched", False):
        return

    def unsupported_features(self: VllmConfig) -> list[str]:
        return [feature for feature in original(self) if _METHOD not in feature]

    unsupported_features._ptp_patched = True  # type: ignore[attr-defined]
    VllmConfig._get_v2_model_runner_unsupported_features = unsupported_features


def _route_init_speculator() -> None:
    """Teach ``init_speculator`` to build a ``custom_class`` speculator.

    Resolution follows vLLM's own ``custom_class`` contract -- the dotted class path in
    ``speculative_config.model`` -- rather than hard-coding the PTP class, so the patch
    stays neutral towards any other out-of-tree speculator. The model runner imports the
    symbol by value, so the defining module and the calling module both need rebinding.
    """
    import vllm.v1.worker.gpu.model_runner as model_runner
    import vllm.v1.worker.gpu.spec_decode as spec_decode

    original = spec_decode.init_speculator
    if getattr(original, "_ptp_patched", False):
        return

    def init_speculator(vllm_config: Any, device: Any) -> Any:
        if vllm_config.speculative_config.method == _METHOD:
            return _load_speculator_class(vllm_config.speculative_config.model)(vllm_config, device)
        return original(vllm_config, device)

    init_speculator._ptp_patched = True  # type: ignore[attr-defined]
    spec_decode.init_speculator = init_speculator
    if hasattr(model_runner, "init_speculator"):
        model_runner.init_speculator = init_speculator


def pass_request_index_to_mask_mod() -> None:
    """Hand ``logical_mask_mod`` the query's request index as ``b``.

    vLLM passes FlexAttention's own batch index, which is always 0 because every request is packed
    into one sequence, and keeps the request index (``doc_ids[q_idx]``) to itself -- its R-SWA mask
    reads it the same way. A per-request PTP round needs it, since logical positions repeat across
    requests. A one-request mask ignores the argument, so this changes nothing for it. Not
    upstream-shaped yet: the upstream shape is this one-argument change in
    ``FlexAttentionMetadata.get_paged_mask_mod``.
    """
    from vllm.v1.attention.backends.flex_attention import FlexAttentionMetadata

    if getattr(FlexAttentionMetadata.get_paged_mask_mod, "_ptp_patched", False):
        return

    def get_paged_mask_mod(self: FlexAttentionMetadata) -> Any:
        assert self.doc_ids is not None

        def final_mask_mod(b: Any, h: Any, q_idx: Any, physical_kv_idx: Any) -> Any:
            is_valid, logical_q_idx, logical_kv_idx = self._convert_physical_to_logical(self.doc_ids, q_idx, physical_kv_idx)
            return is_valid & self.logical_mask_mod(self.doc_ids[q_idx], h, logical_q_idx, logical_kv_idx)

        return final_mask_mod

    get_paged_mask_mod._ptp_patched = True  # type: ignore[attr-defined]
    FlexAttentionMetadata.get_paged_mask_mod = get_paged_mask_mod


def stage_runner_copies_in_pinned_ring() -> None:
    """Route the V2 runner's per-step host-to-device copies through ``pinned_staging``: each of its three copies pinned a fresh
    host block, ~60 us apiece on GH200. Only the runner's own name is rebound, so other vLLM code keeps vLLM's copy."""
    import vllm.v1.worker.gpu.model_runner as model_runner

    from .pinned_staging import async_copy_to_gpu

    model_runner.async_copy_to_gpu = async_copy_to_gpu


FULL_PREFIX_FLAG = "ptp_full_prefix"
_FULL_BUFFERS: dict[int, tuple[Any, Any]] = {}


def mark_full_prefix_blocks() -> None:
    """Let the direct BlockMask build list each request's confirmed prefix as *full* KV blocks.

    vLLM lists every KV page a query block can reach as partial, so the mask -- and the physical to
    logical conversion inside it -- runs on every key. A KV page that ends before a request's first
    query of the step is visible to every row of that request under causal attention and under every
    PTP round mask, so FlexAttention can read it without the mask. At 128k tokens that is all but
    the last page or two. Query blocks holding rows of two requests keep every page partial.

    Only metadata carrying ``ptp_full_prefix`` (set by ``PTPModelState.prepare_attn``) takes it, so
    vLLM's other paths and the graph decoder, which builds its own metadata, are unchanged. Not
    upstream-shaped yet: the upstream shape is the same split inside ``_build_block_mask_direct``,
    on for causal attention and opt-in for a custom ``logical_mask_mod``.
    """
    from vllm.v1.attention.backends.flex_attention import FlexAttentionMetadata

    original = FlexAttentionMetadata._build_block_mask_direct
    if getattr(original, "_ptp_patched", False):
        return

    def build_block_mask_direct(self: FlexAttentionMetadata) -> Any:
        block_mask = original(self)
        plain = self.sliding_window is None and not self.mm_prefix_range and self.rswa_window is None
        return split_full_prefix(self, block_mask) if plain and getattr(self, FULL_PREFIX_FLAG, False) else block_mask

    build_block_mask_direct._ptp_patched = True  # type: ignore[attr-defined]
    FlexAttentionMetadata._build_block_mask_direct = build_block_mask_direct


def split_full_prefix(metadata: Any, block_mask: Any) -> Any:
    """``block_mask`` with each request's prefix pages moved from its partial list to a full list."""
    import torch
    from torch.nn.attention.flex_attention import BlockMask
    from vllm.v1.attention.backends.flex_attention import copy_to_persistent

    pages = block_mask.kv_indices[0, 0]
    live = pages >= 0
    full = _prefix_pages(metadata, pages) & live
    partial_pages, full_pages = _left_pack(pages, live & ~full), _left_pack(pages, full)
    full_buffer, full_count_buffer = _full_buffers(metadata)
    partial_pages = copy_to_persistent(metadata.persistent_kv_indices, partial_pages)
    partial_count = copy_to_persistent(metadata.persistent_kv_num_blocks, (partial_pages >= 0).sum(-1).to(torch.int32))
    full_pages = copy_to_persistent(full_buffer, full_pages)
    full_count = copy_to_persistent(full_count_buffer, (full_pages >= 0).sum(-1).to(torch.int32))
    return BlockMask.from_kv_blocks(
        kv_num_blocks=partial_count[None, None], kv_indices=partial_pages[None, None],
        full_kv_num_blocks=full_count[None, None], full_kv_indices=full_pages[None, None],
        BLOCK_SIZE=block_mask.BLOCK_SIZE, mask_mod=metadata.mask_mod, seq_lengths=block_mask.seq_lengths,
        compute_q_blocks=False,
    )


def _left_pack(pages: Any, keep: Any) -> Any:
    """The kept pages of each row, in order, then -1: a prefix sum, where a second dedup would build a pool-sized table."""
    import torch

    width = pages.shape[1]
    packed = torch.full((pages.shape[0], width + 1), -1, dtype=pages.dtype, device=pages.device)
    slot = torch.where(keep, keep.long().cumsum(-1) - 1, width)
    packed.scatter_(1, slot, torch.where(keep, pages, -1))
    return packed[:, :width]


def _prefix_pages(metadata: Any, pages: Any) -> Any:
    """``[query blocks, pages]``: pages wholly before the step's first query of the block's only request."""
    import torch

    query_blocks, rows = pages.shape[0], metadata.q_block_size
    docs = torch.nn.functional.pad(metadata.doc_ids.long(), (0, query_blocks * rows - metadata.doc_ids.numel()), value=-1)
    docs = docs.view(query_blocks, rows)
    request = docs[:, 0]
    single = ((docs == request[:, None]) | (docs < 0)).all(dim=1) & (request >= 0)
    request = request.clamp(min=0)
    prefix_pages = metadata.decode_offset[request].long() // metadata.block_size
    logical = metadata.physical_to_logical[request[:, None], pages.clamp(min=0).long()]
    return (pages >= 0) & single[:, None] & (logical >= 0) & (logical < prefix_pages[:, None])


def clear_full_prefix(metadata: Any) -> None:
    """No full pages this step: a FULL cudagraph captured with full pages reads their count at every replay."""
    buffers = _FULL_BUFFERS.get(metadata.persistent_kv_indices.data_ptr())
    if buffers is not None:
        buffers[1].zero_()


def _full_buffers(metadata: Any) -> tuple[Any, Any]:
    """Persistent like vLLM's own page lists, so a FULL cudagraph reads this step's full pages at replay."""
    import torch

    key = metadata.persistent_kv_indices.data_ptr()
    if key not in _FULL_BUFFERS:
        _FULL_BUFFERS[key] = (torch.zeros_like(metadata.persistent_kv_indices), torch.zeros_like(metadata.persistent_kv_num_blocks))
    return _FULL_BUFFERS[key]


def _load_speculator_class(class_path: str | None) -> Any:
    import importlib

    if not class_path or "." not in class_path:
        raise ValueError(
            f"speculative_config.model must be a dotted class path, got {class_path!r}"
        )
    module_name, class_name = class_path.rsplit(".", 1)
    return getattr(importlib.import_module(module_name), class_name)


__all__ = ["install", "pass_request_index_to_mask_mod", "mark_full_prefix_blocks", "split_full_prefix", "clear_full_prefix", "FULL_PREFIX_FLAG"]
