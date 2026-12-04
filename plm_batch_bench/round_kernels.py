"""Triton kernels for the round end, each computing what the reference torch ops compute.

``split_round_logits``: each round's verify rows copied out of the logits, and the argmax of each hypothesis row
(first index of the maximum, as ``torch.argmax``). ``nucleus``: the relaxed test's statistics of each chained
verify row. ``assignment_argmin``: the iterate engine's final priced argmin, which the engine otherwise runs
through ``torch.compile`` and recompiles for every new row count. ``finish_rounds``:
the model's own acceptance count, the drawn count, the emitted tokens and the next chain, one program per round.
"""

from __future__ import annotations

import functools
import os

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

# split_round_logits tiles by how many rows (one program each) a call has against the SMs: few rows are each read by one
# program at a time, so wider blocks cut the sequential passes over the vocabulary (1 round of k=10: 15.8 -> 9.9 us).
SPLIT_TILES = ((1, 16384, 16), (4, 8192, 8))  # (rows per SM at most, block, warps); beyond them 4096 and 4 warps
SPLIT_BLOCK = 4096
NUCLEUS_BLOCK = 2048
NUCLEUS_SPLIT_BLOCK = 1024
NUCLEUS_MAX_SPLITS = 32
SPLIT_NUCLEUS_ENV = "PLM_SPLIT_NUCLEUS"
SPLIT_SCAN_ENV = "PLM_SPLIT_SCAN"


@triton.jit
def _first_row_of_round(starts_ptr, round_index, WIDTH: tl.constexpr, PACKED: tl.constexpr):
    if PACKED:
        first_row = round_index.to(tl.int64) * WIDTH
    else:
        first_row = tl.load(starts_ptr + round_index).to(tl.int64)
    return first_row


@triton.jit
def _split_round_logits_kernel(logits_ptr, starts_ptr, verify_ptr, hyp_argmax_ptr, n_vocab, logits_stride, verify_stride,
                               K: tl.constexpr, WIDTH: tl.constexpr, PACKED: tl.constexpr, BLOCK: tl.constexpr):
    round_index = tl.program_id(0)
    row_in_round = tl.program_id(1)
    source = logits_ptr + (_first_row_of_round(starts_ptr, round_index, WIDTH, PACKED) + row_in_round) * logits_stride
    if row_in_round < K:
        target = verify_ptr + (round_index * K + row_in_round).to(tl.int64) * verify_stride
        for start in range(0, verify_stride, BLOCK):
            offsets = start + tl.arange(0, BLOCK)
            values = tl.load(source + offsets, mask=offsets < n_vocab, other=float("-inf"))
            tl.store(target + offsets, values, mask=offsets < verify_stride)
    else:
        best_value = tl.full((), float("-inf"), tl.float32)
        best_index = tl.full((), 0, tl.int32)
        for start in range(0, n_vocab, BLOCK):
            offsets = start + tl.arange(0, BLOCK)
            values = tl.load(source + offsets, mask=offsets < n_vocab, other=float("-inf")).to(tl.float32)
            block_value, block_index = tl.max(values, axis=0, return_indices=True, return_indices_tie_break_left=True)
            # Strictly greater: on a tie the earlier block keeps it, so the first maximum wins as in torch.argmax.
            better = block_value > best_value
            best_index = tl.where(better, start + block_index, best_index)
            best_value = tl.where(better, block_value, best_value)
        tl.store(hyp_argmax_ptr + round_index * (WIDTH - K) + row_in_round - K, best_index.to(tl.int64))


def split_round_logits(logits: torch.Tensor, starts: torch.Tensor | None, n_rounds: int, k: int, verify_out: torch.Tensor, hyp_argmax_out: torch.Tensor) -> None:
    """``verify_out[r * k + i]`` = logits row ``starts[r] + i`` padded with ``-inf``; ``hyp_argmax_out[r, j]`` = argmax of row ``starts[r] + k + j``.

    ``starts`` of ``None`` is the packed layout, round ``r`` at row ``r * (k * k + k)``.
    """
    width = k * k + k
    block, warps = _split_tile(n_rounds * width, logits.device)
    _split_round_logits_kernel[(n_rounds, width)](logits, starts if starts is not None else hyp_argmax_out, verify_out, hyp_argmax_out, logits.shape[1],
                                                   logits.stride(0), verify_out.stride(0), K=k, WIDTH=width, PACKED=starts is None, BLOCK=block, num_warps=warps)


def _split_tile(num_rows: int, device: torch.device) -> tuple[int, int]:
    sms = _multiprocessors(device.index if device.index is not None else torch.cuda.current_device())
    return next(((block, warps) for rows_per_sm, block, warps in SPLIT_TILES if num_rows <= rows_per_sm * sms), (SPLIT_BLOCK, 4))


@functools.cache
def _multiprocessors(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


@triton.jit
def _nucleus_kernel(verify_ptr, pending_ptr, in_nucleus_ptr, n_vocab, verify_stride, threshold, K: tl.constexpr, BLOCK: tl.constexpr):
    round_index = tl.program_id(0)
    position = tl.program_id(1)
    row = verify_ptr + (round_index * K + position).to(tl.int64) * verify_stride
    own_logit = tl.load(row + tl.load(pending_ptr + round_index * (K - 1) + position)).to(tl.float32)
    peak = tl.full((), float("-inf"), tl.float32)
    for start in range(0, n_vocab, BLOCK):
        offsets = start + tl.arange(0, BLOCK)
        peak = tl.maximum(peak, tl.max(tl.load(row + offsets, mask=offsets < n_vocab, other=float("-inf")).to(tl.float32)))
    total = tl.zeros((), tl.float32)
    for start in range(0, n_vocab, BLOCK):
        offsets = start + tl.arange(0, BLOCK)
        values = tl.load(row + offsets, mask=offsets < n_vocab, other=float("-inf")).to(tl.float32)
        total += tl.sum(libdevice.exp(values - peak))
    # A probability ranks above the pending token's exactly when its logit does: the inputs are fp16, so two
    # different logits are far more than one fp32 rounding of exp(x - peak) / total apart.
    mass_ahead = tl.zeros((), tl.float32)
    for start in range(0, n_vocab, BLOCK):
        offsets = start + tl.arange(0, BLOCK)
        values = tl.load(row + offsets, mask=offsets < n_vocab, other=float("-inf")).to(tl.float32)
        probabilities = libdevice.div_rn(libdevice.exp(values - peak), total)
        mass_ahead += tl.sum(tl.where(values > own_logit, probabilities, 0.0))
    in_nucleus = (mass_ahead < threshold) | (own_logit >= peak)
    tl.store(in_nucleus_ptr + round_index * (K - 1) + position, in_nucleus.to(tl.int8))


@triton.jit
def _nucleus_part_kernel(verify_ptr, pending_ptr, parts_ptr, n_vocab, verify_stride, part_length, K: tl.constexpr, SPLITS: tl.constexpr, BLOCK: tl.constexpr):
    """One pass over a slice of a row: its peak, and the softmax mass below it and above the pending token's logit, both relative to that peak."""
    round_index = tl.program_id(0)
    position = tl.program_id(1)
    part = tl.program_id(2)
    row = verify_ptr + (round_index * K + position).to(tl.int64) * verify_stride
    own_logit = tl.load(row + tl.load(pending_ptr + round_index * (K - 1) + position)).to(tl.float32)
    peak = tl.full((), float("-inf"), tl.float32)
    total = tl.zeros((), tl.float32)
    ahead = tl.zeros((), tl.float32)
    end = tl.minimum((part + 1) * part_length, n_vocab)
    for start in range(part * part_length, end, BLOCK):
        offsets = start + tl.arange(0, BLOCK)
        values = tl.load(row + offsets, mask=offsets < end, other=float("-inf")).to(tl.float32)
        new_peak = tl.maximum(peak, tl.max(values))
        rescale = libdevice.exp(peak - new_peak)
        weights = libdevice.exp(values - new_peak)
        total = total * rescale + tl.sum(weights)
        ahead = ahead * rescale + tl.sum(tl.where(values > own_logit, weights, 0.0))
        peak = new_peak
    out = parts_ptr + ((round_index * (K - 1) + position) * SPLITS + part) * 3
    tl.store(out, peak)
    tl.store(out + 1, total)
    tl.store(out + 2, ahead)


@triton.jit
def _nucleus_combine_kernel(verify_ptr, pending_ptr, parts_ptr, in_nucleus_ptr, verify_stride, threshold, K: tl.constexpr, SPLITS: tl.constexpr):
    round_index = tl.program_id(0)
    position = tl.program_id(1)
    row = verify_ptr + (round_index * K + position).to(tl.int64) * verify_stride
    own_logit = tl.load(row + tl.load(pending_ptr + round_index * (K - 1) + position)).to(tl.float32)
    parts = parts_ptr + (round_index * (K - 1) + position) * SPLITS * 3 + tl.arange(0, SPLITS) * 3
    part_peak = tl.load(parts)
    peak = tl.max(part_peak)
    scale = tl.where(part_peak > float("-inf"), libdevice.exp(part_peak - peak), 0.0)
    mass_ahead = tl.sum(tl.load(parts + 2) * scale) / tl.sum(tl.load(parts + 1) * scale)
    in_nucleus = (mass_ahead < threshold) | (own_logit >= peak)
    tl.store(in_nucleus_ptr + round_index * (K - 1) + position, in_nucleus.to(tl.int8))


def nucleus(verify_logits: torch.Tensor, n_vocab: int, pending: torch.Tensor, threshold: float, in_nucleus_out: torch.Tensor) -> None:
    """``in_nucleus_out[r, i]``: chained token ``pending[r, i]`` lies inside verify row ``r * k + i``'s nucleus, or is its top token."""
    n_rounds, chain = pending.shape
    splits = row_splits(n_rounds * chain, verify_logits.device, NUCLEUS_MAX_SPLITS) if os.environ.get(SPLIT_NUCLEUS_ENV, "1") != "0" else 1
    if splits > 1:
        _split_nucleus(verify_logits, n_vocab, pending, threshold, in_nucleus_out, splits)
        return
    _nucleus_kernel[(n_rounds, chain)](verify_logits, pending, in_nucleus_out, n_vocab, verify_logits.stride(0), threshold,
                                       K=chain + 1, BLOCK=NUCLEUS_BLOCK, num_warps=4)


def row_splits(num_rows: int, device: torch.device, max_splits: int) -> int:
    """Vocabulary slices per row (a power of two), so that a round end of a few rows still spreads a pass over the vocabulary across the SMs.
    A one-user round end read each row with one program on one SM: the nucleus statistics of k=4 took ~50 us. Slicing changes only the order
    of fp32 sums (``PLM_SPLIT_NUCLEUS=0``, ``PLM_SPLIT_SCAN=0``: one program a row)."""
    sms = _multiprocessors(device.index if device.index is not None else torch.cuda.current_device())
    return min(max_splits, triton.next_power_of_2(sms // num_rows + 1) // 2) if 0 < 2 * num_rows <= sms else 1


def _split_nucleus(verify_logits: torch.Tensor, n_vocab: int, pending: torch.Tensor, threshold: float, in_nucleus_out: torch.Tensor, splits: int) -> None:
    n_rounds, chain = pending.shape
    parts = torch.empty(n_rounds, chain, splits, 3, dtype=torch.float32, device=verify_logits.device)
    part_length = -(-n_vocab // (splits * NUCLEUS_SPLIT_BLOCK)) * NUCLEUS_SPLIT_BLOCK
    _nucleus_part_kernel[(n_rounds, chain, splits)](verify_logits, pending, parts, n_vocab, verify_logits.stride(0), part_length, K=chain + 1, SPLITS=splits,
                                                    BLOCK=NUCLEUS_SPLIT_BLOCK, num_warps=4)
    _nucleus_combine_kernel[(n_rounds, chain)](verify_logits, pending, parts, in_nucleus_out, verify_logits.stride(0), threshold, K=chain + 1, SPLITS=splits,
                                               num_warps=1)


@triton.jit
def _assignment_argmin_kernel(table_ptr, tokens_ptr, bias_ptr, sigma_ptr, n_items, M: tl.constexpr, BLOCK: tl.constexpr):
    problem = tl.program_id(0)
    item = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    valid = item < n_items
    target = tl.arange(0, M)
    token = tl.load(tokens_ptr + problem * M + target).to(tl.int64)
    bias = tl.load(bias_ptr + problem * M + target)
    cost = tl.load(table_ptr + token[:, None] * n_items + item[None, :], mask=valid[None, :], other=float("inf")).to(tl.float32) + bias[:, None]
    best = tl.argmin(cost, axis=0, tie_break_left=True)
    tl.store(sigma_ptr + problem.to(tl.int64) * n_items + item, best.to(tl.int64), mask=valid)


def assignment_argmin(table: torch.Tensor, tokens: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """``(table[tokens].float() + bias[:, :, None]).argmin(1)``: fp32 sums and the first minimum, as the reference."""
    n_problems, n_targets = tokens.shape
    n_items = table.shape[1]
    sigma = torch.empty(n_problems, n_items, dtype=torch.int64, device=table.device)
    block = 64
    _assignment_argmin_kernel[(n_problems, triton.cdiv(n_items, block))](table, tokens.contiguous(), bias.float().contiguous(), sigma, n_items,
                                                                          M=n_targets, BLOCK=block, num_warps=4)
    return sigma


@triton.jit
def _gather_rounds_kernel(slots_ptr, store_pending_ptr, store_base_t_ptr, store_draw_seed_ptr, aux_stream_ptr, pending_ptr, base_t_ptr, draw_seed_ptr, values_ptr,
                          stream_length, K: tl.constexpr, LANES: tl.constexpr):
    round_index = tl.program_id(0)
    lane = tl.arange(0, LANES)
    slot = tl.load(slots_ptr + round_index)
    chain = lane < K - 1
    tl.store(pending_ptr + round_index * (K - 1) + lane, tl.load(store_pending_ptr + slot * (K - 1) + lane, mask=chain), mask=chain)
    base_t = tl.load(store_base_t_ptr + slot)
    tl.store(base_t_ptr + round_index, base_t)
    tl.store(draw_seed_ptr + round_index, tl.load(store_draw_seed_ptr + slot))
    tl.store(values_ptr + round_index * K + lane, tl.load(aux_stream_ptr + (base_t + lane) % stream_length, mask=lane < K), mask=lane < K)


def gather_rounds(slots: torch.Tensor, store_pending: torch.Tensor, store_base_t: torch.Tensor, store_draw_seed: torch.Tensor, aux_stream: torch.Tensor,
                  pending_out: torch.Tensor, base_t_out: torch.Tensor, draw_seed_out: torch.Tensor, values_out: torch.Tensor) -> None:
    """Each round's chain, stream position and draw seed from its slot, and its verify rows' auxiliaries ``aux_stream[(base_t + i) % len]``."""
    n_rounds, k = values_out.shape
    _gather_rounds_kernel[(n_rounds,)](slots, store_pending, store_base_t, store_draw_seed, aux_stream, pending_out, base_t_out, draw_seed_out, values_out,
                                       aux_stream.shape[0], K=k, LANES=triton.next_power_of_2(k), num_warps=1)


@triton.jit
def _finish_rounds_kernel(verify_tokens_ptr, pending_ptr, in_nucleus_ptr, hyp_argmax_ptr, draw_seed_ptr, base_t_ptr, uniforms_ptr, cdf_ptr,
                          sampled_ptr, num_sampled_ptr, num_rejected_ptr, model_num_correct_ptr, num_correct_ptr, next_pending_ptr, next_base_t_ptr,
                          slots_ptr, store_pending_ptr, store_base_t_ptr,
                          table_size, K: tl.constexpr, WIDTH: tl.constexpr, USE_NUCLEUS: tl.constexpr, REAL_OUTCOME: tl.constexpr, LANES: tl.constexpr):
    round_index = tl.program_id(0)
    lane = tl.arange(0, LANES)
    chain = lane < K - 1
    pending = tl.load(pending_ptr + round_index * (K - 1) + lane, mask=chain, other=-1)
    verify = tl.load(verify_tokens_ptr + round_index * K + lane, mask=chain, other=-2)
    accepted = verify == pending
    if USE_NUCLEUS:
        accepted = accepted | (tl.load(in_nucleus_ptr + round_index * (K - 1) + lane, mask=chain, other=0) != 0)
    # cumprod(accepted).sum(): the number of leading accepted chain tokens.
    model_num_correct = tl.min(tl.where(chain & ~accepted, lane, K - 1)).to(tl.int64)
    tl.store(model_num_correct_ptr + round_index, model_num_correct)

    base_t = tl.load(base_t_ptr + round_index)
    if REAL_OUTCOME:
        num_correct = model_num_correct
    else:
        uniform = tl.load(uniforms_ptr + (tl.load(draw_seed_ptr + round_index) * 40503 + base_t * 7919) % table_size)
        # searchsorted(cdf, uniform, right=True) counts the cdf entries at or below the uniform.
        cdf = tl.load(cdf_ptr + lane, mask=lane < K, other=float("inf"))
        num_correct = tl.minimum(tl.sum((cdf <= uniform).to(tl.int64)), K - 1)
    tl.store(num_correct_ptr + round_index, num_correct)
    tl.store(next_base_t_ptr + round_index, base_t + num_correct + 1)
    slot = tl.load(slots_ptr + round_index)
    tl.store(store_base_t_ptr + slot, base_t + num_correct + 1)
    tl.store(num_sampled_ptr + round_index, (num_correct + 1).to(tl.int32))
    tl.store(num_rejected_ptr + round_index, (WIDTH - num_correct - 1).to(tl.int32))

    # A round emits at most k tokens, so its row of the output is k wide: the base's columns past k are always -1.
    verify_pick = tl.load(verify_tokens_ptr + round_index * K + num_correct)
    accepted_chain = tl.load(pending_ptr + round_index * (K - 1) + lane, mask=lane < num_correct, other=-1)
    tl.store(sampled_ptr + round_index * K + lane, tl.where(lane == num_correct, verify_pick, accepted_chain), mask=lane < K)
    block = tl.load(hyp_argmax_ptr + round_index * (K * K) + num_correct * K + 1 + lane, mask=chain)
    tl.store(next_pending_ptr + round_index * (K - 1) + lane, block, mask=chain)
    tl.store(store_pending_ptr + slot * (K - 1) + lane, block, mask=chain)


def finish_rounds(verify_tokens: torch.Tensor, pending: torch.Tensor, in_nucleus: torch.Tensor | None, hyp_argmax: torch.Tensor, draw_seed: torch.Tensor,
                  base_t: torch.Tensor, uniforms: torch.Tensor, cdf: torch.Tensor, outputs: dict[str, torch.Tensor], slots: torch.Tensor,
                  store_pending: torch.Tensor, store_base_t: torch.Tensor, real_outcome: bool) -> None:
    """One program per round: what ``RoundSampler._rounds`` computes after the verify decode, written into ``outputs``; each round's
    next chain and stream position also into the round states at its slot. ``real_outcome`` keeps the model's own count instead of the draw."""
    n_rounds, k = verify_tokens.shape
    width = k * k + k
    _finish_rounds_kernel[(n_rounds,)](verify_tokens, pending, in_nucleus if in_nucleus is not None else pending, hyp_argmax, draw_seed, base_t, uniforms, cdf,
                                       outputs["sampled"], outputs["num_sampled"], outputs["num_rejected"], outputs["model_num_correct"], outputs["num_correct"],
                                       outputs["next_pending"], outputs["next_base_t"], slots, store_pending, store_base_t, uniforms.shape[0],
                                       K=k, WIDTH=width, USE_NUCLEUS=in_nucleus is not None, REAL_OUTCOME=real_outcome, LANES=triton.next_power_of_2(k), num_warps=1)


__all__ = ["split_round_logits", "nucleus", "assignment_argmin", "gather_rounds", "finish_rounds"]
