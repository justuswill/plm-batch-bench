"""In-kernel timeline of FA4's SM90 main loop: %clock64 stamps per consumer warpgroup and KV block (diagnosis only).

    python scripts/diag/fa4_timeline.py timeline --cell 5:64:16384    # stamps, base and with the softmax token
    python scripts/diag/fa4_timeline.py bench --cell 5:64:16384       # no stamps: base vs softmax token, sustained, NVML clock/power

Thread 0 of each MMA warpgroup stamps seven points of every ``mma_one_n_block_intrawg_overlap`` call (one KV block) into a buffer
indexed by SM, warpgroup and KV block (blocks 0..63 of the last CTA that ran on the SM):
entry, turn (scheduler barrier passed), issued (QK and PV issued, turn handed over), qk_done, softmax_done, pv_done, exit.
It prints, per warpgroup, the mean cycles of each phase, the block period, and how the two warpgroups' softmax and GEMM windows overlap.
The probe variant "softmax token" adds a second pair of named barriers so the two warpgroups run their online softmax in turns
(the scheduler barrier only orders their GEMM issue); it changes no arithmetic.
"""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

STAMPS = ("entry", "turn", "issued", "qk_done", "softmax_done", "pv_done", "exit")
BLOCKS = 64
SMS = 132


SOFTMAX_TOKEN_BARRIER = 8  # FA4's NamedBarrierFwd uses ids 1-6


def make_variant(buffer: torch.Tensor, stamps: bool, softmax_token: bool, scheduler_barrier: bool = True) -> tuple[type, Any]:
    """The SM90 forward class with optional stamps and an optional softmax token that makes the two MMA warpgroups take turns in softmax."""
    import cutlass
    import cutlass.cute as cute
    from cutlass import const_expr
    from cutlass._mlir.dialects import llvm
    from cutlass.cute.nvgpu import warpgroup
    from cutlass.cutlass_dsl import T, dsl_user_op
    from quack import layout_utils

    from plm_batch_bench import fa4_prefix
    from vllm.vllm_flash_attn.cute import utils
    from vllm.vllm_flash_attn.cute.cache_utils import JITCache

    interface = fa4_prefix._patched_interface()
    base = getattr(interface, "_ptp_diag_base", fa4_prefix._CLASSES[False])
    interface._ptp_diag_base = base
    address = buffer.data_ptr()

    @dsl_user_op
    def clock64(*, loc: Any = None, ip: Any = None) -> cutlass.Int64:
        return cutlass.Int64(llvm.inline_asm(T.i64(), [], "mov.u64 $0, %clock64;", "=l", has_side_effects=True, is_align_stack=False,
                                             asm_dialect=llvm.AsmDialect.AD_ATT))

    class TimelineSm90(base):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.scheduler_barrier = scheduler_barrier

        def warp_scheduler_barrier_sync(self):
            if const_expr(self.scheduler_barrier):
                base.warp_scheduler_barrier_sync(self)

        def warp_scheduler_barrier_arrive(self):
            if const_expr(self.scheduler_barrier):
                base.warp_scheduler_barrier_arrive(self)

        @cute.jit
        def mma_init(self):
            if const_expr(self.scheduler_barrier):
                base.mma_init(self)
            if const_expr(softmax_token):
                if utils.canonical_warp_group_idx(sync=False) == 1:
                    cute.arch.barrier_arrive(barrier_id=SOFTMAX_TOKEN_BARRIER, number_of_threads=256)

        @cute.jit
        def softmax_turn(self, take: cutlass.Constexpr[bool]) -> None:
            if const_expr(softmax_token):
                wg = utils.canonical_warp_group_idx(sync=False) - 1
                if const_expr(take):
                    cute.arch.barrier(barrier_id=SOFTMAX_TOKEN_BARRIER + wg, number_of_threads=256)
                else:
                    cute.arch.barrier_arrive(barrier_id=SOFTMAX_TOKEN_BARRIER + 1 - wg, number_of_threads=256)

        @cute.jit
        def stamp(self, n_block: cutlass.Int32, slot: cutlass.Constexpr[int]) -> None:
            tidx = cute.arch.thread_idx()[0]
            if const_expr(stamps) and tidx % 128 == 0 and n_block < BLOCKS:
                wg = tidx // 128 - 1
                index = ((utils.smid() * 2 + wg) * BLOCKS + n_block) * len(STAMPS) + slot
                pointer = cute.make_ptr(cutlass.Int64, cutlass.Int64(address), cute.AddressSpace.gmem, assumed_align=8)
                cute.make_tensor(pointer, cute.make_layout((SMS * 2 * BLOCKS * len(STAMPS),)))[index] = clock64()

        @cute.jit
        def mma_one_n_block_intrawg_overlap(self, smem_pipe_read, n_block, mma_qk_fn, mma_pv_fn, pipeline_k, pipeline_v, acc_O, tOrP, smem_copy_params,
                                            softmax, seqlen, scores_scale=None, score_mod_fn=None, mask_fn=None, check_inf: cutlass.Constexpr = True):
            self.stamp(n_block, 0)
            smem_pipe_read_v = smem_pipe_read.clone()
            smem_pipe_read.advance()
            pipeline_k.consumer_wait(smem_pipe_read, pipeline_k.consumer_try_wait(smem_pipe_read))
            self.warp_scheduler_barrier_sync()
            self.stamp(n_block, 1)
            acc_S = mma_qk_fn(B_idx=smem_pipe_read.index, wg_wait=-1)
            pipeline_v.consumer_wait(smem_pipe_read_v, pipeline_v.consumer_try_wait(smem_pipe_read_v))
            mma_pv_fn(B_idx=smem_pipe_read_v.index, wg_wait=-1)
            self.warp_scheduler_barrier_arrive()
            self.stamp(n_block, 2)
            warpgroup.wait_group(1)
            self.stamp(n_block, 3)
            pipeline_k.consumer_release(smem_pipe_read)
            if const_expr(mask_fn is not None):
                mask_fn(acc_S=acc_S, n_block=n_block)
            self.softmax_turn(True)
            row_scale = softmax.online_softmax(acc_S, check_inf=check_inf)
            self.softmax_turn(False)
            self.stamp(n_block, 4)
            warpgroup.wait_group(0)
            self.stamp(n_block, 5)
            pipeline_v.consumer_release(smem_pipe_read_v)
            tOrP_acc = layout_utils.reshape_acc_to_frgA(acc_S)
            utils.cvt_f16(tOrP_acc, tOrP)
            softmax.rescale_O(acc_O, row_scale)
            self.stamp(n_block, 6)
            return smem_pipe_read

    return TimelineSm90, JITCache()


def activate(variant: tuple[type, Any]) -> None:
    from plm_batch_bench import fa4_prefix

    # prefix_roofline's ``128x128`` config runs FlashAttention 4's own softmax, the class under PTP_PREFIX_SOFTMAX=max.
    fa4_prefix._CLASSES[False], fa4_prefix._CACHES[False, False] = variant


def summarize(buffer: torch.Tensor) -> None:
    stamps = buffer.view(SMS, 2, BLOCKS, len(STAMPS)).cpu().long()
    phases = {name: [] for name in ("wait K+turn", "issue QK+PV", "QK wait", "softmax", "PV wait", "convert+rescale", "period")}
    softmax_overlap, gemm_wait_overlap = [], []
    for sm in range(SMS):
        for wg in range(2):
            rows = stamps[sm, wg]
            valid = [block for block in range(1, BLOCKS - 1) if (rows[block] > 0).all() and (rows[block + 1] > 0).all()]
            for block in valid:
                entry, turn, issued, qk_done, softmax_done, pv_done, exit_ = rows[block].tolist()
                phases["wait K+turn"].append(turn - entry)
                phases["issue QK+PV"].append(issued - turn)
                phases["QK wait"].append(qk_done - issued)
                phases["softmax"].append(softmax_done - qk_done)
                phases["PV wait"].append(pv_done - softmax_done)
                phases["convert+rescale"].append(exit_ - pv_done)
                # Blocks are processed in descending order: the next block of this warpgroup is block - 1.
                if (rows[block - 1] > 0).all():
                    phases["period"].append(rows[block - 1][0].item() - entry)
        for block in range(1, BLOCKS - 1):
            first, second = stamps[sm, 0, block].tolist(), stamps[sm, 1, block].tolist()
            if min(first) <= 0 or min(second) <= 0:
                continue
            softmax_overlap.append(max(0, min(first[4], second[4]) - max(first[3], second[3])))
            gemm_wait_overlap.append(max(0, min(first[3], second[3]) - max(first[2], second[2])))
    for name, values in phases.items():
        if values:
            print(f"{name:>16}: median {statistics.median(values):7.0f} cycles  mean {statistics.fmean(values):7.0f}")
    if softmax_overlap:
        print(f"softmax windows of the two warpgroups overlap: median {statistics.median(softmax_overlap):.0f} cycles per block")
        print(f"QK-wait windows of the two warpgroups overlap: median {statistics.median(gemm_wait_overlap):.0f} cycles per block")


def timeline(cell: dict, buffer: torch.Tensor, softmax_token: bool, repeats: int) -> None:
    from prefix_roofline import fa4_call

    activate(make_variant(buffer, True, softmax_token))
    call = fa4_call(cell, "128x128", 64 ** -0.5)
    buffer.zero_()
    for _ in range(repeats):
        call()
    torch.cuda.synchronize()
    print(f"softmax token {softmax_token}: clock64 cycles per KV block and warpgroup (stamps cost ~20%)")
    summarize(buffer)


def bench(cell: dict, buffer: torch.Tensor, seconds: float, repeats: int) -> None:
    """Base vs probe variants without stamps (softmax token; no scheduler barrier): output bits, then sustained µs, TB/s, clock, power."""
    import time

    from kernel_driver import NvmlSampler, graph_of
    from prefix_roofline import KV_BYTES_PER_TOKEN, fa4_call

    variants = {"base": make_variant(buffer, False, False), "token": make_variant(buffer, False, True),
                "nosched": make_variant(buffer, False, False, scheduler_barrier=False)}
    graphs, outputs = {}, {}
    for name, variant in variants.items():
        activate(variant)
        call = fa4_call(cell, "128x128", 64 ** -0.5)
        outputs[name] = [tensor.clone() for tensor in call()]
        graphs[name] = graph_of(call, 4)
    for name in variants:
        print(f"{name} vs base: max |out diff| %.3g, max |lse diff| %.3g" % tuple((outputs[name][i] - outputs["base"][i]).abs().max().item() for i in range(2)))
    kv_bytes = cell["users"] * cell["context"] * KV_BYTES_PER_TOKEN
    sampler = NvmlSampler(0.01)
    for repeat in range(repeats):
        for name, graph in graphs.items():
            replays = 0
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            with sampler:
                torch.cuda.synchronize()
                began = time.perf_counter()
                start.record()
                while time.perf_counter() - began < seconds:
                    for _ in range(8):
                        graph.replay()
                    replays += 8
                    torch.cuda.synchronize()
                end.record()
                torch.cuda.synchronize()
            per_call_us = 1e3 * start.elapsed_time(end) / (replays * 4 * cell["copies"])
            print(f"{name:>6} repeat {repeat}: {per_call_us:8.1f} us  {kv_bytes / per_call_us / 1e6:5.2f} TB/s  "
                  f"{sampler.median_power() * per_call_us / kv_bytes * 1e6:6.1f} pJ/KV-byte  {sampler.summary()}", flush=True)


def main() -> None:
    from prefix_roofline import build_cell

    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["timeline", "bench"])
    parser.add_argument("--cell", default="5:64:16384")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seconds", type=float, default=3.0)
    args = parser.parse_args()
    buffer = torch.zeros(SMS * 2 * BLOCKS * len(STAMPS), dtype=torch.int64, device="cuda")
    k, users, context = (int(part) for part in args.cell.split(":"))
    cell = build_cell(k, users, context, 128, torch.device("cuda"))
    print(f"cell {args.cell}")
    if args.mode == "timeline":
        for softmax_token in (False, True):
            timeline(cell, buffer, softmax_token, args.repeats)
    else:
        bench(cell, buffer, args.seconds, args.repeats)


if __name__ == "__main__":
    main()
