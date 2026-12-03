"""FlashAttention 4's SM90 forward with a max-free online softmax for the long-context prefix.

FlashAttention 4's softmax first reduces each row's maximum over a block (64 FMNMX and two quad shuffles a thread) before the
first exponential can issue, then rescales the output accumulator and row sums by that maximum's change (2 more exponentials,
34 FMUL). Softmax is invariant to the offset subtracted before the exponentials, so after the first block this kernel keeps each
row's offset fixed and exponentiates every block against it: no maximum, no rescale (k=5, 64 users at 16k, sustained: 862-896 ->
845-875 us a layer, -2..-3%; issue slots 42% -> 33%).

A block whose exponentials grow past ``OFFSET_LIMIT`` (keys scoring more than 14 log2-units above the offset) or overflow is
redone exactly as FlashAttention 4 does it: its QK GEMM is issued again and the usual online softmax moves the offset to the new
maximum and rescales the output and the row sums. The offset never exceeds the running maximum, so no exponential underflows
that would not have underflowed under it, and P stays within fp16 range. The decision is one barrier reduction per block across
the warpgroup, since all four warps must take the branch that re-issues the GEMM, and the K stage is released only after it.

``PTP_PREFIX_SOFTMAX=max`` runs FlashAttention 4's own softmax.
"""

from __future__ import annotations

import functools
import os
from typing import Any

ENV = "PTP_PREFIX_SOFTMAX"
OFFSET_LIMIT = 2.0 ** 14
# FlashAttention 4's SM90 forward uses named barriers 1-6; consumer warpgroup w (1-3) votes on barrier 7 + w.
VOTE_BARRIER_BASE = 7


def enabled() -> bool:
    return os.environ.get(ENV, "offset") == "offset"


@functools.cache
def offset_softmax_class(forward_class: type) -> type:
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Int32, const_expr
    from cutlass._mlir.dialects import llvm
    from cutlass.cute.nvgpu import warpgroup
    from cutlass.cutlass_dsl import T, dsl_user_op
    from quack import layout_utils

    from vllm.vllm_flash_attn.cute import utils

    @dsl_user_op
    def warpgroup_any(flag: Int32, barrier_id: Int32, *, loc: Any = None, ip: Any = None) -> Int32:
        return Int32(llvm.inline_asm(
            T.i32(), [Int32(flag).ir_value(loc=loc, ip=ip), Int32(barrier_id).ir_value(loc=loc, ip=ip)],
            "{\n.reg .pred p, q;\nsetp.ne.s32 p, $1, 0;\nbar.red.or.pred q, $2, 128, p;\nselp.s32 $0, 1, 0, q;\n}",
            "=r,r,r", has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT))

    class OffsetSoftmaxSm90(forward_class):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            # The overridden block step feeds P to the PV GEMM from registers only; the shared-memory P path would read a stale sP.
            if not self.mma_pv_is_rs:
                raise ValueError("the offset softmax needs mma_pv_is_rs=True")

        @cute.jit
        def mma_one_n_block_intrawg_overlap(self, smem_pipe_read: Any, n_block: Int32, mma_qk_fn: Any, mma_pv_fn: Any, pipeline_k: Any, pipeline_v: Any,
                                            acc_O: cute.Tensor, tOrP: cute.Tensor, smem_copy_params: Any, softmax: Any, seqlen: Any, scores_scale: Any = None,
                                            score_mod_fn: Any = None, mask_fn: Any = None, check_inf: cutlass.Constexpr = True) -> Any:
            smem_pipe_read_v = smem_pipe_read.clone()
            smem_pipe_read.advance()
            pipeline_k.consumer_wait(smem_pipe_read, pipeline_k.consumer_try_wait(smem_pipe_read))
            self.warp_scheduler_barrier_sync()
            acc_S = mma_qk_fn(B_idx=smem_pipe_read.index, wg_wait=-1)
            pipeline_v.consumer_wait(smem_pipe_read_v, pipeline_v.consumer_try_wait(smem_pipe_read_v))
            mma_pv_fn(B_idx=smem_pipe_read_v.index, wg_wait=-1)
            self.warp_scheduler_barrier_arrive()
            warpgroup.wait_group(1)
            self.scores_fixup(acc_S, n_block, seqlen, score_mod_fn, mask_fn)
            block_sum = self.exponentiate_at_offset(acc_S, softmax)
            if self.any_beyond_limit(block_sum) != 0:
                self.redo_at_new_maximum(acc_S, smem_pipe_read, n_block, mma_qk_fn, acc_O, softmax, seqlen, score_mod_fn, mask_fn, check_inf)
            else:
                softmax.row_sum.store(softmax.row_sum.load() + block_sum.load())
            warpgroup.wait_group(0)
            pipeline_v.consumer_release(smem_pipe_read_v)
            pipeline_k.consumer_release(smem_pipe_read)
            utils.cvt_f16(layout_utils.reshape_acc_to_frgA(acc_S), tOrP)
            return smem_pipe_read

        @cute.jit
        def exponentiate_at_offset(self, acc_S: cute.Tensor, softmax: Any) -> cute.Tensor:
            """Overwrites the block's scores with exp2(score * scale_log2 - offset) and returns each row's sum of them."""
            acc_S_mn = layout_utils.reshape_acc_to_mn(acc_S)
            block_sum = cute.make_rmem_tensor_like(softmax.row_sum, Float32)
            for r in cutlass.range_constexpr(cute.size(softmax.row_max)):
                offset = softmax.row_max[r] * softmax.scale_log2
                row_exp = cute.math.exp2(acc_S_mn[r, None].load() * softmax.scale_log2 - offset, fastmath=True)
                block_sum[r] = utils.fadd_reduce(row_exp, init_val=None, arch=80)
                acc_S_mn[r, None].store(row_exp)
            return block_sum

        @cute.jit
        def scores_fixup(self, acc_S: cute.Tensor, n_block: Int32, seqlen: Any, score_mod_fn: Any, mask_fn: Any) -> None:
            if const_expr(score_mod_fn is not None):
                score_mod_fn(acc_S, n_block=n_block, seqlen=seqlen)
            if const_expr(mask_fn is not None):
                mask_fn(acc_S=acc_S, n_block=n_block)

        @cute.jit
        def any_beyond_limit(self, block_sum: cute.Tensor) -> Int32:
            # One sum over the rows also catches inf and NaN, which fail the comparison.
            total = block_sum.load().reduce(cute.ReductionOp.ADD, Float32.zero, 0)
            beyond = Int32(0) if total < OFFSET_LIMIT else Int32(1)
            return warpgroup_any(beyond, VOTE_BARRIER_BASE + utils.canonical_warp_group_idx(sync=False))

        @cute.jit
        def redo_at_new_maximum(self, acc_S: cute.Tensor, smem_pipe_read: Any, n_block: Int32, mma_qk_fn: Any, acc_O: cute.Tensor, softmax: Any,
                                seqlen: Any, score_mod_fn: Any, mask_fn: Any, check_inf: cutlass.Constexpr) -> None:
            exact_S = mma_qk_fn(B_idx=smem_pipe_read.index, wg_wait=0)
            self.scores_fixup(exact_S, n_block, seqlen, score_mod_fn, mask_fn)
            row_scale = softmax.online_softmax(exact_S, check_inf=check_inf)
            softmax.rescale_O(acc_O, row_scale)
            acc_S.store(exact_S.load())

    return OffsetSoftmaxSm90


__all__ = ["enabled", "offset_softmax_class"]
