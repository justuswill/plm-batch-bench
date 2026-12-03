"""Experimental consumer schedules of FlashAttention 4's SM90 prefix kernel (round 5, track fa4sched), as diagnostic subclasses of the
plugin's kernel class; ``fa4_schedules.py`` A/Bs them. None of them is faster under the GH200's power cap (see the round-5 result).

A schedule is ``vllm`` (the plugin's kernel) or ``pipelined`` / ``grouped`` followed by ``-option`` tokens:

- ``pipelined``: each MMA warpgroup issues S_{j-1} = Q K_{j-1}^T right after O += P_{j+1} V_{j+1} and before the softmax of block j, into a
  second S accumulator, so the softmax never waits for a QK GEMM (vLLM's intra-warpgroup overlap issues S_j with PV_{j+1} and waits for it).
  O is rescaled at the start of the next step, once no GEMM is in flight, and the next block's QK is issued even past the last block (into a
  result nobody reads): ptxas serializes every wgmma of the kernel (C7515) when a non-wgmma instruction writes an accumulator while a wgmma
  is outstanding, or when a wgmma sits under a branch. Options: ``3stage`` (three K/V stages), ``nosched`` (no warp-scheduler barrier
  between the two MMA warpgroups).
- ``grouped`` (tile 256x128): two 128-row m-blocks of one KV head per CTA on the two MMA warpgroups, computed from each K/V block the CTA
  loads, so a round of more than 128 packed rows (k=7: 224, k=10: 440) stages its KV once per two m-blocks; vLLM's schedule per half.
- probes that drop work (wrong results; energy bounds): ``nosum``, ``norescale``, ``halfexp``, ``nomax`` (softmax), ``nopv``, ``noqk``
  (GEMMs), ``double`` (every GEMM and softmax twice per K/V block).
"""

from __future__ import annotations

from functools import partial
from typing import Any, Callable

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, const_expr
from cutlass.cute.nvgpu import warpgroup
from quack import layout_utils, sm90_utils

from plm_batch_bench import fa4_prefix
from vllm.vllm_flash_attn.cute import utils
from vllm.vllm_flash_attn.cute.cache_utils import JITCache
from vllm.vllm_flash_attn.cute.mask import AttentionMask
from vllm.vllm_flash_attn.cute.softmax import Softmax

OPTIONS = ("3stage", "nosched", "qreg", "nosum", "norescale", "halfexp", "nomax", "nopv", "noqk", "double")
_VARIANTS: dict[str, tuple[type, Any]] = {}

GROUP_HALF_ROWS = 128


class PipelinedQkMma:
    """Mixin for FlashAttentionForwardSm90: ``pipelined_mma`` replaces ``mma`` for paged, non-causal, two-warpgroup tiles."""

    @cute.jit
    def pipelined_mma(self, tiled_mma_qk: cute.TiledMma, tiled_mma_pv: cute.TiledMma, mO: cute.Tensor, mLSE: Any, sQ: cute.Tensor, sK: cute.Tensor,
                      sVt: cute.Tensor, sO: cute.Tensor, pipeline_k: Any, pipeline_v: Any, pipeline_q: Any, gmem_tiled_copy_O: cute.TiledCopy, tma_atom_O: Any,
                      tidx: Int32, softmax_scale_log2: Float32, softmax_scale: Any, block_info: Any, SeqlenInfoCls: Callable, AttentionMaskCls: Callable,
                      TileSchedulerCls: Callable, aux_data: Any, fastdiv_mods: Any, num_splits: Int32) -> None:
        from cutlass import pipeline

        warp_group_idx = cute.arch.make_warp_uniform(tidx // self.num_threads_per_warp_group)
        warp_group_thread_layout = cute.make_layout(self.num_wg_mma, stride=self.num_threads_per_warp_group)
        thr_mma_qk = tiled_mma_qk.get_slice(tidx)
        wg_mma_qk = tiled_mma_qk.get_slice(warp_group_thread_layout(warp_group_idx))
        wg_mma_pv = tiled_mma_pv.get_slice(warp_group_thread_layout(warp_group_idx))
        acc_S_first, tSrQ, tSrK = sm90_utils.partition_fragment_ABC(wg_mma_qk, (self.tile_m, self.tile_n, self.tile_hdim), sQ, sK)
        acc_S_second = cute.make_fragment_like(acc_S_first)
        acc_O, tOrP, tOrVt = sm90_utils.partition_fragment_ABC(wg_mma_pv, (self.tile_m, self.tile_hdimv, self.tile_n), None, sVt)
        if const_expr("qreg" in self.schedule.split("-")):
            tiled_mma_qk, tSrQ, load_q = self.q_in_registers(tiled_mma_qk, sQ, tidx, warp_group_idx)
        fragments = (tSrQ, tSrK, tOrP, tOrVt)
        self.mma_init()
        q_consumer_phase = Int32(0)
        kv_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_stages)
        tile_scheduler = TileSchedulerCls()
        work_tile = tile_scheduler.initial_work_tile_info()
        softmax = Softmax.create(softmax_scale_log2, num_rows=acc_O.shape[0][0] * acc_O.shape[1], softmax_scale=softmax_scale)
        while work_tile.is_valid_tile:
            m_block, head_idx, batch_idx, split_idx = work_tile.tile_idx
            seqlen = SeqlenInfoCls(batch_idx)
            mask = AttentionMaskCls(seqlen)
            n_block_min, n_block_max = block_info.get_n_block_min_max(seqlen, m_block, split_idx, num_splits)
            pipeline_q.consumer_wait_w_index_phase(0, q_consumer_phase)
            if const_expr("qreg" in self.schedule.split("-")):
                load_q()
            kv_consumer_state = self.pipelined_mainloop(tiled_mma_qk, tiled_mma_pv, fragments, acc_S_first, acc_S_second, acc_O, softmax, pipeline_k, pipeline_v,
                                                        kv_consumer_state, mask, thr_mma_qk, batch_idx, head_idx, m_block, n_block_min, n_block_max,
                                                        aux_data, fastdiv_mods)
            pipeline_q.consumer_release_w_index(0)
            q_consumer_phase ^= 1
            row_scale = softmax.finalize()
            softmax.rescale_O(acc_O, row_scale)
            if const_expr(self.is_split_kv):
                if n_block_min >= n_block_max:
                    acc_O.fill(Float32(0.0))
                    softmax.row_sum.fill(-Float32.inf)
            self.epilogue(acc_O, softmax.row_sum, mO, mLSE, sO, seqlen, gmem_tiled_copy_O, tma_atom_O, tiled_mma_pv, tidx, m_block, head_idx, batch_idx,
                          split_idx)
            tile_scheduler.advance_to_next_work()
            work_tile = tile_scheduler.get_current_work()

    def q_in_registers(self, tiled_mma_qk: cute.TiledMma, sQ: cute.Tensor, tidx: Int32, warp_group_idx: Int32) -> tuple:
        """The QK GEMM with Q as a register operand (RS), loaded once per tile with ldmatrix: each block's QK then reads only K from smem."""
        import cutlass.utils.hopper_helpers as sm90_utils_basic
        from quack import copy_utils

        tiled_mma_rs = sm90_utils_basic.make_trivial_tiled_mma(self.dtype, self.dtype, warpgroup.OperandMajorMode.K, warpgroup.OperandMajorMode.K, Float32,
                                                               atom_layout_mnk=(self.tile_m // 64, 1, 1), tiler_mn=(64, self.tile_n),
                                                               a_source=warpgroup.OperandSource.RMEM)
        warp_group_thread_layout = cute.make_layout(self.num_wg_mma, stride=self.num_threads_per_warp_group)
        wg_mma = tiled_mma_rs.get_slice(warp_group_thread_layout(warp_group_idx))
        tSrQ = wg_mma.make_fragment_A(wg_mma.partition_shape_A((self.tile_m, self.tile_hdim)))
        smem_tiled_copy = cute.make_tiled_copy_A(copy_utils.get_smem_load_atom(self.dtype, False), tiled_mma_rs)
        thr_copy = smem_tiled_copy.get_slice(tidx)
        source, destination = thr_copy.partition_S(sQ), thr_copy.retile(tSrQ)
        return tiled_mma_rs, tSrQ, partial(cute.copy, smem_tiled_copy, source, destination)

    @cute.jit
    def pipelined_mainloop(self, tiled_mma_qk: cute.TiledMma, tiled_mma_pv: cute.TiledMma, fragments: tuple, acc_S_first: cute.Tensor,
                           acc_S_second: cute.Tensor, acc_O: cute.Tensor, softmax: Softmax, pipeline_k: Any, pipeline_v: Any, kv_state: Any, mask: Any,
                           thr_mma_qk: Any, batch_idx: Int32, head_idx: Int32, m_block: Int32, n_block_min: Int32, n_block_max: Int32, aux_data: Any,
                           fastdiv_mods: Any):
        tSrQ, tSrK, tOrP, tOrVt = fragments

        mask_block = partial(mask.apply_mask, batch_idx=batch_idx, head_idx=head_idx, m_block=m_block, thr_mma=thr_mma_qk, mask_causal=False,
                             mask_mod=self.mask_mod, aux_data=aux_data, fastdiv_mods=fastdiv_mods)

        # Block n_block_max - 1: its S, and the next block's S issued before its softmax.
        acc_O.fill(0.0)
        pipeline_k.consumer_wait(kv_state, pipeline_k.consumer_try_wait(kv_state))
        issue_qk = partial(sm90_utils.gemm, tiled_mma_qk, tCrA=tSrQ, zero_init=True, wg_wait=-1)
        issue_qk(acc=acc_S_first, tCrB=tSrK[None, None, None, kv_state.index])
        next_state = kv_state.clone()
        next_state.advance()
        has_next = n_block_max - 1 > n_block_min
        if has_next:
            pipeline_k.consumer_wait(next_state, pipeline_k.consumer_try_wait(next_state))
        issue_qk(acc=acc_S_second, tCrB=tSrK[None, None, None, self.stage_or_current(has_next, next_state, kv_state)])
        warpgroup.wait_group(1)
        pipeline_k.consumer_release(kv_state)
        mask_block(acc_S_first, n_block=n_block_max - 1, mask_seqlen=True)
        pending_scale = self.online_softmax(softmax, acc_S_first, is_first=True)
        utils.cvt_f16(layout_utils.reshape_acc_to_frgA(acc_S_first), tOrP)

        step = (tiled_mma_qk, tiled_mma_pv, fragments, acc_O, softmax, pending_scale, pipeline_k, pipeline_v, mask_block)
        # Blocks n_block_max - 2 .. n_block_min, two per iteration so the two S accumulators keep fixed registers.
        middle_blocks = cutlass.max(n_block_max - 1 - n_block_min, 0)
        for pair in cutlass.range(middle_blocks // 2, unroll=1):
            n_block = n_block_max - 2 - 2 * pair
            kv_state = self.block_step(n_block, n_block_min, kv_state, acc_S_second, acc_S_first, step)
            kv_state = self.block_step(n_block - 1, n_block_min, kv_state, acc_S_first, acc_S_second, step)
        if middle_blocks % 2 == 1:
            kv_state = self.block_step(n_block_min, n_block_min, kv_state, acc_S_second, acc_S_first, step)
        warpgroup.wait_group(0)
        self.rescale_O(softmax, acc_O, pending_scale)
        pipeline_v.consumer_wait(kv_state, pipeline_v.consumer_try_wait(kv_state))
        sm90_utils.gemm(tiled_mma_pv, acc_O, tOrP, tOrVt[None, None, None, kv_state.index], zero_init=False, wg_wait=0)
        pipeline_v.consumer_release(kv_state)
        kv_state.advance()
        return kv_state

    @cute.jit
    def stage_or_current(self, has_block: cutlass.Boolean, block_state: Any, current_state: Any) -> Int32:
        """The K stage of the next block, or (past the last block) the current one: a QK GEMM with nothing to compute is still issued, into a
        result nobody reads, because a wgmma under a branch makes ptxas serialize every wgmma of the kernel."""
        return current_state.index + Int32(has_block) * (block_state.index - current_state.index)

    @cute.jit
    def block_step(self, n_block: Int32, n_block_min: Int32, v_state: Any, acc_S: cute.Tensor, acc_S_next: cute.Tensor, step: tuple) -> Any:
        """O += P_{n_block+1} V, issue S_{n_block-1}, softmax of S_{n_block} (issued one step earlier); returns the state of n_block's stage.

        O is rescaled at the start of the next step, once no GEMM is in flight: ptxas serializes every wgmma when a non-wgmma instruction
        writes an accumulator while one is outstanding.
        """
        tiled_mma_qk, tiled_mma_pv, fragments, acc_O, softmax, pending_scale, pipeline_k, pipeline_v, mask_block = step
        tSrQ, tSrK, tOrP, tOrVt = fragments
        k_state = v_state.clone()
        k_state.advance()
        following_state = k_state.clone()
        following_state.advance()
        warpgroup.wait_group(0)
        pipeline_k.consumer_release(k_state)
        self.rescale_O(softmax, acc_O, pending_scale)
        pipeline_v.consumer_wait(v_state, pipeline_v.consumer_try_wait(v_state))
        has_following = n_block > n_block_min
        if has_following:
            pipeline_k.consumer_wait(following_state, pipeline_k.consumer_try_wait(following_state))
        self.warp_scheduler_barrier_sync()
        if const_expr("nopv" in self.schedule.split("-")):
            warpgroup.commit_group()
        else:
            if const_expr("double" in self.schedule.split("-")):
                sm90_utils.gemm(tiled_mma_pv, acc_O, tOrP, tOrVt[None, None, None, v_state.index], zero_init=False, wg_wait=-1)
                sm90_utils.gemm(tiled_mma_qk, acc_S_next, tSrQ, tSrK[None, None, None, self.stage_or_current(has_following, following_state, k_state)],
                                zero_init=True, wg_wait=-1)
                warpgroup.wait_group(0)
            sm90_utils.gemm(tiled_mma_pv, acc_O, tOrP, tOrVt[None, None, None, v_state.index], zero_init=False, wg_wait=-1)
        if const_expr("noqk" in self.schedule.split("-")):
            warpgroup.commit_group()
        else:
            sm90_utils.gemm(tiled_mma_qk, acc_S_next, tSrQ, tSrK[None, None, None, self.stage_or_current(has_following, following_state, k_state)],
                            zero_init=True, wg_wait=-1)
        self.warp_scheduler_barrier_arrive()
        mask_block(acc_S, n_block=n_block, mask_seqlen=False)
        pending_scale.store(self.online_softmax(softmax, acc_S).load())
        if const_expr("double" in self.schedule.split("-")):
            pending_scale.store(self.online_softmax(softmax, acc_S).load())
        warpgroup.wait_group(1)
        pipeline_v.consumer_release(v_state)
        utils.cvt_f16(layout_utils.reshape_acc_to_frgA(acc_S), tOrP)
        return k_state

    @cute.jit
    def grouped_mma(self, tiled_mma_qk: cute.TiledMma, tiled_mma_pv: cute.TiledMma, mO: cute.Tensor, mLSE: Any, sQ: cute.Tensor, sK: cute.Tensor,
                    sVt: cute.Tensor, sO: cute.Tensor, pipeline_k: Any, pipeline_v: Any, pipeline_q: Any, gmem_tiled_copy_O: cute.TiledCopy, tma_atom_O: Any,
                    tidx: Int32, softmax_scale_log2: Float32, softmax_scale: Any, block_info: Any, SeqlenInfoCls: Callable, TileSchedulerCls: Callable,
                    aux_data: Any, fastdiv_mods: Any, num_splits: Int32) -> None:
        """Two 128-row m-blocks of one KV head per CTA (tile_m 256): both are computed from each K/V block the CTA loads, so the KV of a
        round with more than 128 packed rows (k=7: 224, k=10: 440) is read and staged once per two m-blocks instead of once per m-block."""
        from cutlass import pipeline

        half_m = GROUP_HALF_ROWS
        warp_group_idx = cute.arch.make_warp_uniform(tidx // self.num_threads_per_warp_group)
        warp_group_thread_layout = cute.make_layout(self.num_wg_mma, stride=self.num_threads_per_warp_group)
        thr_mma_qk = tiled_mma_qk.get_slice(tidx)
        wg_mma_qk = tiled_mma_qk.get_slice(warp_group_thread_layout(warp_group_idx))
        wg_mma_pv = tiled_mma_pv.get_slice(warp_group_thread_layout(warp_group_idx))
        tSrQ = tuple(sm90_utils.partition_fragment_ABC(wg_mma_qk, (half_m, self.tile_n, self.tile_hdim), cute.local_tile(sQ, (half_m, self.tile_hdim), (half, 0)),
                                                       sK)[1] for half in range(2))
        tSrK = sm90_utils.partition_fragment_ABC(wg_mma_qk, (half_m, self.tile_n, self.tile_hdim), cute.local_tile(sQ, (half_m, self.tile_hdim), (0, 0)), sK)[2]
        acc_O_first, tOrP, tOrVt = sm90_utils.partition_fragment_ABC(wg_mma_pv, (half_m, self.tile_hdimv, self.tile_n), None, sVt)
        acc_O = (acc_O_first, cute.make_fragment_like(acc_O_first))
        acc_O_tile = cute.make_rmem_tensor(wg_mma_pv.partition_shape_C((self.tile_m, self.tile_hdimv)), Float32)
        fragments = (tSrQ, tSrK, tOrP, tOrVt)
        self.mma_init()
        q_consumer_phase = Int32(0)
        kv_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_stages)
        tile_scheduler = TileSchedulerCls()
        work_tile = tile_scheduler.initial_work_tile_info()
        rows = acc_O_first.shape[0][0] * acc_O_first.shape[1]
        softmaxes = tuple(Softmax.create(softmax_scale_log2, num_rows=rows, softmax_scale=softmax_scale) for _ in range(2))
        lse_tile = cute.make_rmem_tensor(2 * rows, Float32)
        while work_tile.is_valid_tile:
            m_block, head_idx, batch_idx, split_idx = work_tile.tile_idx
            seqlen = SeqlenInfoCls(batch_idx)
            mask = AttentionMask(half_m, self.tile_n, seqlen, qhead_per_kvhead_packgqa=self.qhead_per_kvhead if const_expr(self.pack_gqa) else 1)
            mask_block = partial(mask.apply_mask, batch_idx=batch_idx, head_idx=head_idx, m_block=m_block, thr_mma=thr_mma_qk, mask_causal=False,
                                 mask_mod=self.mask_mod, aux_data=aux_data, fastdiv_mods=fastdiv_mods)
            n_block_min, n_block_max = block_info.get_n_block_min_max(seqlen, m_block, split_idx, num_splits)
            pipeline_q.consumer_wait_w_index_phase(0, q_consumer_phase)
            kv_consumer_state = self.grouped_mainloop(tiled_mma_qk, tiled_mma_pv, fragments, acc_O, softmaxes, pipeline_k, pipeline_v, kv_consumer_state,
                                                      mask_block, n_block_min, n_block_max)
            pipeline_q.consumer_release_w_index(0)
            q_consumer_phase ^= 1
            for half in cutlass.range_constexpr(2):
                softmaxes[half].rescale_O(acc_O[half], softmaxes[half].finalize())
                if const_expr(self.is_split_kv):
                    if n_block_min >= n_block_max:
                        acc_O[half].fill(Float32(0.0))
                        softmaxes[half].row_sum.fill(-Float32.inf)
            self.join_halves(acc_O, softmaxes, acc_O_tile, lse_tile)
            self.epilogue(acc_O_tile, lse_tile, mO, mLSE, sO, seqlen, gmem_tiled_copy_O, tma_atom_O, tiled_mma_pv, tidx, m_block, head_idx, batch_idx,
                          split_idx)
            tile_scheduler.advance_to_next_work()
            work_tile = tile_scheduler.get_current_work()

    @cute.jit
    def join_halves(self, acc_O: tuple, softmaxes: tuple, acc_O_tile: cute.Tensor, lse_tile: cute.Tensor) -> None:
        """Both halves' O and LSE in the layout of a 256-row accumulator (rows ordered row-in-atom first, then m-block), for vLLM's epilogue."""
        tile_mn = layout_utils.reshape_acc_to_mn(acc_O_tile)
        for half in cutlass.range_constexpr(2):
            half_mn = layout_utils.reshape_acc_to_mn(acc_O[half])
            rows = cute.size(half_mn, mode=[0])
            for row in cutlass.range_constexpr(rows):
                lse_tile[row + rows * half] = softmaxes[half].row_sum[row]
                for col in cutlass.range_constexpr(cute.size(half_mn, mode=[1])):
                    tile_mn[row + rows * half, col] = half_mn[row, col]

    @cute.jit
    def grouped_mainloop(self, tiled_mma_qk: cute.TiledMma, tiled_mma_pv: cute.TiledMma, fragments: tuple, acc_O: tuple, softmaxes: tuple, pipeline_k: Any,
                         pipeline_v: Any, kv_state: Any, mask_block: Callable, n_block_min: Int32, n_block_max: Int32) -> Any:
        tSrQ, tSrK, tOrP, tOrVt = fragments
        unit = partial(self.grouped_unit, tiled_mma_qk, tiled_mma_pv, fragments, acc_O, softmaxes, pipeline_k, pipeline_v, mask_block)
        acc_O[0].fill(0.0)
        acc_O[1].fill(0.0)
        pipeline_k.consumer_wait(kv_state, pipeline_k.consumer_try_wait(kv_state))
        acc_S = sm90_utils.gemm_zero_init(tiled_mma_qk, (GROUP_HALF_ROWS, self.tile_n), tSrQ[0], tSrK, B_idx=kv_state.index, wg_wait=0)
        mask_block(acc_S, n_block=n_block_max - 1, mask_seqlen=True)
        self.online_softmax(softmaxes[0], acc_S, is_first=True)
        utils.cvt_f16(layout_utils.reshape_acc_to_frgA(acc_S), tOrP)
        unit(n_block_max - 1, kv_state, kv_state, 1, True)
        for i in cutlass.range(n_block_max - 1 - n_block_min, unroll=1):
            n_block = n_block_max - 2 - i
            k_state = kv_state.clone()
            k_state.advance()
            unit(n_block, k_state, kv_state, 0, False)
            unit(n_block, k_state, k_state, 1, False)
            kv_state = k_state
        pipeline_v.consumer_wait(kv_state, pipeline_v.consumer_try_wait(kv_state))
        sm90_utils.gemm(tiled_mma_pv, acc_O[1], tOrP, tOrVt[None, None, None, kv_state.index], zero_init=False, wg_wait=0)
        pipeline_v.consumer_release(kv_state)
        kv_state.advance()
        return kv_state

    @cute.jit
    def grouped_unit(self, tiled_mma_qk: cute.TiledMma, tiled_mma_pv: cute.TiledMma, fragments: tuple, acc_O: tuple, softmaxes: tuple, pipeline_k: Any,
                     pipeline_v: Any, mask_block: Callable, n_block: Int32, k_state: Any, v_state: Any, half: cutlass.Constexpr[int],
                     is_first: cutlass.Constexpr[bool]) -> None:
        """S of (n_block, half) with O += P V of the unit before it (the other half: of the previous block for half 0, of this block for half 1),
        in vLLM's intra-warpgroup overlap; K is released after half 1's QK, V after half 1's PV."""
        tSrQ, tSrK, tOrP, tOrVt = fragments
        pipeline_v.consumer_wait(v_state, pipeline_v.consumer_try_wait(v_state))
        if const_expr(half == 0):
            pipeline_k.consumer_wait(k_state, pipeline_k.consumer_try_wait(k_state))
        self.warp_scheduler_barrier_sync()
        acc_S = sm90_utils.gemm_zero_init(tiled_mma_qk, (GROUP_HALF_ROWS, self.tile_n), tSrQ[half], tSrK, B_idx=k_state.index, wg_wait=-1)
        sm90_utils.gemm(tiled_mma_pv, acc_O[1 - half], tOrP, tOrVt[None, None, None, v_state.index], zero_init=False, wg_wait=-1)
        self.warp_scheduler_barrier_arrive()
        warpgroup.wait_group(1)
        if const_expr(half == 1):
            pipeline_k.consumer_release(k_state)
        mask_block(acc_S, n_block=n_block, mask_seqlen=is_first)
        row_scale = self.online_softmax(softmaxes[half], acc_S, is_first=is_first)
        warpgroup.wait_group(0)
        if const_expr(half == 0):
            pipeline_v.consumer_release(v_state)
        utils.cvt_f16(layout_utils.reshape_acc_to_frgA(acc_S), tOrP)
        if const_expr(not is_first):
            softmaxes[half].rescale_O(acc_O[half], row_scale)

    @cute.jit
    def online_softmax(self, softmax: Softmax, acc_S: cute.Tensor, is_first: cutlass.Constexpr[bool] = False) -> cute.Tensor:
        """vLLM's online softmax, with probe options that drop part of its work (wrong results; energy and time bounds only)."""
        probes = self.schedule.split("-")
        acc_S_mn = layout_utils.reshape_acc_to_mn(acc_S)
        row_scale = cute.make_fragment_like(softmax.row_max, Float32)
        for r in cutlass.range(cute.size(softmax.row_max), unroll_full=True):
            acc_S_row = acc_S_mn[r, None].load()
            if const_expr("nomax" in probes and not is_first):
                row_max_cur = softmax.row_max[r]
            else:
                row_max_cur = utils.fmax_reduce(acc_S_row, init_val=softmax.row_max[r] if const_expr(not is_first) else None, arch=80)
                row_max_cur = cute.arch.warp_reduction_max(row_max_cur, threads_in_group=4)
            row_max_prev = softmax.row_max[r]
            softmax.row_max[r] = row_max_cur
            row_max_cur = 0.0 if row_max_cur == -Float32.inf else row_max_cur
            row_max_cur_scaled = row_max_cur * softmax.scale_log2
            exponents = cute.make_rmem_tensor(acc_S_row.shape, Float32)
            exponents.store(acc_S_row * softmax.scale_log2 - row_max_cur_scaled)
            for i in cutlass.range_constexpr(cute.size(exponents)):
                if const_expr("halfexp" not in probes or i % 2 == 0):
                    exponents[i] = cute.math.exp2(exponents[i], fastmath=True)
            acc_S_row_exp = exponents.load()
            previous_sum = Float32(0.0)
            if const_expr(is_first):
                row_scale[r] = 1.0
            else:
                row_scale[r] = cute.math.exp2((row_max_prev - row_max_cur) * softmax.scale_log2, fastmath=True)
                previous_sum = softmax.row_sum[r] * row_scale[r]
            if const_expr("nosum" in probes and not is_first):
                softmax.row_sum[r] = previous_sum
            else:
                softmax.row_sum[r] = utils.fadd_reduce(acc_S_row_exp, init_val=previous_sum, arch=80)
            acc_S_mn[r, None].store(acc_S_row_exp)
        return row_scale

    @cute.jit
    def rescale_O(self, softmax: Softmax, acc_O: cute.Tensor, row_scale: cute.Tensor) -> None:
        if const_expr("norescale" not in self.schedule.split("-")):
            softmax.rescale_O(acc_O, row_scale)


def supports(kernel: Any, learnable_sink: Any, blocksparse_tensors: Any) -> bool:
    return (kernel.tile_m in (128, 2 * GROUP_HALF_ROWS) and kernel.intra_wg_overlap and kernel.mma_pv_is_rs and not kernel.is_causal and not kernel.is_local
            and kernel.score_mod is None and kernel.tile_hdimv <= 128 and learnable_sink is None and blocksparse_tensors is None
            and kernel._mDynamicCausal is None)


def activate(schedule: str) -> None:
    """Make fa4_prefix.forward (pdl=False) run ``schedule``; each schedule keeps its own compiled kernels."""
    if not _VARIANTS:
        fa4_prefix._patched_interface()
        _VARIANTS["vllm"] = (fa4_prefix._CLASSES[False], fa4_prefix._CACHES[False, False])
    if schedule not in _VARIANTS:
        _VARIANTS[schedule] = (variant_class(_VARIANTS["vllm"][0], schedule), JITCache())
    # prefix_roofline's ``<m>x<n>`` configs run FlashAttention 4's own softmax, the class under PTP_PREFIX_SOFTMAX=max.
    fa4_prefix._CLASSES[False], fa4_prefix._CACHES[False, False] = _VARIANTS[schedule]


def variant_class(base: type, schedule: str) -> type:
    kind, *options = schedule.split("-")
    assert kind in ("pipelined", "grouped") and set(options) <= set(OPTIONS), schedule

    class Variant(PipelinedQkMma, base):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.schedule = schedule
            assert (self.tile_m == 2 * GROUP_HALF_ROWS) == (kind == "grouped"), "grouped runs 256-row tiles, pipelined 128-row tiles"
            if "3stage" in options:
                self.num_stages = 3

        def _get_tiled_mma(self) -> Any:
            tile_m = self.tile_m
            self.tile_m = min(tile_m, GROUP_HALF_ROWS)
            try:
                return base._get_tiled_mma(self)
            finally:
                self.tile_m = tile_m

        def warp_scheduler_barrier_sync(self) -> None:
            if const_expr("nosched" not in options):
                base.warp_scheduler_barrier_sync(self)

        def warp_scheduler_barrier_arrive(self) -> None:
            if const_expr("nosched" not in options):
                base.warp_scheduler_barrier_arrive(self)

        @cute.jit
        def mma_init(self) -> None:
            if const_expr("nosched" not in options):
                base.mma_init(self)

        @cute.jit
        def mma(self, tiled_mma_qk, tiled_mma_pv, mO, mLSE, sQ, sK, sVt, sP, sO, learnable_sink, pipeline_k, pipeline_v, pipeline_q, gmem_tiled_copy_O,
                tma_atom_O, tidx, softmax_scale_log2, softmax_scale, block_info, SeqlenInfoCls, AttentionMaskCls, TileSchedulerCls, blocksparse_tensors,
                aux_data, fastdiv_mods=None, num_splits=1) -> None:
            assert supports(self, learnable_sink, blocksparse_tensors)
            if const_expr(kind == "grouped"):
                self.grouped_mma(tiled_mma_qk, tiled_mma_pv, mO, mLSE, sQ, sK, sVt, sO, pipeline_k, pipeline_v, pipeline_q, gmem_tiled_copy_O, tma_atom_O,
                                 tidx, softmax_scale_log2, softmax_scale, block_info, SeqlenInfoCls, TileSchedulerCls, aux_data, fastdiv_mods, num_splits)
            else:
                self.pipelined_mma(tiled_mma_qk, tiled_mma_pv, mO, mLSE, sQ, sK, sVt, sO, pipeline_k, pipeline_v, pipeline_q, gmem_tiled_copy_O, tma_atom_O,
                                   tidx, softmax_scale_log2, softmax_scale, block_info, SeqlenInfoCls, AttentionMaskCls, TileSchedulerCls, aux_data,
                                   fastdiv_mods, num_splits)

    return Variant
