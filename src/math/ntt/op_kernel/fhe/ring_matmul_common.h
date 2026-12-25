/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once
#include "bat_matmul_common.h"

namespace {

struct RingDispatch {
    TCubeTiling tiling;
    uint64_t group;
    uint64_t total;
    uint64_t slot_words;
    uint64_t overlap_flag;
    bool address_audit;
    bool early_release;
    bool raw_requested;
    bool active;
};

__aicore__ inline RingDispatch init_ring_dispatch(GM_ADDR tiling_gm, uint64_t limbs, uint64_t overlap)
{
    RingDispatch rd{};
    copy_cube_tiling(&rd.tiling, tiling_gm);
    const uint64_t ration = AscendC::GetTaskRation();
    if (ration == 0U || rd.tiling.usedCoreNum == 0U) {
        return rd;
    }
    rd.group = AscendC::GetBlockIdx() / ration;
    rd.total = limbs * rd.tiling.usedCoreNum;
    rd.slot_words = uint64_t(rd.tiling.singleCoreM) * 1024U;
    rd.overlap_flag = overlap & 1U;
    rd.address_audit = (overlap & 65536U) != 0U;
    rd.early_release = (overlap & 2U) != 0U;
    rd.raw_requested = (overlap & 1024U) != 0U;
    rd.active = (rd.group < rd.total) || rd.address_audit;
    return rd;
}

__aicore__ inline void run_aic_ring_producer(
    AscendC::TPipe& pipe, RingDispatch& rd, GM_ADDR packed, GM_ADDR weights, GM_ADDR slots, uint64_t groups)
{
    if (rd.address_audit) {
        AscendC::CrossCoreWaitFlag(9);
        return;
    }
    if (rd.tiling.usedCoreNum == 0U) {
        return;
    }
    using AT = matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, int8_t, true>;
    using BT = matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::NZ, int8_t>;
    using CT = matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, int32_t>;
    matmul::Matmul<AT, BT, CT, CT, kLimbMatmulConfig> mm;
    REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), mm, &rd.tiling);
    AscendC::GlobalTensor<int8_t> a, b;
    AscendC::GlobalTensor<int32_t> c;
    a.SetGlobalBuffer((__gm__ int8_t*)packed);
    b.SetGlobalBuffer((__gm__ int8_t*)weights);
    c.SetGlobalBuffer((__gm__ int32_t*)slots);
    mm.SetOrgShape(rd.tiling.M, rd.tiling.N, rd.tiling.Ka, rd.tiling.Kb);
    uint64_t iteration = 0U;
    for (uint64_t task = rd.group; task < rd.total; task += groups, ++iteration) {
        if (rd.overlap_flag && iteration >= 2U) {
            AscendC::CrossCoreWaitFlag(9);
        }
        const uint64_t slot_off = (rd.group * 2U + iteration % 2U) * rd.slot_words;
        run_cube_tile(
            mm, rd.tiling, a, b, c, task / rd.tiling.usedCoreNum, task % rd.tiling.usedCoreNum, slot_off, false);
        AscendC::CrossCoreSetFlag<2, PIPE_FIX>(8);
        if (!rd.overlap_flag) {
            AscendC::CrossCoreWaitFlag(9);
        }
    }
    if (rd.overlap_flag) {
        for (uint64_t i = 0; i < (iteration < 2U ? iteration : 2U); ++i) {
            AscendC::CrossCoreWaitFlag(9);
        }
    }
    mm.End();
}

struct RingTaskInfo {
    uint64_t limb;
    uint64_t slot_base;
    uint64_t ratio;
    uint32_t oa;
    uint32_t tm;
    uint32_t q;
    bool release_input;
};

__aicore__ inline RingTaskInfo begin_ring_aiv_task(
    const RingDispatch& rd, uint64_t task, uint64_t iteration, uint64_t groups, uint32_t tile_rows,
    AscendC::GlobalTensor<uint32_t>& qg, AscendC::GlobalTensor<uint64_t>& mu)
{
    RingTaskInfo info{};
    if (rd.tiling.usedCoreNum == 0U) {
        return info;
    }
    AscendC::CrossCoreWaitFlag(8);
    info.limb = task / rd.tiling.usedCoreNum;
    uint32_t ob = 0U, oc = 0U, tn = 0U;
    calculate_offsets(rd.tiling, task % rd.tiling.usedCoreNum, info.oa, ob, oc, info.tm, tn);
    info.q = qg.GetValue(info.limb);
    info.ratio = mu.GetValue(info.limb);
    info.release_input = rd.early_release && task + groups < rd.total;
    if (info.release_input && AscendC::GetSubBlockIdx() * tile_rows >= info.tm) {
        AscendC::CrossCoreSetFlag<2, PIPE_MTE2>(9);
    }
    info.slot_base = (rd.group * 2U + iteration % 2U) * rd.slot_words;
    return info;
}

template <typename OutT, int InDepth>
__aicore__ inline void finish_address_audit_queues(
    AscendC::GlobalTensor<uint32_t>& addresses, AscendC::TQue<AscendC::TPosition::VECIN, InDepth>& iq,
    AscendC::LocalTensor<int32_t>& in, AscendC::TQue<AscendC::TPosition::VECOUT, 1>& oq,
    AscendC::LocalTensor<OutT>& out_t)
{
    AscendC::DataCacheCleanAndInvalid<uint32_t, AscendC::CacheLine::ENTIRE_DATA_CACHE, AscendC::DcciDst::CACHELINE_OUT>(
        addresses);
    AscendC::PipeBarrier<PIPE_ALL>();
    iq.EnQue(in);
    in = iq.template DeQue<int32_t>();
    iq.FreeTensor(in);
    oq.EnQue(out_t);
    out_t = oq.template DeQue<OutT>();
    oq.FreeTensor(out_t);
    AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(9);
}

} // namespace
