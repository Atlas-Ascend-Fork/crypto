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
#include "kernel_operator.h"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace ascend_pqc {
using namespace AscendC;
__simd_callee__ inline void NoiseCubeCoordinates(
    AscendC::Reg::RegTensor<uint32_t>& row, AscendC::Reg::RegTensor<uint32_t>& k, uint32_t rows, uint32_t firstRow,
    uint32_t off, AscendC::Reg::MaskReg& mask)
{
    using namespace AscendC::Reg;
    RegTensor<uint32_t> linear, inner, c;
    Arange((RegTensor<int32_t>&)linear, int32_t(0));
    Adds(linear, linear, uint32_t(off), mask);
    ShiftLefts(linear, linear, int16_t(1), mask);
    ShiftRights(k, linear, int16_t(rows == 32 ? 9 : 8), mask);
    ShiftLefts(k, k, int16_t(4), mask);
    ShiftRights(row, linear, int16_t(4), mask);
    Duplicate(c, rows - 1);
    And(row, row, c, mask);
    Adds(row, row, firstRow, mask);
    Duplicate(c, 15U);
    And(inner, linear, c, mask);
    Add(k, k, inner, mask);
}
class NoiseCubeBuffers {
protected:
    __aicore__ inline void LoadClearedTiles(uint16_t kStep)
    {
        CrossCoreWaitFlag<4, PIPE_MTE1>(0);
        CrossCoreWaitFlag<4, PIPE_MTE1>(16);
        LoadData2DParamsV2 la{};
        la.mStep = m / 16;
        la.kStep = kStep;
        la.srcStride = m / 16;
        la.dstStride = m / 16;
        for (uint32_t s = 0; s < 2; ++s)
            LoadData(a2.Get<half>()[s * elements], a1.Get<half>()[s * elements], la);
    }
    __aicore__ inline void PublishAddresses(GlobalTensor<uint32_t>& addr, TBuf<TPosition::VECCALC>& lowB)
    {
        addr.SetGlobalBuffer((__gm__ uint32_t*)exchange);
        if ASCEND_IS_AIC {
            addr.SetValue(0, uint32_t((uintptr_t)a1.Get<half>().GetPhyAddr()));
        }
        if ASCEND_IS_AIV {
            addr.SetValue(16 + side * 16, uint32_t((uintptr_t)lowB.Get<float>().GetPhyAddr()));
        }
    }

    TPipe pipe;
    TBuf<TPosition::A1> a1;
    TBuf<TPosition::A2> a2;
    TBuf<TPosition::B1> b1;
    TBuf<TPosition::B2> b2;
    TBuf<TPosition::CO1> c2;
    GM_ADDR exchange;
    uint32_t group, side, m, elements, inputBytes, peerL1 = 0;
    template <HardEvent event>
    __aicore__ inline void Sync()
    {
        auto id = pipe.FetchEventID(event);
        SetFlag<event>(id);
        WaitFlag<event>(id);
    }
    __aicore__ inline void BindExchange(GM_ADDR scratch)
    {
        group = GetBlockIdx();
        side = 0;
        if ASCEND_IS_AIV {
            group /= 2;
            side = GetSubBlockIdx();
        }
        exchange = scratch + uint64_t(group) * 256;
    }
    __aicore__ inline void SynchronizePeers(GlobalTensor<uint32_t>& addr)
    {
        DataCacheCleanAndInvalid<uint32_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(addr);
        PipeBarrier<PIPE_ALL>();
        if ASCEND_IS_AIC {
            CrossCoreSetFlag<4, PIPE_S>(6);
            CrossCoreSetFlag<4, PIPE_S>(22);
            CrossCoreWaitFlag<4, PIPE_S>(7);
            CrossCoreWaitFlag<4, PIPE_S>(23);
        }
        if ASCEND_IS_AIV {
            CrossCoreSetFlag<4, PIPE_S>(7);
            CrossCoreWaitFlag<4, PIPE_S>(6);
        }
        DataCacheCleanAndInvalid<uint32_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(addr);
    }
    __aicore__ inline void ClearExchange()
    {
        CrossCoreSetFlag<4, PIPE_M>(1);
        CrossCoreSetFlag<4, PIPE_M>(17);
        GlobalTensor<uint32_t> addr;
        addr.SetGlobalBuffer((__gm__ uint32_t*)exchange);
#pragma nounroll
        for (uint32_t i = 0; i < 64; ++i)
            addr.SetValue(i, 0);
        DataCacheCleanAndInvalid<uint32_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(addr);
    }
};
} // namespace ascend_pqc
#endif
