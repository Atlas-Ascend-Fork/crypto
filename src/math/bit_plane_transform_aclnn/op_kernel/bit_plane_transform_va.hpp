/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BIT_PLANE_TRANSFORM_VA_HPP
#define BIT_PLANE_TRANSFORM_VA_HPP

#include "bit_plane_transform_masks.hpp"

#if !defined(__DAV_C220_CUBE__)

namespace NsBitPlaneTransform {

template <bool IS_INVERSE>
__aicore__ inline void InitVaAndMasksSingleC1(uint64_t ubBase)
{
    using Cfg = BitPlaneArenaConfig<1U, IS_INVERSE>;
    InitStockham15Masks<1U, IS_INVERSE, false, false>(ubBase);
    const uint64_t b4 = VaBase4(ubBase);
    const uint32_t inBlk = Cfg::kInUb0 >> 5U;
    const uint32_t outBlk = Cfg::kOutUb0 >> 5U;
    __ubuf__ uint64_t* vaPtr = VaPtrFromBase(ubBase, Cfg::kVaMeta);

    WriteC1Pass1OutVaPair<IS_INVERSE>(vaPtr + 4U * 4U, vaPtr + 5U * 4U, b4, outBlk);
    const uint64_t vi = b4 + PackVa4Const(inBlk, inBlk + 1U, inBlk + 2U, inBlk + 3U);
    WriteLinearVaPair(vaPtr + 2U * 4U, vaPtr + 3U * 4U, vi, 16U * kVaOne4, 4U * kVaOne4);

    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    LoadVaSrc0(Cfg::kVaMeta + 2U * 32U);
    LoadVaDst0(Cfg::kVaMeta + 4U * 32U);
    LoadVaSrc1(Cfg::kVaMeta + 3U * 32U);
    LoadVaDst1(Cfg::kVaMeta + 5U * 32U);
}

template <bool IS_INVERSE>
__aicore__ inline void WriteSingleC1Pass2Vas(uint64_t ubBase, uint32_t effUnits)
{
    using Cfg = BitPlaneArenaConfig<1U, IS_INVERSE>;
    const uint64_t b4 = VaBase4(ubBase);
    const uint32_t bufBlk = Cfg::kBufP0 >> 5U;
    const uint32_t outBlk = Cfg::kOutUb0 >> 5U;
    __ubuf__ uint64_t* vaPtr = VaPtrFromBase(ubBase, Cfg::kVaMeta);

    if constexpr (IS_INVERSE) {
        WriteLocal512C1InvBufVaPair(vaPtr + 0U * 4U, vaPtr + 1U * 4U, b4, bufBlk);
        (void)effUnits;
    } else {
        const uint32_t octSz = effUnits << 2U;
        const uint64_t step2o = static_cast<uint64_t>(octSz << 1U) * kVaOne4;
        const uint64_t v = b4 + PackVa4Const(bufBlk, bufBlk + 1U, bufBlk + octSz, bufBlk + octSz + 1U);
        WriteLinearVaPair(vaPtr + 0U * 4U, vaPtr + 1U * 4U, v, 2U * kVaOne4, step2o);
    }
    const uint64_t vo = b4 + PackVa4Const(outBlk, outBlk + 1U, outBlk + 2U, outBlk + 3U);
    WriteLinearVaPair(vaPtr + 6U * 4U, vaPtr + 7U * 4U, vo, 16U * kVaOne4, 4U * kVaOne4);
    SetFlag<HardEvent::S_V>(EVENT_ID1);
}

__aicore__ inline void InitVaAndMasksSingleC4F(uint64_t ubBase)
{
    using Cfg = BitPlaneArenaConfig<4U, false>;
    InitStockham15Masks<4U, false, false, false>(ubBase);
    const uint64_t b4 = VaBase4(ubBase);
    const uint32_t inBlk = Cfg::kInUb0 >> 5U;
    const uint32_t outBlk = Cfg::kOutUb0 >> 5U;
    __ubuf__ uint64_t* vaPtr = VaPtrFromBase(ubBase, Cfg::kVaMeta);

    __ubuf__ uint64_t* pB32Io0 = vaPtr + 4U * 4U;
    __ubuf__ uint64_t* pB32Io1 = vaPtr + 5U * 4U;
    const uint64_t vb32Base = b4 + PackVa4Const(inBlk, inBlk + 4U, inBlk + 8U, inBlk + 12U);
    for (uint32_t q = 0U; q < 4U; ++q) {
        const uint64_t vb = vb32Base + (((q < 2U) ? 0U : 1U) + (q & 1U) * 16U) * kVaOne4;
        pB32Io0[q] = vb & kVaMask4;
        pB32Io1[q] = (vb + 2U * kVaOne4) & kVaMask4;
    }
    WriteZeroPhcInvBufVaPair(vaPtr + 6U * 4U, vaPtr + 7U * 4U, b4, outBlk);

    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    LoadVaSrc0(Cfg::kVaMeta + 4U * 32U);
    LoadVaDst0(Cfg::kVaMeta + 6U * 32U);
    LoadVaSrc1(Cfg::kVaMeta + 5U * 32U);
    LoadVaDst1(Cfg::kVaMeta + 7U * 32U);
}

__aicore__ inline void WriteSingleC4FPass2Vas(uint64_t ubBase, uint32_t effUnits)
{
    using Cfg = BitPlaneArenaConfig<4U, false>;
    const uint64_t b4 = VaBase4(ubBase);
    const uint32_t outBlk = Cfg::kOutUb0 >> 5U;
    __ubuf__ uint64_t* vaPtr = VaPtrFromBase(ubBase, Cfg::kVaMeta);
    WriteStockhamBufVaPairAt(vaPtr + 0U * 4U, vaPtr + 1U * 4U, b4, Cfg::kInUb0 >> 5U, effUnits);
    const uint64_t vio = b4 + PackVa4Const(outBlk, outBlk + 2U, outBlk + 4U, outBlk + 6U);
    WriteLinearVaPair(vaPtr + 2U * 4U, vaPtr + 3U * 4U, vio, kVaOne4, 8U * kVaOne4);
    SetFlag<HardEvent::S_V>(EVENT_ID1);
}

__aicore__ inline void InitVaAndMasksS56C4I(uint64_t ubBase)
{
    using Cfg = BitPlaneArenaConfig<4U, true>;
    InitStockham15Masks<4U, true, true, false>(ubBase);
    const uint64_t b4 = VaBase4(ubBase);
    const uint32_t inBlk = Cfg::kS56In >> 5U;
    const uint32_t outBlk = Cfg::kS56Out >> 5U;
    __ubuf__ uint64_t* vaPtr = VaPtrFromBase(ubBase, Cfg::kS56VaMeta);

    const uint64_t vio = b4 + PackVa4Const(inBlk, inBlk + 2U, inBlk + 4U, inBlk + 6U);
    WriteLinearVaPair(vaPtr + 2U * 4U, vaPtr + 3U * 4U, vio, kVaOne4, 8U * kVaOne4);
    WriteZeroPhcInvBufVaPair(vaPtr + 6U * 4U, vaPtr + 7U * 4U, b4, outBlk);

    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    LoadVaSrc0(Cfg::kS56VaMeta + 2U * 32U);
    LoadVaDst0(Cfg::kS56VaMeta + 6U * 32U);
    LoadVaSrc1(Cfg::kS56VaMeta + 3U * 32U);
    LoadVaDst1(Cfg::kS56VaMeta + 7U * 32U);
}

__aicore__ inline void WriteS56C4IPass2Vas(uint64_t ubBase)
{
    using Cfg = BitPlaneArenaConfig<4U, true>;
    const uint64_t b4 = VaBase4(ubBase);
    const uint32_t inBlk = Cfg::kS56In >> 5U;
    const uint32_t outBlk = Cfg::kS56Out >> 5U;
    __ubuf__ uint64_t* vaPtr = VaPtrFromBase(ubBase, Cfg::kS56VaMeta);
    const uint64_t vs = b4 + PackVa4Const(inBlk, inBlk + 1U, inBlk + 2U, inBlk + 3U);
    const uint64_t vb = b4 + PackVa4Const(outBlk, outBlk + 1U, outBlk + 4U, outBlk + 5U);
    WriteLinearVaPair(vaPtr + 0U * 4U, vaPtr + 1U * 4U, vs, 16U * kVaOne4, 4U * kVaOne4);
    WriteLinearVaPair(vaPtr + 4U * 4U, vaPtr + 5U * 4U, vb, 2U * kVaOne4, 8U * kVaOne4);
    SetFlag<HardEvent::S_V>(EVENT_ID1);
}

__aicore__ inline void InitVaAndMasksSingleC8Fwd(uint64_t ubBase)
{
    using Cfg = BitPlaneArenaConfig<8U, false>;
    InitStockhamC8Masks<8U, false, false, true>(ubBase);
    const uint64_t b4 = VaBase4(ubBase);
    const uint32_t inBlk = Cfg::kS56In >> 5U;
    const uint32_t outBlk = Cfg::kS56Out >> 5U;
    __ubuf__ uint64_t* vaPtr = VaPtrFromBase(ubBase, Cfg::kS56VaMeta);

    __ubuf__ uint64_t* pP1S0 = vaPtr + 2U * 4U;
    __ubuf__ uint64_t* pP1S1 = vaPtr + 3U * 4U;
    const uint64_t v1s = b4 + PackVa4Const(inBlk, inBlk + 2U, inBlk + 8U, inBlk + 10U);
    pP1S0[0] = v1s & kVaMask4;
    pP1S1[0] = (v1s + 4U * kVaOne4) & kVaMask4;
    pP1S0[1] = (v1s + 16U * kVaOne4) & kVaMask4;
    pP1S1[1] = (v1s + 20U * kVaOne4) & kVaMask4;
    pP1S0[2] = (v1s + 1U * kVaOne4) & kVaMask4;
    pP1S1[2] = (v1s + 5U * kVaOne4) & kVaMask4;
    pP1S0[3] = (v1s + 17U * kVaOne4) & kVaMask4;
    pP1S1[3] = (v1s + 21U * kVaOne4) & kVaMask4;

    const uint64_t v1d = b4 + PackVa4Const(outBlk, outBlk + 4U, outBlk + 8U, outBlk + 12U);
    WriteLinearVaPair(vaPtr + 4U * 4U, vaPtr + 5U * 4U, v1d, 16U * kVaOne4, kVaOne4);

    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    LoadVaSrc0(Cfg::kS56VaMeta + 2U * 32U);
    LoadVaDst0(Cfg::kS56VaMeta + 4U * 32U);
    LoadVaSrc1(Cfg::kS56VaMeta + 3U * 32U);
    LoadVaDst1(Cfg::kS56VaMeta + 5U * 32U);
}

__aicore__ inline void WriteSingleC8FwdPass2Vas(uint64_t ubBase, uint32_t effUnits)
{
    using Cfg = BitPlaneArenaConfig<8U, false>;
    const uint64_t b4 = VaBase4(ubBase);
    __ubuf__ uint64_t* vaPtr = VaPtrFromBase(ubBase, Cfg::kS56VaMeta);
    WriteC8TwoPassBufVaPairAt(vaPtr + 0U * 4U, vaPtr + 1U * 4U, b4, Cfg::kS56Buf0 >> 5U, effUnits);
    WriteC8InterleavedVaPair(vaPtr + 6U * 4U, vaPtr + 7U * 4U, b4, Cfg::kS56Out >> 5U);
    SetFlag<HardEvent::S_V>(EVENT_ID1);
}

__aicore__ inline void InitVaAndMasksSingleC16Inv(uint64_t ubBase)
{
    using Cfg = BitPlaneArenaConfig<16U, true>;
    InitStockham15Masks<16U, true, false, false>(ubBase);
    const uint64_t b4 = VaBase4(ubBase);
    const uint32_t inBlk = Cfg::kInUb0 >> 5U;
    const uint32_t outBlk = Cfg::kOutUb0 >> 5U;
    __ubuf__ uint64_t* vaPtr = VaPtrFromBase(ubBase, Cfg::kVaMeta);

    WriteZeroPhcInvBufVaPair(vaPtr + 0U * 4U, vaPtr + 1U * 4U, b4, outBlk);
    const uint64_t vi = b4 + PackVa4Const(inBlk, inBlk + 2U, inBlk + 4U, inBlk + 6U);
    WriteLinearVaPair(vaPtr + 5U * 4U, vaPtr + 6U * 4U, vi, kVaOne4, 8U * kVaOne4);

    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    LoadVaSrc0(Cfg::kVaMeta + 5U * 32U);
    LoadVaDst0(Cfg::kVaMeta + 0U * 32U);
    LoadVaSrc1(Cfg::kVaMeta + 6U * 32U);
    LoadVaDst1(Cfg::kVaMeta + 1U * 32U);
}

__aicore__ inline void WriteSingleC16InvPass2Vas(uint64_t ubBase)
{
    using Cfg = BitPlaneArenaConfig<16U, true>;
    const uint64_t b4 = VaBase4(ubBase);
    const uint32_t outBlk = Cfg::kOutUb0 >> 5U;
    __ubuf__ uint64_t* vaPtr = VaPtrFromBase(ubBase, Cfg::kVaMeta);
    WriteC16MidVas(vaPtr, b4, Cfg::kBufP0 >> 5U);
    __ubuf__ uint64_t* pIo16 = vaPtr + 9U * 4U;
    uint64_t vo16 = b4 + PackVa4Const(outBlk, outBlk + 1U, outBlk + 2U, outBlk + 3U);
    for (uint32_t q = 0U; q < 4U; ++q) {
        pIo16[q] = vo16 & kVaMask4;
        vo16 += 4U * kVaOne4;
    }
    SetFlag<HardEvent::S_V>(EVENT_ID1);
}

template <bool IS_INVERSE>
__aicore__ inline void InitPipeVaC32(uint64_t ubBase, uint32_t tailEffUnits)
{
    using Cfg = BitPlaneArenaConfig<32U, IS_INVERSE>;
    const uint64_t b4 = VaBase4(ubBase);
    const uint32_t bufBlk = Cfg::kBufP0 >> 5U;
    __ubuf__ uint64_t* vaPtr = VaPtrFromBase(ubBase, Cfg::kVaMeta);

    WriteStockhamBufVaPairAt(
        vaPtr + Cfg::kVaFullBufEIdx * 4U, vaPtr + Cfg::kVaFullBufOIdx * 4U, b4, bufBlk, Cfg::kFullTileUnits);
    if (tailEffUnits != Cfg::kFullTileUnits) {
        WriteStockhamBufVaPairAt(
            vaPtr + Cfg::kVaTailBufEIdx * 4U, vaPtr + Cfg::kVaTailBufOIdx * 4U, b4, bufBlk, tailEffUnits);
    }
    for (uint32_t sl = 0U; sl < 2U; ++sl) {
        const uint32_t ioBlk =
            (IS_INVERSE ? ((sl == 0U) ? Cfg::kInUb0 : Cfg::kInUb1) : ((sl == 0U) ? Cfg::kOutUb0 : Cfg::kOutUb1)) >> 5U;
        const uint64_t vio = b4 + PackVa4Const(ioBlk, ioBlk + 2U, ioBlk + 4U, ioBlk + 6U);
        WriteLinearVaPair(vaPtr + (2U + sl * 2U) * 4U, vaPtr + (3U + sl * 2U) * 4U, vio, kVaOne4, 8U * kVaOne4);
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    InitStockham15Masks<32U, IS_INVERSE, false, false>(ubBase);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    if constexpr (!IS_INVERSE) {
        LoadVaSrc0(Cfg::kVaMeta + Cfg::kVaFullBufEIdx * 32U);
        LoadVaSrc1(Cfg::kVaMeta + Cfg::kVaFullBufOIdx * 32U);
    } else {
        LoadVaDst0(Cfg::kVaMeta + Cfg::kVaFullBufEIdx * 32U);
        LoadVaDst1(Cfg::kVaMeta + Cfg::kVaFullBufOIdx * 32U);
    }
}

__aicore__ inline void InitPipeVaC16Fwd(__ubuf__ uint64_t* vaPtr, uint64_t b4, uint32_t tailEffUnits)
{
    using Cfg = BitPlaneArenaConfig<16U, false>;
    WriteStockhamBufVaPairAt(
        vaPtr + Cfg::kVaFullBufEIdx * 4U, vaPtr + Cfg::kVaFullBufOIdx * 4U, b4, Cfg::kBufP0 >> 5U, Cfg::kFullTileUnits);
    if (tailEffUnits != Cfg::kFullTileUnits) {
        WriteStockhamBufVaPairAt(
            vaPtr + Cfg::kVaTailBufEIdx * 4U, vaPtr + Cfg::kVaTailBufOIdx * 4U, b4, Cfg::kBufP0 >> 5U, tailEffUnits);
    }
    for (uint32_t sl = 0U; sl < 2U; ++sl) {
        const uint32_t inBlk = ((sl == 0U) ? Cfg::kInUb0 : Cfg::kInUb1) >> 5U;
        const uint32_t outBlk = ((sl == 0U) ? Cfg::kOutUb0 : Cfg::kOutUb1) >> 5U;
        const uint32_t sb = 5U + sl * 3U;
        __ubuf__ uint64_t* pIo16 = vaPtr + sb * 4U;
        uint64_t vi = b4 + PackVa4Const(inBlk, inBlk + 1U, inBlk + 2U, inBlk + 3U);
        for (uint32_t q = 0U; q < 4U; ++q) {
            pIo16[q] = vi & kVaMask4;
            vi += 4U * kVaOne4;
        }
        const uint64_t vo = b4 + PackVa4Const(outBlk, outBlk + 2U, outBlk + 4U, outBlk + 6U);
        WriteLinearVaPair(vaPtr + (sb + 1U) * 4U, vaPtr + (sb + 2U) * 4U, vo, kVaOne4, 8U * kVaOne4);
    }
}

__aicore__ inline void InitPipeVaC16Inv(__ubuf__ uint64_t* vaPtr, uint64_t b4)
{
    using Cfg = BitPlaneArenaConfig<16U, true>;
    for (uint32_t sl = 0U; sl < 2U; ++sl) {
        const uint32_t inBlk = ((sl == 0U) ? Cfg::kInUb0 : Cfg::kInUb1) >> 5U;
        const uint32_t outBlk = ((sl == 0U) ? Cfg::kOutUb0 : Cfg::kOutUb1) >> 5U;
        const uint32_t sb = 5U + sl * 5U;
        const uint64_t vi = b4 + PackVa4Const(inBlk, inBlk + 2U, inBlk + 4U, inBlk + 6U);
        WriteLinearVaPair(vaPtr + sb * 4U, vaPtr + (sb + 1U) * 4U, vi, kVaOne4, 8U * kVaOne4);
        WriteZeroPhcInvBufVaPair(vaPtr + (sb + 2U) * 4U, vaPtr + (sb + 3U) * 4U, b4, outBlk);
        __ubuf__ uint64_t* pIo16 = vaPtr + (sb + 4U) * 4U;
        uint64_t vo16 = b4 + PackVa4Const(outBlk, outBlk + 1U, outBlk + 2U, outBlk + 3U);
        for (uint32_t q = 0U; q < 4U; ++q) {
            pIo16[q] = vo16 & kVaMask4;
            vo16 += 4U * kVaOne4;
        }
    }
}

template <bool IS_INVERSE>
__aicore__ inline void InitPipeVaC16(uint64_t ubBase, uint32_t tailEffUnits)
{
    using Cfg = BitPlaneArenaConfig<16U, IS_INVERSE>;
    InitStockham15Masks<16U, IS_INVERSE, false, false>(ubBase);
    const uint64_t b4 = VaBase4(ubBase);
    __ubuf__ uint64_t* vaPtr = VaPtrFromBase(ubBase, Cfg::kVaMeta);
    WriteC16MidVas(vaPtr, b4, Cfg::kBufP0 >> 5U);
    if constexpr (!IS_INVERSE) {
        InitPipeVaC16Fwd(vaPtr, b4, tailEffUnits);
    } else {
        (void)tailEffUnits;
        InitPipeVaC16Inv(vaPtr, b4);
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
}

__aicore__ inline void InitPipeVaC8Inv(uint64_t ubBase, uint32_t tailEffUnits)
{
    using Cfg = BitPlaneArenaConfig<8U, true>;
    InitStockhamC8Masks<8U, true, true, false>(ubBase);
    const uint64_t b4 = VaBase4(ubBase);
    __ubuf__ uint64_t* vaPtr = VaPtrFromBase(ubBase, Cfg::kVaMeta);

    WriteC8TwoPassBufVaPairAt(vaPtr + 14U * 4U, vaPtr + 15U * 4U, b4, Cfg::kInUb0 >> 5U, Cfg::kFullTileUnits);
    WriteC8TwoPassBufVaPairAt(vaPtr + 16U * 4U, vaPtr + 17U * 4U, b4, Cfg::kInUb1 >> 5U, Cfg::kFullTileUnits);
    if (tailEffUnits != Cfg::kFullTileUnits) {
        WriteC8TwoPassBufVaPairAt(vaPtr + 20U * 4U, vaPtr + 21U * 4U, b4, Cfg::kInUb0 >> 5U, tailEffUnits);
        WriteC8TwoPassBufVaPairAt(vaPtr + 22U * 4U, vaPtr + 23U * 4U, b4, Cfg::kInUb1 >> 5U, tailEffUnits);
    }
    for (uint32_t sl = 0U; sl < 2U; ++sl) {
        const uint32_t inBlk = ((sl == 0U) ? Cfg::kInUb0 : Cfg::kInUb1) >> 5U;
        const uint32_t outBlk = ((sl == 0U) ? Cfg::kOutUb0 : Cfg::kOutUb1) >> 5U;
        const uint32_t sb = 2U + sl * 6U;
        WriteC8InterleavedVaPair(vaPtr + (sb + 0U) * 4U, vaPtr + (sb + 1U) * 4U, b4, inBlk);
        WriteZeroPhcInvBufVaPair(vaPtr + (sb + 2U) * 4U, vaPtr + (sb + 3U) * 4U, b4, outBlk);
        const uint64_t v2d = b4 + PackVa4Const(outBlk, outBlk + 1U, outBlk + 2U, outBlk + 3U);
        WriteLinearVaPair(vaPtr + (sb + 4U) * 4U, vaPtr + (sb + 5U) * 4U, v2d, 4U * kVaOne4, 8U * kVaOne4);
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
}

template <uint32_t C_VAL, bool IS_INVERSE>
__aicore__ inline void InitVaAndMasksPipe(uint64_t ubBase, uint32_t tailEffUnits)
{
    if constexpr (C_VAL == 32U) {
        InitPipeVaC32<IS_INVERSE>(ubBase, tailEffUnits);
    } else if constexpr (C_VAL == 16U) {
        InitPipeVaC16<IS_INVERSE>(ubBase, tailEffUnits);
    } else {
        InitPipeVaC8Inv(ubBase, tailEffUnits);
    }
}

} // namespace NsBitPlaneTransform

#endif // !defined(__DAV_C220_CUBE__)

#endif // BIT_PLANE_TRANSFORM_VA_HPP
