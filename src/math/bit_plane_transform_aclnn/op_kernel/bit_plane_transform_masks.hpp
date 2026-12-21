/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BIT_PLANE_TRANSFORM_MASKS_HPP
#define BIT_PLANE_TRANSFORM_MASKS_HPP

#include "bit_plane_transform_common.h"

#if !defined(__DAV_C220_CUBE__)

namespace NsBitPlaneTransform {

__aicore__ inline void InitStockham135Mb1Masks(uint64_t ubBase, uint32_t m0, uint32_t m1, uint32_t m2)
{
    using M = BitPlaneMaskOffsets;
    DupMask512(ubBase, m0 + M::kMS0_5555, static_cast<uint16_t>(0x5555U));
    DupMask512(ubBase, m0 + M::kMS0_3333, static_cast<uint16_t>(0x3333U));
    DupMask512(ubBase, m0 + M::kMS0_0F0F, static_cast<uint16_t>(0x0F0FU));
    DupMask512(ubBase, m1 + M::kM1_00FF, static_cast<uint16_t>(0x00FFU));
    DupMask512(ubBase, m1 + M::kM1_FF00, static_cast<uint16_t>(0xFF00U));
    DupMask512(ubBase, m2 + M::kM2_5555, static_cast<uint16_t>(0x5555U));
    DupMask512(ubBase, m2 + M::kM2_3333, static_cast<uint16_t>(0x3333U));
    DupMask512(ubBase, m2 + M::kM2_0F0F, static_cast<uint16_t>(0x0F0FU));
}

__aicore__ inline void InitStockham135Mb0Masks(uint64_t ubBase, uint32_t m0, uint32_t m1, uint32_t m2)
{
    using M = BitPlaneMaskOffsets;
    DupMask512(ubBase, m0 + M::kM0_00FF, static_cast<uint16_t>(0x00FFU));
    DupMask512(ubBase, m0 + M::kM0_FF00, static_cast<uint16_t>(0xFF00U));
    DupMask512(ubBase, m1 + M::kM1_5555, static_cast<uint16_t>(0x5555U));
    DupMask512(ubBase, m1 + M::kM1_3333, static_cast<uint16_t>(0x3333U));
    DupMask512(ubBase, m1 + M::kM1_0F0F, static_cast<uint16_t>(0x0F0FU));
    DupMask512(ubBase, m2 + M::kM2_5555, static_cast<uint16_t>(0x5555U));
    DupMask512(ubBase, m2 + M::kM2_3333, static_cast<uint16_t>(0x3333U));
    DupMask512(ubBase, m2 + M::kM2_0F0F, static_cast<uint16_t>(0x0F0FU));
}

__aicore__ inline void InitC32FwdPackedMasks(uint64_t ubBase, uint32_t m0, uint32_t m1, uint32_t m2)
{
    using M = BitPlaneMaskOffsets;
    DupPackedMask512(ubBase, m0 + M::kP0_33_CC, static_cast<uint16_t>(0x3333U), static_cast<uint16_t>(0xCCCCU));
    DupPackedMask512(ubBase, m0 + M::kP0_0F_F0, static_cast<uint16_t>(0x0F0FU), static_cast<uint16_t>(0xF0F0U));
    DupPackedMask512(ubBase, m0 + M::kP0_FF_00, static_cast<uint16_t>(0xFF00U), static_cast<uint16_t>(0x00FFU));
    DupPackedMask512(ubBase, m1 + M::kP1_AA_55, static_cast<uint16_t>(0xAAAAU), static_cast<uint16_t>(0x5555U));
    DupPackedMask512(ubBase, m1 + M::kP1_F0_0F, static_cast<uint16_t>(0xF0F0U), static_cast<uint16_t>(0x0F0FU));
    DupPackedMask512(ubBase, m2 + M::kP2_55_AA, static_cast<uint16_t>(0x5555U), static_cast<uint16_t>(0xAAAAU));
    DupPackedMask512(ubBase, m2 + M::kP2_CC_33, static_cast<uint16_t>(0xCCCCU), static_cast<uint16_t>(0x3333U));
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void InitFullBaseMasksMb0(uint64_t ubBase, uint32_t m0)
{
    using M = BitPlaneMaskOffsets;
    DupMask512(ubBase, m0 + M::kS_5555, static_cast<uint16_t>(0x5555U));
    DupMask512(ubBase, m0 + M::kS_AAAA, static_cast<uint16_t>(0xAAAAU));
    DupMask512(ubBase, m0 + M::kS_3333, static_cast<uint16_t>(0x3333U));
    DupMask512(ubBase, m0 + M::kS_CCCC, static_cast<uint16_t>(0xCCCCU));
    DupMask512(ubBase, m0 + M::kS_0F0F, static_cast<uint16_t>(0x0F0FU));
    DupMask512(ubBase, m0 + M::kS_F0F0, static_cast<uint16_t>(0xF0F0U));
    DupMask512(ubBase, m0 + M::kS_00FF, static_cast<uint16_t>(0x00FFU));
    DupMask512(ubBase, m0 + M::kS_FF00, static_cast<uint16_t>(0xFF00U));
}

template <uint32_t C_VAL, bool IS_INVERSE, bool IS_S56 = false>
__aicore__ inline void InitStockham135MaskSet(uint64_t ubBase)
{
    using Cfg = BitPlaneArenaConfig<C_VAL, IS_INVERSE>;
    constexpr uint32_t m0 = IS_S56 ? Cfg::kS56MasksMb0 : Cfg::kMasksMb0;
    constexpr uint32_t m1 = IS_S56 ? Cfg::kS56MasksMb1 : Cfg::kMasksMb1;
    constexpr uint32_t m2 = IS_S56 ? Cfg::kS56MasksMb2 : Cfg::kMasksMb2;
    set_vector_mask(~0ULL, ~0ULL);
    if constexpr (Cfg::kUseMb1ScrS135 || Cfg::kUseC16InvZeroPhc) {
        InitStockham135Mb1Masks(ubBase, m0, m1, m2);
    } else {
        InitStockham135Mb0Masks(ubBase, m0, m1, m2);
    }
}

template <uint32_t C_VAL, bool IS_INVERSE, bool IS_S56 = false, bool EMIT_BAR = false>
__aicore__ inline void InitStockham15Masks(uint64_t ubBase)
{
    using Cfg = BitPlaneArenaConfig<C_VAL, IS_INVERSE>;
    using M = BitPlaneMaskOffsets;
    if constexpr (Cfg::kUseStockham135) {
        InitStockham135MaskSet<C_VAL, IS_INVERSE, IS_S56>(ubBase);
        if constexpr (EMIT_BAR) {
            PipeBarrier<PIPE_V>();
        }
        return;
    }
    constexpr uint32_t m0 = IS_S56 ? Cfg::kS56MasksMb0 : Cfg::kMasksMb0;
    constexpr uint32_t m1 = IS_S56 ? Cfg::kS56MasksMb1 : Cfg::kMasksMb1;
    constexpr uint32_t m2 = IS_S56 ? Cfg::kS56MasksMb2 : Cfg::kMasksMb2;
    set_vector_mask(~0ULL, ~0ULL);
    if constexpr (Cfg::kUseC32FwdS15 && !IS_S56) {
        InitC32FwdPackedMasks(ubBase, m0, m1, m2);
        return;
    }
    InitFullBaseMasksMb0(ubBase, m0);
    DupMask512(ubBase, m1 + M::kS_3333, static_cast<uint16_t>(0x3333U));
    DupMask512(ubBase, m1 + M::kS_CCCC, static_cast<uint16_t>(0xCCCCU));
    if constexpr (C_VAL == 1U && IS_INVERSE) {
        DupMask512(ubBase, m1 + M::kS_5555, static_cast<uint16_t>(0x5555U));
        DupMask512(ubBase, m1 + M::kS_AAAA, static_cast<uint16_t>(0xAAAAU));
        DupMask512(ubBase, m2 + M::kS_0F0F, static_cast<uint16_t>(0x0F0FU));
        DupMask512(ubBase, m2 + M::kS_F0F0, static_cast<uint16_t>(0xF0F0U));
    } else {
        DupMask512(ubBase, m2 + M::kS_5555, static_cast<uint16_t>(0x5555U));
        DupMask512(ubBase, m2 + M::kS_AAAA, static_cast<uint16_t>(0xAAAAU));
        DupMask512(ubBase, m2 + M::kS_0F0F, static_cast<uint16_t>(0x0F0FU));
        DupMask512(ubBase, m2 + M::kS_F0F0, static_cast<uint16_t>(0xF0F0U));
    }
    if constexpr (EMIT_BAR) {
        PipeBarrier<PIPE_V>();
    }
}

template <uint32_t C_VAL, bool IS_INVERSE, bool EMIT_BAR, bool IS_S56 = false>
__aicore__ inline void InitStockhamC8Masks(uint64_t ubBase)
{
    InitStockham135MaskSet<C_VAL, IS_INVERSE, IS_S56>(ubBase);
    if constexpr (EMIT_BAR) {
        PipeBarrier<PIPE_V>();
    }
}

__aicore__ inline void WriteLinearVaPair(
    __ubuf__ uint64_t* p0, __ubuf__ uint64_t* p1, uint64_t vInit, uint64_t pairDelta, uint64_t stepDelta)
{
    uint64_t v = vInit;
    for (uint32_t q = 0U; q < 4U; ++q) {
        p0[q] = v & kVaMask4;
        p1[q] = (v + pairDelta) & kVaMask4;
        v += stepDelta;
    }
}

__aicore__ inline void WriteStockhamBufVaPairAt(
    __ubuf__ uint64_t* pBufE, __ubuf__ uint64_t* pBufO, uint64_t b4, uint32_t baseBlk, uint32_t effUnits)
{
    const uint32_t s = effUnits << 1U;
    const uint64_t step2s = static_cast<uint64_t>(s << 1U) * kVaOne4;
    const uint64_t off8s = static_cast<uint64_t>(s << 3U) * kVaOne4;
    const uint64_t v = b4 + PackVa4Const(baseBlk, baseBlk + 1U, baseBlk + s, baseBlk + s + 1U);
    WriteLinearVaPair(pBufE, pBufO, v, off8s, step2s);
}

__aicore__ inline void WriteZeroPhcInvBufVaPair(
    __ubuf__ uint64_t* pE, __ubuf__ uint64_t* pO, uint64_t b4, uint32_t baseBlk)
{
    const uint64_t v = b4 + PackVa4Const(baseBlk, baseBlk + 8U, baseBlk + 1U, baseBlk + 9U);
    WriteLinearVaPair(pE, pO, v, 16U * kVaOne4, 2U * kVaOne4);
}

__aicore__ inline void WriteC8TwoPassBufVaPairAt(
    __ubuf__ uint64_t* pB0, __ubuf__ uint64_t* pB1, uint64_t b4, uint32_t bufBlk, uint32_t effUnits)
{
    const uint32_t octSz = effUnits << 2U;
    const uint64_t step2o = static_cast<uint64_t>(octSz << 1U) * kVaOne4;
    const uint64_t v = b4 + PackVa4Const(bufBlk, bufBlk + 2U, bufBlk + octSz, bufBlk + octSz + 2U);
    WriteLinearVaPair(pB0, pB1, v, kVaOne4, step2o);
}

__aicore__ inline void WriteC8InterleavedVaPair(
    __ubuf__ uint64_t* p0, __ubuf__ uint64_t* p1, uint64_t b4, uint32_t baseBlk)
{
    const uint64_t v = b4 + PackVa4Const(baseBlk, baseBlk + 2U, baseBlk + 1U, baseBlk + 3U);
    WriteLinearVaPair(p0, p1, v, 4U * kVaOne4, 8U * kVaOne4);
}

__aicore__ inline void WriteLocal512C1InvBufVaPair(
    __ubuf__ uint64_t* pB0, __ubuf__ uint64_t* pB1, uint64_t b4, uint32_t bufBlk)
{
    const uint64_t v = b4 + PackVa4Const(bufBlk + 0U, bufBlk + 2U, bufBlk + 4U, bufBlk + 6U);
    pB0[0] = v & kVaMask4;
    pB1[0] = (v + 16U * kVaOne4) & kVaMask4;
    pB0[1] = (v + 8U * kVaOne4) & kVaMask4;
    pB1[1] = (v + 24U * kVaOne4) & kVaMask4;
    pB0[2] = (v + 1U * kVaOne4) & kVaMask4;
    pB1[2] = (v + 17U * kVaOne4) & kVaMask4;
    pB0[3] = (v + 9U * kVaOne4) & kVaMask4;
    pB1[3] = (v + 25U * kVaOne4) & kVaMask4;
}

template <bool IS_INVERSE>
__aicore__ inline void WriteC1Pass1OutVaPair(__ubuf__ uint64_t* p0, __ubuf__ uint64_t* p1, uint64_t b4, uint32_t outBlk)
{
    if constexpr (!IS_INVERSE) {
        const uint64_t v0 = b4 + PackVa4Const(outBlk + 0U, outBlk + 2U, outBlk + 4U, outBlk + 6U);
        p0[0] = v0 & kVaMask4;
        p1[0] = (v0 + 16U * kVaOne4) & kVaMask4;
        p0[1] = (v0 + 1U * kVaOne4) & kVaMask4;
        p1[1] = (v0 + 17U * kVaOne4) & kVaMask4;
        p0[2] = (v0 + 8U * kVaOne4) & kVaMask4;
        p1[2] = (v0 + 24U * kVaOne4) & kVaMask4;
        p0[3] = (v0 + 9U * kVaOne4) & kVaMask4;
        p1[3] = (v0 + 25U * kVaOne4) & kVaMask4;
    } else {
        const uint64_t v0 = b4 + PackVa4Const(outBlk + 0U, outBlk + 8U, outBlk + 4U, outBlk + 12U);
        WriteLinearVaPair(p0, p1, v0, 16U * kVaOne4, kVaOne4);
    }
}

__aicore__ inline void WriteC16MidVas(__ubuf__ uint64_t* vaPtr, uint64_t b4, uint32_t bufBlk)
{
    __ubuf__ uint64_t* pMid16 = vaPtr + 2U * 4U;
    __ubuf__ uint64_t* pMidEvenS = vaPtr + 3U * 4U;
    __ubuf__ uint64_t* pMidOddS = vaPtr + 4U * 4U;
    const uint64_t bmBase = b4 + PackVa4Const(bufBlk, bufBlk + 1U, bufBlk + 2U, bufBlk + 3U);
    uint64_t vm = bmBase;
    for (uint32_t q = 0U; q < 4U; ++q) {
        pMid16[q] = vm & kVaMask4;
        vm += 4U * kVaOne4;
        const uint64_t vs = bmBase + (((q < 2U) ? 0U : 16U) + (q & 1U) * 4U) * kVaOne4;
        pMidEvenS[q] = vs & kVaMask4;
        pMidOddS[q] = (vs + 8U * kVaOne4) & kVaMask4;
    }
}

} // namespace NsBitPlaneTransform

#endif // !defined(__DAV_C220_CUBE__)

#endif // BIT_PLANE_TRANSFORM_MASKS_HPP
