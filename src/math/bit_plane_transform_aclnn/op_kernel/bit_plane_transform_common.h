/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BIT_PLANE_TRANSFORM_COMMON_H
#define BIT_PLANE_TRANSFORM_COMMON_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "bit_plane_transform_tiling_data.h"
#include "bit_plane_transform_tiling_key.h"
#include "bit_plane_transform_scalar.h"

#define BPT_COLD_NOINLINE __attribute__((noinline, cold))

#if !defined(__DAV_C220_CUBE__)

namespace NsBitPlaneTransform {

using namespace AscendC;

__attribute__((always_inline)) __aicore__ inline uint32_t SafeDivU32Dev(uint32_t num, uint32_t den)
{
    return (den == 0U) ? 0U : (num / den);
}

__attribute__((always_inline)) __aicore__ inline uint32_t SafeCeilDivU32Dev(uint32_t num, uint32_t den)
{
    return (den == 0U) ? 0U : ((num + den - 1U) / den);
}

template <typename TilingPtr>
__attribute__((always_inline)) __aicore__ inline void UnpackTinyTiling(
    TilingPtr td, uint32_t& validRows, uint32_t& totalGroups)
{
    const uint64_t pk = td->packed0;
    if (__builtin_expect(static_cast<int64_t>(pk) >= 0, 1)) {
        const uint32_t g = static_cast<uint32_t>((pk >> 32U) & 0xFFFFFULL);
        const uint32_t rem = static_cast<uint32_t>((pk >> 52U) & 0x1FULL);
        totalGroups = g;
        validRows = (rem == 0U) ? (g << 5U) : (((g - 1U) << 5U) + rem);
    } else {
        validRows = td->validRows;
        totalGroups = td->totalGroups;
    }
}

template <typename T>
__attribute__((always_inline)) __aicore__ inline LocalTensor<T> BindUb(uint32_t byteOffset, uint32_t elemCount)
{
    return LocalTensor<T>(TPosition::VECCALC, byteOffset, elemCount);
}

__attribute__((always_inline)) __aicore__ inline uint64_t UbPhyBase()
{
    return static_cast<uint64_t>(BindUb<uint8_t>(0U, 1U).GetPhyAddr());
}

__attribute__((always_inline)) __aicore__ inline __ubuf__ uint64_t* VaPtrFromBase(uint64_t ubBase, uint32_t byteOff)
{
    return reinterpret_cast<__ubuf__ uint64_t*>(ubBase + static_cast<uint64_t>(byteOff));
}

__attribute__((always_inline)) __aicore__ inline __ubuf__ uint64_t* VaPtrAt(uint32_t byteOff)
{
    return reinterpret_cast<__ubuf__ uint64_t*>(BindUb<uint8_t>(byteOff, 32U).GetPhyAddr());
}

static constexpr uint64_t kVaOne4 = 0x0001000100010001ULL;
static constexpr uint64_t kVaMask4 = 0x1FFF1FFF1FFF1FFFULL;

__aicore__ constexpr uint64_t PackVa4Const(uint32_t blk0, uint32_t blk1, uint32_t blk2, uint32_t blk3)
{
    return static_cast<uint64_t>(blk0) | (static_cast<uint64_t>(blk1) << 16U) | (static_cast<uint64_t>(blk2) << 32U) |
           (static_cast<uint64_t>(blk3) << 48U);
}

__attribute__((always_inline)) __aicore__ inline uint64_t VaBase4(uint64_t ubBase)
{
    return ((ubBase >> 5U) & 0x1FFFULL) * kVaOne4;
}

__attribute__((always_inline)) __aicore__ inline void AndOppP0(
    uint32_t dstOff, uint32_t srcOff, uint32_t maskBase512, uint8_t halfRep)
{
    const BinaryRepeatParams bStride2{1, 1, 1, 16, 16, 0};
    const uint32_t elems = static_cast<uint32_t>(halfRep) * 256U;
    And<uint16_t, false>(
        BindUb<uint16_t>(dstOff, elems - 128U), BindUb<uint16_t>(srcOff, elems - 128U),
        BindUb<uint16_t>(maskBase512 + 256U, 128U), 128ULL, halfRep, bStride2);
    And<uint16_t, false>(
        BindUb<uint16_t>(dstOff + 256U, elems - 128U), BindUb<uint16_t>(srcOff + 256U, elems - 128U),
        BindUb<uint16_t>(maskBase512, 128U), 128ULL, halfRep, bStride2);
}

__attribute__((always_inline)) __aicore__ inline void AndOppP1(
    uint32_t dstOff, uint32_t srcOff, uint32_t maskBase512, uint8_t halfRep)
{
    const BinaryRepeatParams bStride2{1, 1, 1, 16, 16, 0};
    const uint32_t elems = static_cast<uint32_t>(halfRep) * 256U;
    And<uint16_t, false>(
        BindUb<uint16_t>(dstOff, elems - 128U), BindUb<uint16_t>(srcOff, elems - 128U),
        BindUb<uint16_t>(maskBase512, 128U), 128ULL, halfRep, bStride2);
    And<uint16_t, false>(
        BindUb<uint16_t>(dstOff + 256U, elems - 128U), BindUb<uint16_t>(srcOff + 256U, elems - 128U),
        BindUb<uint16_t>(maskBase512 + 256U, 128U), 128ULL, halfRep, bStride2);
}

template <uint32_t SL>
__aicore__ constexpr decltype(EVENT_ID0) SlotEventId()
{
    return (SL == 0U) ? EVENT_ID0 : EVENT_ID1;
}

__attribute__((always_inline)) __aicore__ inline void LoadVaDst0(uint32_t metaOff)
{
    __ubuf__ uint64_t* p = VaPtrAt(metaOff);
    vld_va_reg(VA0, p, L128);
    vld_va_reg(VA1, p, H128);
}

__attribute__((always_inline)) __aicore__ inline void LoadVaSrc0(uint32_t metaOff)
{
    __ubuf__ uint64_t* p = VaPtrAt(metaOff);
    vld_va_reg(VA2, p, L128);
    vld_va_reg(VA3, p, H128);
}

__attribute__((always_inline)) __aicore__ inline void LoadVaDst1(uint32_t metaOff)
{
    __ubuf__ uint64_t* p = VaPtrAt(metaOff);
    vld_va_reg(VA4, p, L128);
    vld_va_reg(VA5, p, H128);
}

__attribute__((always_inline)) __aicore__ inline void LoadVaSrc1(uint32_t metaOff)
{
    __ubuf__ uint64_t* p = VaPtrAt(metaOff);
    vld_va_reg(VA6, p, L128);
    vld_va_reg(VA7, p, H128);
}

__attribute__((always_inline)) __aicore__ inline void FireB16Bank0(uint8_t rep, uint16_t dstStride, uint16_t srcStride)
{
    const uint16_t ds = (rep == 1U) ? static_cast<uint16_t>(0U) : dstStride;
    const uint16_t ss = (rep == 1U) ? static_cast<uint16_t>(0U) : srcStride;
    scatter_vnchwconv_b16(VA0, VA2, rep, ds, ss);
}

__attribute__((always_inline)) __aicore__ inline void FireB16Bank1(uint8_t rep, uint16_t dstStride, uint16_t srcStride)
{
    const uint16_t ds = (rep == 1U) ? static_cast<uint16_t>(0U) : dstStride;
    const uint16_t ss = (rep == 1U) ? static_cast<uint16_t>(0U) : srcStride;
    scatter_vnchwconv_b16(VA4, VA6, rep, ds, ss);
}

__attribute__((always_inline)) __aicore__ inline void FireB32Bank0(uint8_t rep, uint16_t dstStride, uint16_t srcStride)
{
    const uint16_t ds = (rep == 1U) ? static_cast<uint16_t>(0U) : dstStride;
    const uint16_t ss = (rep == 1U) ? static_cast<uint16_t>(0U) : srcStride;
    scatter_vnchwconv_b32(VA0, VA2, rep, ds, ss);
}

__attribute__((always_inline)) __aicore__ inline void FireB32Bank1(uint8_t rep, uint16_t dstStride, uint16_t srcStride)
{
    const uint16_t ds = (rep == 1U) ? static_cast<uint16_t>(0U) : dstStride;
    const uint16_t ss = (rep == 1U) ? static_cast<uint16_t>(0U) : srcStride;
    scatter_vnchwconv_b32(VA4, VA6, rep, ds, ss);
}

__attribute__((always_inline)) __aicore__ inline void ReleaseInputSlot(uint32_t slot, bool releaseEarly)
{
    if (!releaseEarly) {
        return;
    }
    if (slot == 0U) {
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    } else {
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    }
}

__attribute__((always_inline)) __aicore__ inline void WaitOutputSlotFree(uint32_t slot)
{
    if (slot == 0U) {
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    } else {
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    }
}

__attribute__((always_inline)) __aicore__ inline void DupMask512(uint64_t ubBase, uint32_t off, uint16_t val)
{
    vector_dup(reinterpret_cast<__ubuf__ uint16_t*>(ubBase + static_cast<uint64_t>(off)), val, 2U, 1U, 1U, 8U, 0U);
}

__attribute__((always_inline)) __aicore__ inline void DupPackedMask512(
    uint64_t ubBase, uint32_t off, uint16_t evenVal, uint16_t oddVal)
{
    vector_dup(reinterpret_cast<__ubuf__ uint16_t*>(ubBase + static_cast<uint64_t>(off)), evenVal, 1U, 2U, 1U, 16U, 0U);
    vector_dup(
        reinterpret_cast<__ubuf__ uint16_t*>(ubBase + static_cast<uint64_t>(off + 32U)), oddVal, 1U, 2U, 1U, 16U, 0U);
}

// Mask slot offsets within each macro-bank mask region
struct BitPlaneMaskOffsets {
    // Packed Even/Odd 512B mask slot offsets for 31U Stockham-15 (C=32 forward)
    static constexpr uint32_t kP0_33_CC = 0U * 512U;
    static constexpr uint32_t kP0_0F_F0 = 1U * 512U;
    static constexpr uint32_t kP0_FF_00 = 2U * 512U;
    static constexpr uint32_t kP1_AA_55 = 0U * 512U;
    static constexpr uint32_t kP1_F0_0F = 1U * 512U;
    static constexpr uint32_t kP2_55_AA = 0U * 512U;
    static constexpr uint32_t kP2_CC_33 = 1U * 512U;

    // Stockham-15 full mask offsets (29U C=1 inverse and C=32 inverse)
    static constexpr uint32_t kS_5555 = 0U * 512U;
    static constexpr uint32_t kS_AAAA = 1U * 512U;
    static constexpr uint32_t kS_3333 = 2U * 512U;
    static constexpr uint32_t kS_CCCC = 3U * 512U;
    static constexpr uint32_t kS_0F0F = 4U * 512U;
    static constexpr uint32_t kS_F0F0 = 5U * 512U;
    static constexpr uint32_t kS_00FF = 6U * 512U;
    static constexpr uint32_t kS_FF00 = 7U * 512U;

    // MB1-as-scratch Stockham-13.5 mask slots
    static constexpr uint32_t kMS0_5555 = 0U * 512U;
    static constexpr uint32_t kMS0_3333 = 1U * 512U;
    static constexpr uint32_t kMS0_0F0F = 2U * 512U;
    static constexpr uint32_t kMS0_S4_00FF = 3U * 512U;
    static constexpr uint32_t kMS0_S4_FF00 = 4U * 512U;

    // Compact 8-mask Stockham-13.5 layout
    static constexpr uint32_t kM0_00FF = 0U * 512U;
    static constexpr uint32_t kM0_FF00 = 1U * 512U;
    static constexpr uint32_t kM1_5555 = 0U * 512U;
    static constexpr uint32_t kM1_3333 = 1U * 512U;
    static constexpr uint32_t kM1_0F0F = 2U * 512U;
    static constexpr uint32_t kM1_00FF = 3U * 512U;
    static constexpr uint32_t kM1_FF00 = 4U * 512U;
    static constexpr uint32_t kM2_5555 = 0U * 512U;
    static constexpr uint32_t kM2_3333 = 1U * 512U;
    static constexpr uint32_t kM2_0F0F = 2U * 512U;
};

template <uint32_t C_VAL, bool IS_INVERSE>
struct BitPlaneArenaConfig {
    static constexpr uint32_t kGroupBytes = 32U * C_VAL;
    static constexpr uint32_t kGroupBlocks = C_VAL;
    static constexpr uint32_t kGrpPerUnit = 32U / C_VAL;
    static constexpr bool kIsC32Fwd = (C_VAL == 32U && !IS_INVERSE);
    static constexpr bool kIsC32Inv = (C_VAL == 32U && IS_INVERSE);
    static constexpr bool kUseC8Inv17S = (C_VAL == 8U && IS_INVERSE);
    static constexpr bool kUseC8Fwd64B = (C_VAL == 8U && !IS_INVERSE);
    static constexpr bool kSingleOnlyKey = (C_VAL == 1U) || (C_VAL == 4U) || kUseC8Fwd64B;
    static constexpr bool kDualHotKey = (C_VAL == 16U && IS_INVERSE);
    static constexpr bool kPipeHotKey = (!kSingleOnlyKey) && (!kDualHotKey);
    static constexpr bool kUseStockham135 = !(C_VAL == 32U) && !(C_VAL == 1U && IS_INVERSE);
    static constexpr bool kUseC32FwdS15 = kIsC32Fwd;
    static constexpr bool kUseC16InvZeroPhc = (C_VAL == 16U && IS_INVERSE);
    static constexpr bool kUseMb1ScrS135 = (C_VAL == 4U) || (C_VAL == 8U && IS_INVERSE);
    static constexpr bool kUseC4InvZeroPhc = (C_VAL == 4U && IS_INVERSE);
    static constexpr bool kUseC1Local512 = (C_VAL == 1U && IS_INVERSE);
    static constexpr bool kUseCompactMasks = kUseStockham135 || kUseC32FwdS15;
    static constexpr bool kHasUnrolledPipe = (C_VAL == 32U) || (C_VAL == 16U) || kUseC8Inv17S;
    static constexpr bool kUseS56Single = (C_VAL == 4U && IS_INVERSE) || kUseC8Fwd64B;
    static constexpr bool kEarlyMte2 = (C_VAL == 32U);
    static constexpr bool kUsePadHalfS135 = (C_VAL == 1U && !IS_INVERSE);

    static constexpr uint32_t kFullTileUnits = (kUseCompactMasks && !kUsePadHalfS135) ? 31U : 29U;
    static constexpr uint32_t kTileBytes = kFullTileUnits * 1024U;
    static constexpr uint32_t kSlotPadBytes = kUsePadHalfS135 ? 512U : 0U;
    static constexpr uint32_t kMaxTileGroups = kTileBytes / kGroupBytes;
    static constexpr uint32_t kMaxSingle56KGrp =
        (C_VAL == 4U) ? 440U : (kUseC8Fwd64B ? BitPlaneHostUtil::kC8ForwardTileGroups : kMaxTileGroups);
    static constexpr uint32_t kSingleLimit = kUseS56Single ? kMaxSingle56KGrp : kMaxTileGroups;

    // Unified 48-Bank / 3-Macro-Bank Zero-Spill Arena (31U / 29U)
    static constexpr uint32_t kInUb0 = 256U;
    static constexpr uint32_t kInUb1 = kInUb0 + kTileBytes + kSlotPadBytes;
    static constexpr uint32_t kMasksMb0 = kUseCompactMasks ? 64000U : 59904U;
    static constexpr uint32_t kBufP0 = 65536U;
    static constexpr uint32_t kMasksMb1 = kUseCompactMasks ? 98304U : 96768U;
    static constexpr uint32_t kVaMeta = 102400U;
    static constexpr uint32_t kOutUb0 = 131072U;
    static constexpr uint32_t kOutUb1 = kOutUb0 + kTileBytes + kSlotPadBytes;
    static constexpr uint32_t kMasksMb2 = kUseCompactMasks ? 194560U : 190464U;

    static constexpr uint32_t kVaFullBufEIdx = 0U;
    static constexpr uint32_t kVaFullBufOIdx = 1U;
    static constexpr uint32_t kVaTailBufEIdx = 20U;
    static constexpr uint32_t kVaTailBufOIdx = 21U;

    // Arena S56-3MB: Single-tile 56 KB arena for C=4 inverse and C=8 forward
    static constexpr uint32_t kS56In = 256U;
    static constexpr uint32_t kS56MasksMb0 = 57856U;
    static constexpr uint32_t kS56Buf0 = 65536U;
    static constexpr uint32_t kS56MasksMb1 = 122880U;
    static constexpr uint32_t kS56VaMeta = 126976U;
    static constexpr uint32_t kS56Out = 131072U;
    static constexpr uint32_t kS56MasksMb2 = 188416U;

    template <uint32_t SL>
    __aicore__ static constexpr uint32_t SlotInOff()
    {
        return (SL == 0U) ? kInUb0 : kInUb1;
    }

    template <uint32_t SL>
    __aicore__ static constexpr uint32_t SlotOutOff()
    {
        return (SL == 0U) ? kOutUb0 : kOutUb1;
    }

    static_assert((kInUb0 & 511U) == 256U && (kInUb1 & 511U) == 256U, "In parities");
    static_assert((kBufP0 & 511U) == 0U && (kOutUb0 & 511U) == 0U && (kOutUb1 & 511U) == 0U, "Buf/Out parities");
    static_assert((kMasksMb0 & 511U) == 0U && (kMasksMb1 & 511U) == 0U && (kMasksMb2 & 511U) == 0U, "Mask parities");
    static_assert((kVaMeta & 4095U) == 0U && kVaMeta + 4096U <= 131072U, "VA meta");
    static_assert(
        kInUb0 + kTileBytes + kSlotPadBytes <= kInUb1 && kInUb1 + kTileBytes + kSlotPadBytes <= kMasksMb0 &&
            kMasksMb0 + (kUseCompactMasks ? 3U : 8U) * 512U <= 65536U &&
            kBufP0 + 256U + kTileBytes + kSlotPadBytes <= kMasksMb1 &&
            kMasksMb1 + (kUseCompactMasks ? 5U : 8U) * 512U <= kVaMeta &&
            kOutUb0 + kTileBytes + kSlotPadBytes <= kOutUb1 && kOutUb1 + kTileBytes + kSlotPadBytes <= kMasksMb2 &&
            kMasksMb2 + (kUseCompactMasks ? 3U : 8U) * 512U <= 196608U,
        "31U/29U zero-spill arena");
    static_assert((kS56In & 511U) == 256U && (kS56Buf0 & 511U) == 0U && (kS56Out & 511U) == 0U, "S56 parities");
    static_assert(
        (kS56MasksMb0 & 511U) == 0U && (kS56MasksMb1 & 511U) == 0U && (kS56MasksMb2 & 511U) == 0U, "S56 mask parities");
    static_assert(
        kS56In + 57344U <= kS56MasksMb0 && kS56MasksMb0 + 8U * 512U <= 65536U && kS56Buf0 + 57344U == kS56MasksMb1 &&
            kS56Buf0 + 256U + 56320U <= kS56MasksMb1 && kS56MasksMb1 + 8U * 512U <= kS56VaMeta &&
            kS56VaMeta + 2048U <= 131072U && kS56Out + 57344U == kS56MasksMb2 && kS56MasksMb2 + 8U * 512U <= 196608U,
        "S56 zero-spill arena");
};

} // namespace NsBitPlaneTransform

#endif // !defined(__DAV_C220_CUBE__)

#endif // BIT_PLANE_TRANSFORM_COMMON_H
