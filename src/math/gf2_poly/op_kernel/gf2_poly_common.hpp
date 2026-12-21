/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_GF2_POLY_COMMON_HPP
#define CANN_CRYPTO_GF2_POLY_COMMON_HPP

#include "kernel_operator.h"
#include "gf2_poly_tiling_data.h"
#include "gf2_poly_ub_ops.hpp"

namespace NsGf2Poly {

// Shared constants, core partitioning, DMA helpers, and raw CCE vector/5HD intrinsics.

using namespace AscendC;

constexpr int32_t OP_MODE_MUL = 0;
constexpr int32_t OP_MODE_MUL_REDUCE = 1;
constexpr int32_t OP_MODE_REDUCE = 2;

static __aicore__ inline void ComputeCoreRange(
    const Gf2PolyTilingData* td, int64_t blockIdx, int64_t& startRow, int64_t& coreRows)
{
    const int64_t totalRows = td->totalRows;
    const int64_t align = td->coreAlign;
    const int64_t usedCores = td->usedCores;
    if (blockIdx >= usedCores || align == 0 || align < 0 || usedCores == 0 || usedCores < 0) {
        startRow = 0;
        coreRows = 0;
        return;
    }
    const int64_t totalUnits = (totalRows + align - 1) / align;
    const int64_t q = totalUnits / usedCores;
    const int64_t rem = totalUnits % usedCores;
    int64_t unitStart = 0;
    int64_t unitCnt = 0;
    if (blockIdx < rem) {
        unitStart = blockIdx * (q + 1);
        unitCnt = q + 1;
    } else {
        unitStart = rem * (q + 1) + (blockIdx - rem) * q;
        unitCnt = q;
    }
    startRow = unitStart * align;
    int64_t endRow = (unitStart + unitCnt) * align;
    if (endRow > totalRows) {
        endRow = totalRows;
    }
    coreRows = (endRow > startRow) ? (endRow - startRow) : 0;
}

static __aicore__ inline void CopyGmToUbBytes(
    const LocalTensor<uint8_t>& dst, const GlobalTensor<uint8_t>& src, int64_t gmOffset, uint32_t byteLen)
{
    if ((byteLen & 31U) == 0U) {
        DataCopy(dst, src[gmOffset], byteLen);
    } else {
        DataCopyExtParams copyParams{1, byteLen, 0, 0, 0};
        DataCopyPadExtParams<uint8_t> padParams{false, 0, 0, 0};
        DataCopyPad(dst, src[gmOffset], copyParams, padParams);
    }
}

static __aicore__ inline void CopyUbToGmBytes(
    const GlobalTensor<uint8_t>& dst, int64_t gmOffset, const LocalTensor<uint8_t>& src, uint32_t byteLen)
{
    if ((byteLen & 31U) == 0U) {
        DataCopy(dst[gmOffset], src, byteLen);
    } else {
        DataCopyExtParams outParams{1, byteLen, 0, 0, 0};
        DataCopyPad(dst[gmOffset], src, outParams);
    }
}

// ============================================================================
// Raw CCE Vector Intrinsics (`<cce_aicore_intrinsics.h>` via `"kernel_operator.h"`)
// Bypasses `bisheng`'s `-mllvm -api-deps-filter` per-call `BAR.V` (`0x40e00400`) injection
// SAFETY CONTRACT:
// 1. Within a wave, all operands written by `RawV*` MUST be disjoint from all operands read/written in the SAME wave.
// 2. Between two waves with RAW / WAR / WAW dependencies, call `PipeBarrier<PIPE_V>()` explicitly.
// 3. Before entering a `RawV*` block after `AscendC::GatherMask` / `TransDataTo5HD` / `Duplicate` / `Brcb` / `Gather`
// (or before leaving a `RawV*` block into `AscendC::*` / `EnQue` / `FreeTensor` / `SetFlag<HardEvent::V_MTE3>`),
// call `PipeBarrier<PIPE_V>()` explicitly
// ============================================================================
template <typename TD, typename TS0, typename TS1>
static __aicore__ inline void RawVor(
    const LocalTensor<TD>& dst, const LocalTensor<TS0>& src0, const LocalTensor<TS1>& src1, uint8_t repeatTime,
    const BinaryRepeatParams& rp)
{
#if defined(__CCE_AICORE__)
    vor((__ubuf__ int16_t*)dst.GetPhyAddr(), (__ubuf__ int16_t*)src0.GetPhyAddr(), (__ubuf__ int16_t*)src1.GetPhyAddr(),
        repeatTime, rp.dstBlkStride, rp.src0BlkStride, rp.src1BlkStride, rp.dstRepStride, rp.src0RepStride,
        rp.src1RepStride);
#else
    Or<int16_t, false>(
        dst.template ReinterpretCast<int16_t>(), src0.template ReinterpretCast<int16_t>(),
        src1.template ReinterpretCast<int16_t>(), MASK_PLACEHOLDER, repeatTime, rp);
#endif
}

template <typename TD, typename TS0, typename TS1>
static __aicore__ inline void RawVand(
    const LocalTensor<TD>& dst, const LocalTensor<TS0>& src0, const LocalTensor<TS1>& src1, uint8_t repeatTime,
    const BinaryRepeatParams& rp)
{
#if defined(__CCE_AICORE__)
    vand(
        (__ubuf__ int16_t*)dst.GetPhyAddr(), (__ubuf__ int16_t*)src0.GetPhyAddr(), (__ubuf__ int16_t*)src1.GetPhyAddr(),
        repeatTime, rp.dstBlkStride, rp.src0BlkStride, rp.src1BlkStride, rp.dstRepStride, rp.src0RepStride,
        rp.src1RepStride);
#else
    And<int16_t, false>(
        dst.template ReinterpretCast<int16_t>(), src0.template ReinterpretCast<int16_t>(),
        src1.template ReinterpretCast<int16_t>(), MASK_PLACEHOLDER, repeatTime, rp);
#endif
}

template <typename T>
static __aicore__ inline void RawVsub(
    const LocalTensor<T>& dst, const LocalTensor<T>& src0, const LocalTensor<T>& src1, uint8_t repeatTime,
    const BinaryRepeatParams& rp)
{
#if defined(__CCE_AICORE__)
    vsub(
        (__ubuf__ T*)dst.GetPhyAddr(), (__ubuf__ T*)src0.GetPhyAddr(), (__ubuf__ T*)src1.GetPhyAddr(), repeatTime,
        rp.dstBlkStride, rp.src0BlkStride, rp.src1BlkStride, rp.dstRepStride, rp.src0RepStride, rp.src1RepStride);
#else
    if constexpr (sizeof(T) == 4) {
        SetVectorMask<int32_t>(0ULL, FULL_MASK);
        Sub<T, false>(dst, src0, src1, MASK_PLACEHOLDER, repeatTime, rp);
        SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
    } else {
        Sub<T, false>(dst, src0, src1, MASK_PLACEHOLDER, repeatTime, rp);
    }
#endif
}

template <typename T>
static __aicore__ inline void RawVadd(
    const LocalTensor<T>& dst, const LocalTensor<T>& src0, const LocalTensor<T>& src1, uint8_t repeatTime,
    const BinaryRepeatParams& rp)
{
#if defined(__CCE_AICORE__)
    vadd(
        (__ubuf__ T*)dst.GetPhyAddr(), (__ubuf__ T*)src0.GetPhyAddr(), (__ubuf__ T*)src1.GetPhyAddr(), repeatTime,
        rp.dstBlkStride, rp.src0BlkStride, rp.src1BlkStride, rp.dstRepStride, rp.src0RepStride, rp.src1RepStride);
#else
    if constexpr (sizeof(T) == 4) {
        SetVectorMask<int32_t>(0ULL, FULL_MASK);
        Add<T, false>(dst, src0, src1, MASK_PLACEHOLDER, repeatTime, rp);
        SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
    } else {
        Add<T, false>(dst, src0, src1, MASK_PLACEHOLDER, repeatTime, rp);
    }
#endif
}

template <typename T>
static __aicore__ inline void RawVmul(
    const LocalTensor<T>& dst, const LocalTensor<T>& src0, const LocalTensor<T>& src1, uint8_t repeatTime,
    const BinaryRepeatParams& rp)
{
#if defined(__CCE_AICORE__)
    vmul(
        (__ubuf__ T*)dst.GetPhyAddr(), (__ubuf__ T*)src0.GetPhyAddr(), (__ubuf__ T*)src1.GetPhyAddr(), repeatTime,
        rp.dstBlkStride, rp.src0BlkStride, rp.src1BlkStride, rp.dstRepStride, rp.src0RepStride, rp.src1RepStride);
#else
    if constexpr (sizeof(T) == 4) {
        SetVectorMask<int32_t>(0ULL, FULL_MASK);
        Mul<T, false>(dst, src0, src1, MASK_PLACEHOLDER, repeatTime, rp);
        SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
    } else {
        Mul<T, false>(dst, src0, src1, MASK_PLACEHOLDER, repeatTime, rp);
    }
#endif
}

template <typename T>
static __aicore__ inline void RawVmuls(
    const LocalTensor<T>& dst, const LocalTensor<T>& src, T scalarValue, uint8_t repeatTime,
    const UnaryRepeatParams& rp)
{
#if defined(__CCE_AICORE__)
    vmuls(
        (__ubuf__ T*)dst.GetPhyAddr(), (__ubuf__ T*)src.GetPhyAddr(), scalarValue, repeatTime,
        static_cast<uint16_t>(rp.dstBlkStride), static_cast<uint16_t>(rp.srcBlkStride),
        static_cast<uint16_t>(rp.dstRepStride), static_cast<uint16_t>(rp.srcRepStride));
#else
    if constexpr (sizeof(T) == 4) {
        SetVectorMask<int32_t>(0ULL, FULL_MASK);
        Muls<T, false>(dst, src, scalarValue, MASK_PLACEHOLDER, repeatTime, rp);
        SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
    } else {
        Muls<T, false>(dst, src, scalarValue, MASK_PLACEHOLDER, repeatTime, rp);
    }
#endif
}

template <typename T>
static __aicore__ inline void RawVshl(
    const LocalTensor<T>& dst, const LocalTensor<T>& src, T scalarValue, uint8_t repeatTime,
    const UnaryRepeatParams& rp)
{
#if defined(__CCE_AICORE__)
    vshl(
        (__ubuf__ T*)dst.GetPhyAddr(), (__ubuf__ T*)src.GetPhyAddr(), static_cast<uint32_t>(scalarValue), repeatTime,
        static_cast<uint16_t>(rp.dstBlkStride), static_cast<uint16_t>(rp.srcBlkStride),
        static_cast<uint16_t>(rp.dstRepStride), static_cast<uint16_t>(rp.srcRepStride));
#else
    if constexpr (sizeof(T) == 4) {
        SetVectorMask<int32_t>(0ULL, FULL_MASK);
        ShiftLeft<T, false>(dst, src, scalarValue, MASK_PLACEHOLDER, repeatTime, rp);
        SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
    } else {
        ShiftLeft<T, false>(dst, src, scalarValue, MASK_PLACEHOLDER, repeatTime, rp);
    }
#endif
}

template <typename T>
static __aicore__ inline void RawVshr(
    const LocalTensor<T>& dst, const LocalTensor<T>& src, T scalarValue, uint8_t repeatTime,
    const UnaryRepeatParams& rp)
{
#if defined(__CCE_AICORE__)
    vshr(
        (__ubuf__ T*)dst.GetPhyAddr(), (__ubuf__ T*)src.GetPhyAddr(), static_cast<uint32_t>(scalarValue), repeatTime,
        rp.dstBlkStride, rp.srcBlkStride, static_cast<uint16_t>(rp.dstRepStride),
        static_cast<uint16_t>(rp.srcRepStride), false);
#else
    if constexpr (sizeof(T) == 4) {
        SetVectorMask<int32_t>(0ULL, FULL_MASK);
        ShiftRight<T, false>(dst, src, scalarValue, MASK_PLACEHOLDER, repeatTime, rp, false);
        SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
    } else {
        ShiftRight<T, false>(dst, src, scalarValue, MASK_PLACEHOLDER, repeatTime, rp, false);
    }
#endif
}

// ============================================================================
// Raw `dav-c220-vec` Hardware VA-Register (`VA0..VA3`) + `scatter_vnchwconv_b16 / b8` Helpers
// Eliminates `LocalTensor[16]` stack spills, non-unrolled `SetVaReg` loops, `#pragma begin_pipe(V)`
// `InsertSync` stalls, and outlined `AscendC::TransDataTo5HD` COMDAT `.text` set conflicts.
// Note: `VA0..VA1` hold the 16 destination 32B-aligned UB addresses; `VA2..VA3` hold the 16 source UB addresses.
// `VA0..VA3` are preserved across `vor/vand/vadd/vsub/vmul/vshl/vshr/vreducev2/DataCopy` — preload ONCE before
// the tile loop whenever UB addresses are fixed, or update only the changing side (`Dst` or `Src`)
// ============================================================================
static __aicore__ inline void RawSetVaDst16Linear(uint64_t dstBaseAddr, uint64_t dstByteStep)
{
    uint64_t va0[8];
    uint64_t va1[8];
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
        va0[i] = dstBaseAddr + static_cast<uint64_t>(i) * dstByteStep;
        va1[i] = dstBaseAddr + static_cast<uint64_t>(8 + i) * dstByteStep;
    }
    set_va_reg_sb(VA0, va0);
    set_va_reg_sb(VA1, va1);
}

static __aicore__ inline void RawSetVaSrc16Linear(uint64_t srcBaseAddr, uint64_t srcByteStep)
{
    uint64_t va2[8];
    uint64_t va3[8];
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
        va2[i] = srcBaseAddr + static_cast<uint64_t>(i) * srcByteStep;
        va3[i] = srcBaseAddr + static_cast<uint64_t>(8 + i) * srcByteStep;
    }
    set_va_reg_sb(VA2, va2);
    set_va_reg_sb(VA3, va3);
}

static __aicore__ inline void RawSetVa16Linear(
    uint64_t dstBaseAddr, uint64_t dstByteStep, uint64_t srcBaseAddr, uint64_t srcByteStep)
{
    RawSetVaDst16Linear(dstBaseAddr, dstByteStep);
    RawSetVaSrc16Linear(srcBaseAddr, srcByteStep);
}

template <typename TD, typename TS>
static __aicore__ inline void RawSetVa16Linear(
    const LocalTensor<TD>& dstBase, uint64_t dstByteStep, const LocalTensor<TS>& srcBase, uint64_t srcByteStep)
{
    RawSetVa16Linear(
        reinterpret_cast<uint64_t>(dstBase.GetPhyAddr()), dstByteStep, reinterpret_cast<uint64_t>(srcBase.GetPhyAddr()),
        srcByteStep);
}

static __aicore__ inline void RawSetVaSrc16Pair(uint64_t srcBaseAddr, uint64_t pairByteStep, uint64_t oddByteOff)
{
    uint64_t va2[8];
    uint64_t va3[8];
#pragma unroll
    for (int32_t k = 0; k < 4; ++k) {
        const uint64_t b0 = srcBaseAddr + static_cast<uint64_t>(k) * pairByteStep;
        const uint64_t b1 = srcBaseAddr + static_cast<uint64_t>(4 + k) * pairByteStep;
        va2[2 * k] = b0;
        va2[2 * k + 1] = b0 + oddByteOff;
        va3[2 * k] = b1;
        va3[2 * k + 1] = b1 + oddByteOff;
    }
    set_va_reg_sb(VA2, va2);
    set_va_reg_sb(VA3, va3);
}

static __aicore__ inline void RawSetVaDst16Pair(uint64_t dstBaseAddr, uint64_t pairByteStep, uint64_t oddByteOff)
{
    uint64_t va0[8];
    uint64_t va1[8];
#pragma unroll
    for (int32_t k = 0; k < 4; ++k) {
        const uint64_t b0 = dstBaseAddr + static_cast<uint64_t>(k) * pairByteStep;
        const uint64_t b1 = dstBaseAddr + static_cast<uint64_t>(4 + k) * pairByteStep;
        va0[2 * k] = b0;
        va0[2 * k + 1] = b0 + oddByteOff;
        va1[2 * k] = b1;
        va1[2 * k + 1] = b1 + oddByteOff;
    }
    set_va_reg_sb(VA0, va0);
    set_va_reg_sb(VA1, va1);
}

static __aicore__ inline void RawSetVa16Addrs(uint64_t (&dstAddrs)[16], uint64_t (&srcAddrs)[16])
{
    set_va_reg_sb(VA0, dstAddrs);
    set_va_reg_sb(VA1, dstAddrs + 8);
    set_va_reg_sb(VA2, srcAddrs);
    set_va_reg_sb(VA3, srcAddrs + 8);
}

static __aicore__ inline void RawVnchwconvB16(uint8_t repeatTimes, uint16_t dstRepStride, uint16_t srcRepStride)
{
    scatter_vnchwconv_b16(VA0, VA2, repeatTimes, dstRepStride, srcRepStride);
}

static __aicore__ inline void RawVnchwconvB8(
    uint8_t repeatTimes, uint16_t dstRepStride, uint16_t srcRepStride, bool dstHighHalf = false,
    bool srcHighHalf = false)
{
    scatter_vnchwconv_b8(VA0, VA2, repeatTimes, dstRepStride, srcRepStride, dstHighHalf, srcHighHalf);
}

} // namespace NsGf2Poly

#endif
