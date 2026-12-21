/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_GF2_POLY_WIDE32_OPS_HPP
#define CANN_CRYPTO_GF2_POLY_WIDE32_OPS_HPP

#include "gf2_poly_common.hpp"

namespace NsGf2Poly {

// Shared UB pointer alias, layout configuration, and 1-line vector/DMA wrappers for wide32 kernels.
using W32Ptr = UbPtr;

template <int32_t NW, int32_t MODE>
struct Wide32Cfg {
    static constexpr bool USE_V4 = (NW == 4 && MODE == OP_MODE_MUL_REDUCE);
    static constexpr int32_t V = USE_V4 ? 4 : 3;
    static constexpr int32_t TILE = 64 * V;
    static constexpr int32_t L = 64 * V;
    static constexpr int32_t W_BYTES = NW * 4;
    static constexpr int32_t OUT_NW = (MODE == OP_MODE_MUL) ? (2 * NW) : NW;
    static constexpr int32_t OUT_BYTES = OUT_NW * 4;
    static constexpr uint32_t IN_TILE_BYTES = static_cast<uint32_t>(TILE * W_BYTES);
    static constexpr uint32_t OUT_TILE_BYTES = static_cast<uint32_t>(TILE * OUT_BYTES);
    static constexpr int32_t C_BASE_VEC = (NW == 4) ? 512 : 550;
    static constexpr int32_t OUT_Y_VEC =
        (NW == 4) ? ((MODE == OP_MODE_MUL) ? 652 : 664) : ((MODE == OP_MODE_MUL) ? 608 : 632);
    static constexpr int32_t IN_A_VEC = (NW == 4) ? (USE_V4 ? 680 : 676) : 656;
    static constexpr int32_t MOD_POLY_VEC = USE_V4 ? 712 : 704;
    static constexpr uint32_t TOTAL_UB_BYTES = 736U * 256U;
};

static __aicore__ __attribute__((always_inline)) inline void W32RawGmToUb(
    W32Ptr dst, __gm__ uint8_t* src, uint32_t byteLen)
{
    UbGmToUbAlign8(dst, src, byteLen);
}

static __aicore__ __attribute__((always_inline)) inline void W32RawUbToGm(
    __gm__ uint8_t* dst, W32Ptr src, uint32_t byteLen)
{
    UbToGmAlign8(dst, src, byteLen);
}

static __aicore__ __attribute__((always_inline)) inline void W32RawGmToUb32B(
    W32Ptr dst, __gm__ uint8_t* src, uint32_t byteLen)
{
    UbGmToUb32B(dst, src, byteLen);
}

static __aicore__ __attribute__((always_inline)) inline void W32RawUbToGm32B(
    __gm__ uint8_t* dst, W32Ptr src, uint32_t byteLen)
{
    UbToGm32B(dst, src, byteLen);
}

static __aicore__ __attribute__((always_inline)) inline uint32_t W32LoadU32(W32Ptr base, uint32_t idx32)
{
    const uint64_t word64 = UbLoadU64(base, idx32 >> 1);
    return static_cast<uint32_t>(word64 >> ((idx32 & 1U) << 5));
}

static __aicore__ __attribute__((always_inline)) inline void W32StoreU32(W32Ptr base, uint32_t idx32, uint32_t val)
{
    UbStoreU32(base, idx32, val);
}

static __aicore__ __attribute__((always_inline)) inline void W32RawEnterWave16()
{
    SetMaskNorm();
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
}

static __aicore__ __attribute__((always_inline)) inline void W32EnterGatherCount32()
{
#if defined(__CCE_AICORE__)
    SetMaskCount();
    SetVectorMask<uint64_t>(0ULL, 64ULL);
#endif
}

static __aicore__ __attribute__((always_inline)) inline void W32GatherMaskU32(
    W32Ptr dst, W32Ptr src0, uint8_t patternMode, uint8_t repeatTimes, uint8_t src0BlockStride,
    uint16_t src0RepeatStride)
{
    UbGatherMask32(dst, src0, patternMode, repeatTimes, src0BlockStride, src0RepeatStride);
}

static __aicore__ __attribute__((always_inline)) inline void W32GatherU32(
    W32Ptr dst, W32Ptr src, W32Ptr off, uint8_t reps)
{
    UbGatherU32(dst, src, off, reps);
}

static __aicore__ __attribute__((always_inline)) inline void W32Brcb32(
    W32Ptr dst, W32Ptr src, uint8_t reps, uint16_t dBS, uint16_t dRS)
{
#if defined(__CCE_AICORE__)
    vbrcb((__ubuf__ uint32_t*)dst.p, (__ubuf__ uint32_t*)src.p, dBS, dRS, reps);
#else
    Brcb<uint32_t>(LocalTensor<uint32_t>(dst.p), LocalTensor<uint32_t>(src.p), reps, BrcbRepeatParams(dBS, dRS));
#endif
}

static __aicore__ __attribute__((always_inline)) inline void W32Dup32Raw(W32Ptr dst, int32_t val, uint8_t reps)
{
    UbDup32(dst, val, reps);
}

static __aicore__ __attribute__((always_inline)) inline void W32Dup16Strided(
    W32Ptr dst, int16_t val, uint8_t reps, uint16_t dBS, uint8_t dRS)
{
#if defined(__CCE_AICORE__)
    vector_dup((__ubuf__ int16_t*)dst.p, val, reps, dBS, 1, dRS, 8);
#else
    Duplicate<int16_t, false>(LocalTensor<int16_t>(dst.p), val, MASK_PLACEHOLDER, reps, dBS, dRS);
#endif
}

static __aicore__ __attribute__((always_inline)) inline void W32Or16(W32Ptr dst, W32Ptr s0, W32Ptr s1, uint8_t reps)
{
    UbVor(dst, s0, s1, reps, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
}

static __aicore__ __attribute__((always_inline)) inline void W32Copy16(W32Ptr dst, W32Ptr src, uint8_t reps)
{
    UbVshl16Strided(dst, src, 0U, reps, 1U, 1U, 8U, 8U);
}

static __aicore__ __attribute__((always_inline)) inline void W32Vshl0Strided16(
    W32Ptr dst, W32Ptr src, uint8_t reps, uint16_t dBS, uint16_t sBS, uint8_t dRS, uint8_t sRS)
{
    UbVshl16Strided(dst, src, 0U, reps, dBS, sBS, dRS, sRS);
}

static __aicore__ __attribute__((always_inline)) inline void W32And16(W32Ptr dst, W32Ptr s0, W32Ptr s1, uint8_t reps)
{
    UbVand(dst, s0, s1, reps, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
}

static __aicore__ __attribute__((always_inline)) inline void W32And16BcastFast(
    W32Ptr dst, W32Ptr s0, W32Ptr m0, W32Ptr m1, uint8_t reps)
{
    const BinaryRepeatParams rp{1, 1, 1, 16, 16, 0};
    const uint8_t r0 = static_cast<uint8_t>((reps + 1U) >> 1);
    const uint8_t r1 = static_cast<uint8_t>(reps >> 1);
    UbVand(dst, s0, m0, r0, rp);
    UbVand(dst.V(1), s0.V(1), m1, r1, rp);
}

static __aicore__ __attribute__((always_inline)) inline void W32And16BcastZeroCflt(
    W32Ptr dst, W32Ptr s0, W32Ptr m0, W32Ptr m1, uint8_t reps)
{
    const BinaryRepeatParams rp{1, 1, 1, 16, 16, 0};
    const uint8_t r0 = static_cast<uint8_t>((reps + 1U) >> 1);
    const uint8_t r1 = static_cast<uint8_t>(reps >> 1);
    UbVand(dst, s0, m0, r0, rp);
    if (r1 > 0U) {
        UbVand(dst.V(1), s0.V(1), m1, r1, rp);
    }
}

static __aicore__ __attribute__((always_inline)) inline void W32Sub16(W32Ptr dst, W32Ptr s0, W32Ptr s1, uint8_t reps)
{
    UbVsub16(dst, s0, s1, reps, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
}

static __aicore__ __attribute__((always_inline)) inline void W32Add32(W32Ptr dst, W32Ptr s0, W32Ptr s1, uint8_t reps)
{
    UbVadd32(dst, s0, s1, reps);
}

static __aicore__ __attribute__((always_inline)) inline void W32Mul32(W32Ptr dst, W32Ptr s0, W32Ptr s1, uint8_t reps)
{
    UbVmul32(dst, s0, s1, reps);
}

static __aicore__ __attribute__((always_inline)) inline void W32Shl32(W32Ptr dst, W32Ptr src, uint32_t sh, uint8_t reps)
{
    UbVshl32(dst, src, sh, reps);
}

static __aicore__ __attribute__((always_inline)) inline void W32Shr32(W32Ptr dst, W32Ptr src, uint32_t sh, uint8_t reps)
{
    UbVshr32(dst, src, sh, reps);
}

static __aicore__ __attribute__((always_inline)) inline void W32RawOr16Strided(
    W32Ptr dst, W32Ptr s0, W32Ptr s1, uint8_t reps, uint8_t dBS, uint8_t s0BS, uint8_t s1BS, uint8_t dRS, uint8_t s0RS,
    uint8_t s1RS)
{
    UbVor(dst, s0, s1, reps, BinaryRepeatParams{dBS, s0BS, s1BS, dRS, s0RS, s1RS});
}

static __aicore__ __attribute__((always_inline)) inline void W32RawAnd16Strided(
    W32Ptr dst, W32Ptr s0, W32Ptr s1, uint8_t reps, uint8_t dBS, uint8_t s0BS, uint8_t s1BS, uint8_t dRS, uint8_t s0RS,
    uint8_t s1RS)
{
    UbVand(dst, s0, s1, reps, BinaryRepeatParams{dBS, s0BS, s1BS, dRS, s0RS, s1RS});
}

static __aicore__ __attribute__((always_inline)) inline void W32SetVaSrcInterleave8(W32Ptr u, uint64_t limbByteStep)
{
    const uint64_t sBase = reinterpret_cast<uint64_t>(u.p);
    uint64_t va2[8];
    uint64_t va3[8];
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
        const uint64_t limbAddr = sBase + static_cast<uint64_t>(i) * limbByteStep;
        va2[i] = limbAddr;
        va3[i] = limbAddr + 32ULL;
    }
    set_va_reg_sb(VA2, va2);
    set_va_reg_sb(VA3, va3);
}

static __aicore__ __attribute__((always_inline)) inline void W32SetVaB32Interleave8(W32Ptr outY, W32Ptr u)
{
    RawSetVaDst16Pair(reinterpret_cast<uint64_t>(outY.p), 32ULL, 256ULL);
    W32SetVaSrcInterleave8(u, 768ULL);
}

static __aicore__ __attribute__((always_inline)) inline void W32SetVaSrcInterleave8V1(W32Ptr u)
{
    W32SetVaSrcInterleave8(u, 256ULL);
}

static __aicore__ __attribute__((always_inline)) inline void W32StoreVaEntry(
    W32Ptr vaTbl, int32_t pairBase64, int32_t lane16, uint64_t byteAddr)
{
    UbStoreVaEntry(vaTbl, pairBase64, lane16, byteAddr);
}

static __aicore__ __attribute__((always_inline)) inline void W32LoadVa32FromUb(W32Ptr tbl) { UbLoadVa32FromUb(tbl); }

template <bool SRC_ODD, int32_t MIDX, bool DST_SB2>
static __aicore__ __attribute__((always_inline)) inline void MaskDual(W32Ptr dst, W32Ptr src, W32Ptr u, uint8_t reps)
{
    constexpr int32_t mBase = (DST_SB2 ? 244 : 724) + 2 * MIDX;
    if constexpr (!SRC_ODD) {
        W32And16BcastFast(dst, src, u.V(mBase + 1), u.V(mBase + 0), reps);
    } else {
        W32And16BcastFast(dst, src, u.V(mBase + 0), u.V(mBase + 1), reps);
    }
}

} // namespace NsGf2Poly

#endif
