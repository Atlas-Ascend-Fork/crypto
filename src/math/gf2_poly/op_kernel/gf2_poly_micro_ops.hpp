/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_GF2_POLY_MICRO_OPS_HPP
#define CANN_CRYPTO_GF2_POLY_MICRO_OPS_HPP

#include "gf2_poly_common.hpp"

namespace NsGf2Poly {

using MicroPtr = UbPtr;

template <uint32_t UB_BYTES = 736U * 256U>
struct MicroUbArena {
#if !defined(__CCE_AICORE__)
    TPipe microPipe;
    TBuf<TPosition::VECCALC> microBuf;
#endif
    __aicore__ __attribute__((always_inline)) inline MicroPtr AllocBase()
    {
#if defined(__CCE_AICORE__)
        return MicroPtr(reinterpret_cast<__ubuf__ uint8_t*>(0));
#else
        microPipe.InitBuffer(microBuf, UB_BYTES);
        return MicroPtr(microBuf.Get<uint8_t>().GetPhyAddr());
#endif
    }
};

static __aicore__ __attribute__((always_inline)) inline void MicroEnterGatherCount32()
{
#if defined(__CCE_AICORE__)
    SetMaskCount();
    SetVectorMask<uint64_t>(0ULL, 64ULL);
#endif
}

static __aicore__ __attribute__((always_inline)) inline void MicroEnterGatherCount16()
{
#if defined(__CCE_AICORE__)
    SetMaskCount();
    SetVectorMask<uint64_t>(0ULL, 128ULL);
#endif
}

template <bool S0_ODD, uint8_t HALF_REPS = 12U>
static __aicore__ __attribute__((always_inline)) inline void MPAndRp16(MicroPtr dst, MicroPtr s0, MicroPtr maskBaseEven)
{
    const MicroPtr m0 = S0_ODD ? maskBaseEven : maskBaseEven.B(256);
    const MicroPtr m1 = S0_ODD ? maskBaseEven.B(256) : maskBaseEven;
    const BinaryRepeatParams rp16{1, 1, 1, 16, 16, 0};
    UbVand(dst, s0, m0, HALF_REPS, rp16);
    UbVand(dst.B(256), s0.B(256), m1, HALF_REPS, rp16);
}

static __aicore__ __attribute__((always_inline)) inline void MicroSetInterleave128Va(MicroPtr yOut, MicroPtr lo)
{
    const uint64_t yAddr = reinterpret_cast<uint64_t>(yOut.p);
    const uint64_t ySoaAddr = reinterpret_cast<uint64_t>(lo.p);
    uint64_t va0[8];
    uint64_t va1[8];
    uint64_t va2[8];
    uint64_t va3[8];
#pragma unroll
    for (int32_t c = 0; c < 4; ++c) {
        va0[2 * c] = yAddr + static_cast<uint64_t>(c) * 32ULL;
        va0[2 * c + 1] = yAddr + static_cast<uint64_t>(8 + c) * 32ULL;
        va1[2 * c] = yAddr + static_cast<uint64_t>(4 + c) * 32ULL;
        va1[2 * c + 1] = yAddr + static_cast<uint64_t>(12 + c) * 32ULL;
    }
#pragma unroll
    for (int32_t w = 0; w < 4; ++w) {
        const uint64_t lw = ySoaAddr + static_cast<uint64_t>(w) * 256ULL;
        va2[w] = lw;
        va2[4 + w] = lw + 32ULL;
        va3[w] = lw + 64ULL;
        va3[4 + w] = lw + 96ULL;
    }
    set_va_reg_sb(VA0, va0);
    set_va_reg_sb(VA1, va1);
    set_va_reg_sb(VA2, va2);
    set_va_reg_sb(VA3, va3);
}

static __aicore__ __attribute__((always_inline)) inline void MicroPenta128TransposeAndShiftWaves(
    MicroPtr u0, uint8_t inReps, uint16_t inDstRS, uint16_t inSrcRS, uint32_t e1, uint32_t e2, uint32_t e3)
{
    const BinaryRepeatParams binCont{1, 1, 1, 8, 8, 8};
    const MicroPtr lo = u0.B(32 * 256);
    const MicroPtr hi = u0.B(257 * 256);

    scatter_vnchwconv_b32(VA0, VA2, inReps, inDstRS, inSrcRS);
    PipeBarrier<PIPE_V>();

    UbVor(u0.B(512 * 256), lo, hi, 4U, binCont);
    UbVand(u0.B(517 * 256), lo, hi, 4U, binCont);
    UbVand(u0.B(522 * 256), hi.B(3 * 256), u0.B(27 * 256), 1U, binCont);
    UbVand(u0.B(524 * 256), hi.B(3 * 256), u0.B(29 * 256), 1U, binCont);
    UbVand(u0.B(526 * 256), hi.B(3 * 256), u0.B(31 * 256), 1U, binCont);
    UbVshr32(u0.B(529 * 256), hi, 32U - e1, 4U);
    UbVshr32(u0.B(537 * 256), hi, 32U - e2, 4U);
    UbVshr32(u0.B(545 * 256), hi, 32U - e3, 4U);
    UbVshl32(u0.B(40 * 256), hi, e1, 4U);
    UbVshl32(u0.B(48 * 256), hi, e2, 4U);
    UbVshl32(u0.B(56 * 256), hi, e3, 4U);
    PipeBarrier<PIPE_V>();
}

static __aicore__ __attribute__((always_inline)) inline void MicroPenta128BuildCarriesAndPairsWaves(
    MicroPtr u0, uint32_t e1, uint32_t e2, uint32_t e3)
{
    const BinaryRepeatParams binCont{1, 1, 1, 8, 8, 8};
    const MicroPtr S1 = u0.B(40 * 256);
    const MicroPtr S2 = u0.B(48 * 256);
    const MicroPtr S3 = u0.B(56 * 256);
    const MicroPtr lh = u0.B(64 * 256);
    const MicroPtr d1 = u0.B(80 * 256);
    const MicroPtr d2 = u0.B(82 * 256);
    const MicroPtr d3 = u0.B(84 * 256);
    const MicroPtr H1 = u0.B(273 * 256);
    const MicroPtr H2 = u0.B(280 * 256);
    const MicroPtr H3 = u0.B(289 * 256);
    const MicroPtr c12 = u0.B(297 * 256);
    const MicroPtr c13 = u0.B(299 * 256);
    const MicroPtr c23 = u0.B(301 * 256);
    const MicroPtr R1 = u0.B(529 * 256);
    const MicroPtr R2 = u0.B(537 * 256);
    const MicroPtr R3 = u0.B(545 * 256);

    UbVor(H1, S1, R1.B(3 * 256), 1U, binCont);
    UbVor(H1.B(256), S1.B(256), R1, 3U, binCont);
    UbVor(H2, S2, R2.B(3 * 256), 1U, binCont);
    UbVor(H2.B(256), S2.B(256), R2, 3U, binCont);
    UbVor(H3, S3, R3.B(3 * 256), 1U, binCont);
    UbVor(H3.B(256), S3.B(256), R3, 3U, binCont);
    UbVshr32(c12, u0.B(522 * 256), 32U - e1 - e2, 1U);
    UbVshr32(c13, u0.B(524 * 256), 32U - e1 - e3, 1U);
    UbVshr32(c23, u0.B(526 * 256), 32U - e2 - e3, 1U);
    UbVsub16(lh, u0.B(512 * 256), u0.B(517 * 256), 4U, binCont);
    UbVshl32(d1, R1.B(3 * 256), e1, 1U);
    UbVshl32(d2, R2.B(3 * 256), e2, 1U);
    UbVshl32(d3, R3.B(3 * 256), e3, 1U);
    PipeBarrier<PIPE_V>();

    UbVor(u0.B(512 * 256), lh, H1, 4U, binCont);
    UbVand(u0.B(517 * 256), lh, H1, 4U, binCont);
    UbVor(u0.B(522 * 256), H2, H3, 4U, binCont);
    UbVand(u0.B(527 * 256), H2, H3, 4U, binCont);
    UbVor(u0.B(532 * 256), d1, c13, 1U, binCont);
    UbVand(u0.B(533 * 256), d1, c13, 1U, binCont);
    UbVor(u0.B(534 * 256), c12, d2, 1U, binCont);
    UbVor(u0.B(535 * 256), c23, d3, 1U, binCont);
    PipeBarrier<PIPE_V>();
}

static __aicore__ __attribute__((always_inline)) inline void MicroPenta128CombineAndInterleaveWaves(
    MicroPtr u0, MicroPtr yOut, uint8_t outReps, uint16_t outDstRS, uint16_t outSrcRS)
{
    const BinaryRepeatParams binCont{1, 1, 1, 8, 8, 8};
    const MicroPtr lo = u0.B(32 * 256);
    const MicroPtr pA = u0.B(64 * 256);
    const MicroPtr dc = u0.B(80 * 256);
    const MicroPtr pB = u0.B(273 * 256);
    const MicroPtr tE = u0.B(280 * 256);
    const MicroPtr tO = u0.B(281 * 256);
    const MicroPtr yOr = u0.B(512 * 256);
    const MicroPtr yAnd = u0.B(517 * 256);
    const MicroPtr top0 = u0.B(521 * 256);

    UbVsub16(pA, yOr, yAnd, 4U, binCont);
    UbVsub16(pB, u0.B(522 * 256), u0.B(527 * 256), 4U, binCont);
    UbVsub16(dc, u0.B(532 * 256), u0.B(533 * 256), 1U, binCont);
    UbVor(tE, u0.B(534 * 256), u0.B(535 * 256), 1U, binCont);
    UbVand(tO, u0.B(534 * 256), u0.B(535 * 256), 1U, binCont);
    PipeBarrier<PIPE_V>();

    UbVor(yOr, pA, pB, 4U, binCont);
    UbVand(yAnd, pA, pB, 4U, binCont);
    UbVsub16(top0, tE, tO, 1U, binCont);
    PipeBarrier<PIPE_V>();

    UbVor(tE, dc, top0, 1U, binCont);
    UbVand(tO, dc, top0, 1U, binCont);
    UbVsub16(lo, yOr, yAnd, 4U, binCont);
    PipeBarrier<PIPE_V>();

    UbVsub16(top0, tE, tO, 1U, binCont);
    MicroSetInterleave128Va(yOut, lo);
    PipeBarrier<PIPE_V>();

    UbVor(tE, lo, top0, 1U, binCont);
    UbVand(tO, lo, top0, 1U, binCont);
    PipeBarrier<PIPE_V>();

    UbVsub16(lo, tE, tO, 1U, binCont);
    PipeBarrier<PIPE_V>();

    scatter_vnchwconv_b32(VA0, VA2, outReps, outDstRS, outSrcRS);
    PipeBarrier<PIPE_V>();
}

static __aicore__ __attribute__((always_inline)) inline void MicroProcessPenta128B32(
    MicroPtr u0, MicroPtr yOut, uint32_t curRows, uint32_t e1, uint32_t e2, uint32_t e3)
{
    const uint8_t inReps = static_cast<uint8_t>((curRows + 15U) >> 4);
    const uint16_t inDstRS = (inReps == 1U) ? 0U : 2U;
    const uint16_t inSrcRS = (inReps == 1U) ? 0U : 16U;
    const uint8_t outReps = (curRows <= 32U) ? 1U : 2U;
    const uint16_t outDstRS = (outReps == 1U) ? 0U : 16U;
    const uint16_t outSrcRS = (outReps == 1U) ? 0U : 4U;

    MicroPenta128TransposeAndShiftWaves(u0, inReps, inDstRS, inSrcRS, e1, e2, e3);
    MicroPenta128BuildCarriesAndPairsWaves(u0, e1, e2, e3);
    MicroPenta128CombineAndInterleaveWaves(u0, yOut, outReps, outDstRS, outSrcRS);
}

static __aicore__ __attribute__((always_inline)) inline void MicroReduceScalarRow128(
    uint64_t h0, uint64_t h1, uint64_t q0, uint64_t q1, uint64_t& y0, uint64_t& y1)
{
    uint64_t rem0 = 0ULL;
    uint64_t rem1 = 0ULL;
    const uint64_t hwArr[2] = {h0, h1};
#pragma unroll 1
    for (int32_t q = 1; q >= 0; --q) {
        const uint64_t hw = hwArr[q];
#pragma unroll 1
        for (int32_t b = 63; b >= 0; --b) {
            const uint64_t topBit = ((rem1 >> 63) ^ (hw >> b)) & 1ULL;
            rem1 = (rem1 << 1) | (rem0 >> 63);
            rem0 <<= 1;
            const uint64_t mask = 0ULL - topBit;
            rem0 ^= q0 & mask;
            rem1 ^= q1 & mask;
        }
    }
    y0 ^= rem0;
    y1 ^= rem1;
}

static __aicore__ __attribute__((always_inline)) inline void MicroProcessColdScalar128(
    MicroPtr tPtr, MicroPtr yPtr, uint32_t curRows, uint64_t q0, uint64_t q1, bool isZero)
{
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    const bool isCyclo = ((q0 & q1) == ~0ULL);
#pragma unroll 1
    for (uint32_t r = 0; r < curRows; ++r) {
        uint64_t y0 = UbLoadU64(tPtr, 4U * r + 0U);
        uint64_t y1 = UbLoadU64(tPtr, 4U * r + 1U);
        if (!isZero) {
            const uint64_t h0 = UbLoadU64(tPtr, 4U * r + 2U);
            const uint64_t h1 = UbLoadU64(tPtr, 4U * r + 3U);
            if (isCyclo) {
                const uint64_t neg = 0ULL - (h0 & 1ULL);
                y0 ^= ((h0 >> 1) | (h1 << 63)) ^ neg;
                y1 ^= (h1 >> 1) ^ neg;
            } else {
                MicroReduceScalarRow128(h0, h1, q0, q1, y0, y1);
            }
        }
        UbStoreU64(yPtr, 2U * r + 0U, y0);
        UbStoreU64(yPtr, 2U * r + 1U, y1);
    }
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
}

} // namespace NsGf2Poly

#endif
