/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_GF2_POLY_M32_M64_CLMUL32_HPP
#define CANN_CRYPTO_GF2_POLY_M32_M64_CLMUL32_HPP

#include "gf2_poly_m32_m64_ops.hpp"

namespace NsGf2Poly {
namespace DetailM32M64 {

// GatherMask helpers, 17-wave 32-bit carry-less multiplication (with optional fused pre-fold),
// and 7-wave 32-bit pentanomial modular reduction.

static __aicore__ inline void M32EnterGatherCount32()
{
#if defined(__CCE_AICORE__)
    SetMaskCount();
    SetVectorMask<uint64_t>(0ULL, 64ULL);
#endif
}

static __aicore__ inline void M32EnterGatherCount16()
{
#if defined(__CCE_AICORE__)
    SetMaskCount();
    SetVectorMask<uint64_t>(0ULL, 128ULL);
#endif
}

static __aicore__ inline void M32ExitGatherToNorm16()
{
    SetMaskNorm();
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
}

static __aicore__ inline void SwGatherMaskU32(
    SwBuf dst, int32_t dOff, SwBuf src0, int32_t sOff, uint8_t patternMode, uint8_t repeatTimes)
{
#if defined(__CCE_AICORE__)
    __ubuf__ uint32_t* pSrc = (__ubuf__ uint32_t*)(src0.p + sOff);
    vreducev2((__ubuf__ uint32_t*)(dst.p + dOff), pSrc, pSrc, repeatTimes, 1, patternMode, 8, 0);
#else
    uint64_t rsvdCnt = 0;
    GatherMask<uint32_t>(
        LocalTensor<uint32_t>((uint8_t*)(dst.p + dOff)), LocalTensor<uint32_t>((uint8_t*)(src0.p + sOff)), patternMode,
        true, 64U, GatherMaskParams(1, repeatTimes, 8, 0), rsvdCnt);
#endif
}

static __aicore__ inline void SwGatherMaskPatU32(
    SwBuf dst, int32_t dOff, SwBuf src0, int32_t sOff, SwBuf pat, int32_t pOff, uint8_t repeatTimes)
{
#if defined(__CCE_AICORE__)
    vreducev2(
        (__ubuf__ uint32_t*)(dst.p + dOff), (__ubuf__ uint32_t*)(src0.p + sOff), (__ubuf__ uint32_t*)(pat.p + pOff),
        repeatTimes, 1, 0, 8, 0);
#else
    uint64_t rsvdCnt = 0;
    GatherMask<uint32_t>(
        LocalTensor<uint32_t>((uint8_t*)(dst.p + dOff)), LocalTensor<uint32_t>((uint8_t*)(src0.p + sOff)),
        LocalTensor<uint32_t>((uint8_t*)(pat.p + pOff)), true, 64U, GatherMaskParams(1, repeatTimes, 8, 0), rsvdCnt);
#endif
}

static __aicore__ inline void M32EnterGather32() { M32EnterGatherCount32(); }
static __aicore__ inline void M32EnterGather16() { M32EnterGatherCount16(); }

static __aicore__ inline void M32GatherU32(
    const LocalTensor<uint32_t>& dst, const LocalTensor<uint32_t>& src0, uint8_t patternMode, uint8_t repeatTimes,
    uint8_t src0BlockStride = 1U, uint16_t src0RepeatStride = 8U)
{
#if defined(__CCE_AICORE__)
    __ubuf__ uint32_t* pSrc = (__ubuf__ uint32_t*)src0.GetPhyAddr();
    vreducev2(
        (__ubuf__ uint32_t*)dst.GetPhyAddr(), pSrc, pSrc, repeatTimes, src0BlockStride, patternMode,
        static_cast<uint8_t>(src0RepeatStride), 0);
#else
    uint64_t rsvdCnt = 0;
    GatherMask<uint32_t>(
        dst, src0, patternMode, true, 64U, GatherMaskParams(src0BlockStride, repeatTimes, src0RepeatStride, 0),
        rsvdCnt);
#endif
}

static __aicore__ inline void M32GatherU16(
    const LocalTensor<uint16_t>& dst, const LocalTensor<uint16_t>& src0, uint8_t patternMode, uint8_t repeatTimes,
    uint8_t src0BlockStride = 1U, uint16_t src0RepeatStride = 8U)
{
#if defined(__CCE_AICORE__)
    __ubuf__ uint16_t* pSrc = (__ubuf__ uint16_t*)src0.GetPhyAddr();
    vreducev2(
        (__ubuf__ uint16_t*)dst.GetPhyAddr(), pSrc, pSrc, repeatTimes, src0BlockStride, patternMode,
        static_cast<uint8_t>(src0RepeatStride), 0);
#else
    uint64_t rsvdCnt = 0;
    GatherMask<uint16_t>(
        dst, src0, patternMode, true, 128U, GatherMaskParams(src0BlockStride, repeatTimes, src0RepeatStride, 0),
        rsvdCnt);
#endif
}

template <int32_t MASK_ELEMS>
static __aicore__ inline void SwInitClmulMasksUnrolled(SwBuf cBase)
{
    static_assert((MASK_ELEMS % 128) == 0, "MASK_ELEMS must be an even number of 64-int32 vectors");
    constexpr uint8_t M_REPS = static_cast<uint8_t>(MASK_ELEMS / 64);
    SetMaskNorm();
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
    SwDup32(cBase, 0 * MASK_ELEMS, static_cast<int32_t>(0x49249249), M_REPS);
    SwDup32(cBase, 1 * MASK_ELEMS, static_cast<int32_t>(0x12492492), M_REPS);
    SwDup32(cBase, 2 * MASK_ELEMS, static_cast<int32_t>(0x24924924), M_REPS);
    SwDup32(cBase, 3 * MASK_ELEMS, static_cast<int32_t>(0x00009249), M_REPS);
    SwDup32(cBase, 4 * MASK_ELEMS, static_cast<int32_t>(0x00002492), M_REPS);
    SwDup32(cBase, 5 * MASK_ELEMS, static_cast<int32_t>(0x00004924), M_REPS);
}

template <int32_t DST, int32_t SRC, int32_t MIDX, int32_t S, int32_t MASK_ELEMS>
static __aicore__ inline void SwMaskCrossIdx(SwBuf dstSb, SwBuf srcSb, SwBuf cBase, uint8_t reps)
{
    constexpr int32_t mOff = MIDX * MASK_ELEMS + (((SRC & 1) == 0) ? 64 : 0);
    SwAnd(dstSb, DST * S, srcSb, SRC * S, cBase, mOff, reps);
}

template <
    int32_t D0, int32_t D1, int32_t D2, int32_t D3, int32_t D4, int32_t D5, int32_t D6, int32_t D7, int32_t D8,
    int32_t AE0, int32_t AE1, int32_t AE2, int32_t BO0, int32_t BO1, int32_t BO2, int32_t S>
static __aicore__ inline void SwEmit9CrossSb(SwBuf dstSb, SwBuf srcSb, uint8_t reps)
{
    SwMul32(dstSb, D0 * S, srcSb, AE0 * S, srcSb, BO0 * S, reps);
    SwMul32(dstSb, D1 * S, srcSb, AE1 * S, srcSb, BO2 * S, reps);
    SwMul32(dstSb, D2 * S, srcSb, AE0 * S, srcSb, BO1 * S, reps);
    SwMul32(dstSb, D3 * S, srcSb, AE2 * S, srcSb, BO2 * S, reps);
    SwMul32(dstSb, D4 * S, srcSb, AE0 * S, srcSb, BO2 * S, reps);
    SwMul32(dstSb, D5 * S, srcSb, AE1 * S, srcSb, BO1 * S, reps);
    SwMul32(dstSb, D6 * S, srcSb, AE2 * S, srcSb, BO1 * S, reps);
    SwMul32(dstSb, D7 * S, srcSb, AE1 * S, srcSb, BO0 * S, reps);
    SwMul32(dstSb, D8 * S, srcSb, AE2 * S, srcSb, BO0 * S, reps);
}

template <int32_t S, int32_t MASK_ELEMS>
static __aicore__ __attribute__((always_inline)) inline void SwClmul32NatWaves1To3(
    SwBuf aEven, SwBuf bOdd, SwBuf sb0, SwBuf sb1, SwBuf cBase, uint8_t reps)
{
    SwShr32(sb1, 0 * S, aEven, 0, 16U, reps);
    SwShr32(sb1, 1 * S, bOdd, 0, 16U, reps);
    SwAnd(sb0, 0 * S, aEven, 0, cBase, 3 * MASK_ELEMS + 64, reps);
    SwAnd(sb0, 2 * S, aEven, 0, cBase, 4 * MASK_ELEMS + 64, reps);
    SwAnd(sb0, 4 * S, aEven, 0, cBase, 5 * MASK_ELEMS + 64, reps);
    SwAnd(sb0, 1 * S, bOdd, 0, cBase, 3 * MASK_ELEMS + 0, reps);
    SwAnd(sb0, 3 * S, bOdd, 0, cBase, 4 * MASK_ELEMS + 0, reps);
    SwAnd(sb0, 5 * S, bOdd, 0, cBase, 5 * MASK_ELEMS + 0, reps);
    PipeBarrier<PIPE_V>();

    SwMaskCrossIdx<7, 0, 3, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwMaskCrossIdx<9, 0, 4, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwMaskCrossIdx<11, 0, 5, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwMaskCrossIdx<6, 1, 3, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwMaskCrossIdx<8, 1, 4, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwMaskCrossIdx<10, 1, 5, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwEmit9CrossSb<2, 3, 4, 5, 6, 7, 8, 9, 10, 0, 2, 4, 1, 3, 5, S>(sb1, sb0, reps);
    PipeBarrier<PIPE_V>();

    SwMaskCrossIdx<12, 2, 0, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwMaskCrossIdx<13, 3, 0, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwMaskCrossIdx<14, 4, 1, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwMaskCrossIdx<15, 5, 1, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwMaskCrossIdx<16, 6, 2, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwMaskCrossIdx<17, 7, 2, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwAdd32(sb1, 11 * S, sb0, 0 * S, sb0, 7 * S, reps);
    SwAdd32(sb1, 12 * S, sb0, 2 * S, sb0, 9 * S, reps);
    SwAdd32(sb1, 13 * S, sb0, 4 * S, sb0, 11 * S, reps);
    SwAdd32(sb1, 14 * S, sb0, 6 * S, sb0, 1 * S, reps);
    SwAdd32(sb1, 15 * S, sb0, 8 * S, sb0, 3 * S, reps);
    SwAdd32(sb1, 16 * S, sb0, 10 * S, sb0, 5 * S, reps);
    PipeBarrier<PIPE_V>();
}

template <int32_t S, int32_t MASK_ELEMS>
static __aicore__ __attribute__((always_inline)) inline void SwClmul32NatWaves4To6(
    SwBuf sb0, SwBuf sb1, SwBuf cBase, uint8_t reps)
{
    SwMaskCrossIdx<0, 11, 3, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwMaskCrossIdx<2, 12, 4, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwMaskCrossIdx<4, 13, 5, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwMaskCrossIdx<1, 14, 3, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwMaskCrossIdx<3, 15, 4, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwMaskCrossIdx<5, 16, 5, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwEmit9CrossSb<0, 1, 2, 3, 4, 5, 6, 7, 17, 6, 8, 10, 7, 9, 11, S>(sb1, sb0, reps);
    PipeBarrier<PIPE_V>();

    SwMaskCrossIdx<6, 0, 0, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwMaskCrossIdx<7, 1, 0, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwMaskCrossIdx<8, 2, 1, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwMaskCrossIdx<9, 3, 1, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwMaskCrossIdx<10, 4, 2, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwMaskCrossIdx<11, 5, 2, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwAdd32(sb1, 11 * S, sb0, 12 * S, sb0, 13 * S, reps);
    SwAdd32(sb1, 12 * S, sb0, 14 * S, sb0, 15 * S, reps);
    SwAdd32(sb1, 13 * S, sb0, 16 * S, sb0, 17 * S, reps);
    PipeBarrier<PIPE_V>();

    // Wave 6 overlaps P1's first 6 vmuls into freed sb1[0..5] to keep the schedule at 17 waves.
    SwAdd32(sb0, 12 * S, sb1, 11 * S, sb1, 8 * S, reps);
    SwAdd32(sb0, 13 * S, sb1, 12 * S, sb1, 9 * S, reps);
    SwAdd32(sb0, 14 * S, sb1, 13 * S, sb1, 10 * S, reps);
    SwAdd32(sb1, 15 * S, sb0, 6 * S, sb0, 7 * S, reps);
    SwAdd32(sb1, 14 * S, sb0, 8 * S, sb0, 9 * S, reps);
    SwAdd32(sb1, 16 * S, sb0, 10 * S, sb0, 11 * S, reps);
    SwMul32(sb1, 0 * S, sb0, 0 * S, sb0, 1 * S, reps);
    SwMul32(sb1, 1 * S, sb0, 2 * S, sb0, 5 * S, reps);
    SwMul32(sb1, 2 * S, sb0, 0 * S, sb0, 3 * S, reps);
    SwMul32(sb1, 3 * S, sb0, 4 * S, sb0, 5 * S, reps);
    SwMul32(sb1, 4 * S, sb0, 0 * S, sb0, 5 * S, reps);
    SwMul32(sb1, 5 * S, sb0, 2 * S, sb0, 3 * S, reps);
    PipeBarrier<PIPE_V>();
}

template <int32_t S, int32_t MASK_ELEMS>
static __aicore__ __attribute__((always_inline)) inline void SwClmul32NatWaves7To10(
    SwBuf sb0, SwBuf sb1, SwBuf cBase, uint8_t reps)
{
    SwAdd32(sb0, 15 * S, sb1, 15 * S, sb1, 6 * S, reps);
    SwAdd32(sb0, 16 * S, sb1, 14 * S, sb1, 7 * S, reps);
    SwAdd32(sb0, 17 * S, sb1, 16 * S, sb1, 17 * S, reps);
    SwMul32(sb1, 8 * S, sb0, 4 * S, sb0, 3 * S, reps);
    SwMul32(sb1, 9 * S, sb0, 2 * S, sb0, 1 * S, reps);
    SwMul32(sb1, 10 * S, sb0, 4 * S, sb0, 1 * S, reps);
    SwMaskCrossIdx<6, 0, 0, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwMaskCrossIdx<7, 1, 0, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwMaskCrossIdx<8, 2, 1, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwMaskCrossIdx<9, 3, 1, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwMaskCrossIdx<10, 4, 2, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwMaskCrossIdx<11, 5, 2, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwMaskCrossIdx<11, 12, 0, S, MASK_ELEMS>(sb1, sb0, cBase, reps);
    SwMaskCrossIdx<12, 13, 1, S, MASK_ELEMS>(sb1, sb0, cBase, reps);
    SwMaskCrossIdx<13, 14, 2, S, MASK_ELEMS>(sb1, sb0, cBase, reps);
    PipeBarrier<PIPE_V>();

    SwOr(sb0, 0 * S, sb1, 11 * S, sb1, 12 * S, reps);
    SwMaskCrossIdx<14, 15, 0, S, MASK_ELEMS>(sb1, sb0, cBase, reps);
    SwMaskCrossIdx<15, 16, 1, S, MASK_ELEMS>(sb1, sb0, cBase, reps);
    SwMaskCrossIdx<16, 17, 2, S, MASK_ELEMS>(sb1, sb0, cBase, reps);
    SwAdd32(sb1, 1 * S, sb0, 6 * S, sb0, 7 * S, reps);
    SwAdd32(sb1, 2 * S, sb0, 8 * S, sb0, 9 * S, reps);
    SwAdd32(sb1, 3 * S, sb0, 10 * S, sb0, 11 * S, reps);
    PipeBarrier<PIPE_V>();

    SwOr(sb1, 0 * S, sb0, 0 * S, sb1, 13 * S, reps);
    SwOr(sb0, 9 * S, sb1, 14 * S, sb1, 15 * S, reps);
    SwAdd32(sb0, 2 * S, sb1, 1 * S, sb1, 8 * S, reps);
    SwAdd32(sb0, 3 * S, sb1, 2 * S, sb1, 9 * S, reps);
    SwAdd32(sb0, 4 * S, sb1, 3 * S, sb1, 10 * S, reps);
    PipeBarrier<PIPE_V>();

    SwOr(sb1, 5 * S, sb0, 9 * S, sb1, 16 * S, reps);
    SwMaskCrossIdx<2, 2, 0, S, MASK_ELEMS>(sb1, sb0, cBase, reps);
    SwMaskCrossIdx<3, 3, 1, S, MASK_ELEMS>(sb1, sb0, cBase, reps);
    SwMaskCrossIdx<4, 4, 2, S, MASK_ELEMS>(sb1, sb0, cBase, reps);
    PipeBarrier<PIPE_V>();
}

template <int32_t S, bool DO_PREFOLD>
static __aicore__ __attribute__((always_inline)) inline void SwClmul32NatWaves11To14(
    SwBuf sb0, SwBuf sb1, uint8_t reps, uint32_t e1, uint32_t e2, uint32_t e3)
{
    SwOr(sb0, 10 * S, sb1, 0 * S, sb1, 5 * S, reps);
    SwAnd(sb0, 11 * S, sb1, 0 * S, sb1, 5 * S, reps);
    SwOr(sb0, 12 * S, sb1, 0 * S, sb1, 0 * S, reps);
    SwOr(sb0, 13 * S, sb1, 5 * S, sb1, 5 * S, reps);
    SwOr(sb0, 1 * S, sb1, 2 * S, sb1, 3 * S, reps);
    if constexpr (DO_PREFOLD) {
        SwShr32(sb0, 6 * S, sb1, 5 * S, 32U - e1, reps);
        SwShr32(sb0, 7 * S, sb1, 5 * S, 32U - e2, reps);
        SwShr32(sb0, 8 * S, sb1, 5 * S, 32U - e3, reps);
    }
    PipeBarrier<PIPE_V>();

    SwSub16(sb1, 6 * S, sb0, 10 * S, sb0, 11 * S, reps);
    SwOr(sb1, 7 * S, sb0, 1 * S, sb1, 4 * S, reps);
    if constexpr (DO_PREFOLD) {
        SwOr(sb1, 9 * S, sb0, 6 * S, sb0, 7 * S, reps);
        SwAnd(sb1, 10 * S, sb0, 6 * S, sb0, 7 * S, reps);
    }
    PipeBarrier<PIPE_V>();

    SwOr(sb0, 2 * S, sb1, 6 * S, sb1, 7 * S, reps);
    SwAnd(sb0, 3 * S, sb1, 6 * S, sb1, 7 * S, reps);
    if constexpr (DO_PREFOLD) {
        SwSub16(sb0, 9 * S, sb1, 9 * S, sb1, 10 * S, reps);
    }
    PipeBarrier<PIPE_V>();

    SwSub16(sb1, 8 * S, sb0, 2 * S, sb0, 3 * S, reps);
    if constexpr (DO_PREFOLD) {
        SwOr(sb1, 10 * S, sb0, 9 * S, sb0, 8 * S, reps);
        SwAnd(sb1, 11 * S, sb0, 9 * S, sb0, 8 * S, reps);
    }
    PipeBarrier<PIPE_V>();
}

template <int32_t S, bool PACK_Z_STRIDE16, bool DO_PREFOLD>
static __aicore__ __attribute__((always_inline)) inline void SwClmul32NatWaves15To17(
    SwBuf zLo, int32_t zLoOff, SwBuf zHi, int32_t zHiOff, SwBuf sb0, SwBuf sb1, uint8_t reps)
{
    SwShl32(sb0, 15 * S, sb1, 8 * S, 16U, reps);
    SwShr32(sb0, 14 * S, sb1, 8 * S, 16U, reps);
    if constexpr (DO_PREFOLD) {
        SwSub16(sb0, 2 * S, sb1, 10 * S, sb1, 11 * S, reps);
    }
    PipeBarrier<PIPE_V>();

    SwOr(sb1, 0 * S, sb0, 12 * S, sb0, 15 * S, reps);
    SwAnd(sb1, 1 * S, sb0, 12 * S, sb0, 15 * S, reps);
    SwOr(sb1, 2 * S, sb0, 13 * S, sb0, 14 * S, reps);
    SwAnd(sb1, 3 * S, sb0, 13 * S, sb0, 14 * S, reps);
    PipeBarrier<PIPE_V>();

    if constexpr (PACK_Z_STRIDE16) {
        SwSub16DstRs(zLo, zLoOff, sb1, 0 * S, sb1, 1 * S, reps, 16U);
        SwSub16DstRs(zHi, zHiOff, sb1, 2 * S, sb1, 3 * S, reps, 16U);
    } else {
        SwSub16(zLo, zLoOff, sb1, 0 * S, sb1, 1 * S, reps);
        SwSub16(zHi, zHiOff, sb1, 2 * S, sb1, 3 * S, reps);
    }
    PipeBarrier<PIPE_V>();
}

template <int32_t S, int32_t MASK_ELEMS, bool PACK_Z_STRIDE16 = false, bool DO_PREFOLD = false>
static __aicore__ __attribute__((always_inline)) inline void SwClmul32NaturalSb01(
    SwBuf zLo, int32_t zLoOff, SwBuf zHi, int32_t zHiOff, SwBuf aEven, SwBuf bOdd, SwBuf sb0, SwBuf sb1, SwBuf cBase,
    uint8_t reps, uint32_t e1 = 1U, uint32_t e2 = 1U, uint32_t e3 = 1U)
{
    SetMaskNorm();
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
    SwClmul32NatWaves1To3<S, MASK_ELEMS>(aEven, bOdd, sb0, sb1, cBase, reps);
    SwClmul32NatWaves4To6<S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwClmul32NatWaves7To10<S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwClmul32NatWaves11To14<S, DO_PREFOLD>(sb0, sb1, reps, e1, e2, e3);
    SwClmul32NatWaves15To17<S, PACK_Z_STRIDE16, DO_PREFOLD>(zLo, zLoOff, zHi, zHiOff, sb0, sb1, reps);
}

// 7-wave zero-self-copy pentanomial32 reduction after fused pre-fold.
// Inputs: zLo=sb0[0*S], zHi=sb0[1*S], pf=sb0[2*S]. Outputs: yOr=sb0[4*S] (even), yAnd=sb1[1*S] (odd).
template <int32_t S>
static __aicore__ inline void SwReducePentanomial32AfterPreFoldFast(
    SwBuf sb0, SwBuf sb1, uint32_t e1, uint32_t e2, uint32_t e3, uint8_t reps)
{
    SetMaskNorm();
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
    SwAnd(sb1, 3 * S, sb0, 0 * S, sb0, 1 * S, reps);
    SwOr(sb1, 2 * S, sb0, 0 * S, sb0, 1 * S, reps);
    SwOr(sb1, 4 * S, sb0, 1 * S, sb0, 2 * S, reps);
    SwAnd(sb1, 5 * S, sb0, 1 * S, sb0, 2 * S, reps);
    PipeBarrier<PIPE_V>();

    SwSub16(sb0, 5 * S, sb1, 2 * S, sb1, 3 * S, reps);
    SwSub16(sb0, 6 * S, sb1, 4 * S, sb1, 5 * S, reps);
    PipeBarrier<PIPE_V>();

    SwAnd(sb1, 7 * S, sb0, 5 * S, sb0, 2 * S, reps);
    SwOr(sb1, 0 * S, sb0, 5 * S, sb0, 2 * S, reps);
    SwShl32(sb1, 4 * S, sb0, 6 * S, e1, reps);
    SwShl32(sb1, 2 * S, sb0, 6 * S, e3, reps);
    SwShl32(sb0, 7 * S, sb0, 6 * S, e2, reps);
    PipeBarrier<PIPE_V>();

    SwSub16(sb0, 5 * S, sb1, 0 * S, sb1, 7 * S, reps);
    SwOr(sb0, 0 * S, sb1, 4 * S, sb0, 7 * S, reps);
    SwAnd(sb1, 1 * S, sb1, 4 * S, sb0, 7 * S, reps);
    PipeBarrier<PIPE_V>();

    SwAnd(sb1, 3 * S, sb1, 2 * S, sb0, 5 * S, reps);
    SwOr(sb0, 6 * S, sb1, 2 * S, sb0, 5 * S, reps);
    SwSub16(sb1, 4 * S, sb0, 0 * S, sb1, 1 * S, reps);
    PipeBarrier<PIPE_V>();

    SwSub16(sb0, 5 * S, sb0, 6 * S, sb1, 3 * S, reps);
    PipeBarrier<PIPE_V>();

    SwOr(sb0, 4 * S, sb1, 4 * S, sb0, 5 * S, reps);
    SwAnd(sb1, 1 * S, sb1, 4 * S, sb0, 5 * S, reps);
    PipeBarrier<PIPE_V>();
}

} // namespace DetailM32M64
} // namespace NsGf2Poly

#endif
