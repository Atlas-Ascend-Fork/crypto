/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_GF2_POLY_M32_M64_REDUCE_HPP
#define CANN_CRYPTO_GF2_POLY_M32_M64_REDUCE_HPP

#include "gf2_poly_m32_m64_ops.hpp"
#include "gf2_poly_m32_m64_clmul32.hpp"
#include "gf2_poly_m32_m64_lut.hpp"

namespace NsGf2Poly {
namespace DetailM32M64 {

// 64-bit nibble-LUT / cyclotomic / pentanomial reducers, Karatsuba 64-bit eval/combine, and u32 5HD interleavers.

template <int32_t S, int32_t DST_SLOT>
static __aicore__ __attribute__((always_inline)) inline void SwXorPairToSb0Slots(SwBuf sb0, SwBuf sb1, uint8_t reps)
{
    SwOr(sb0, 4 * S, sb1, 0 * S, sb1, 1 * S, reps);
    SwAnd(sb0, 5 * S, sb1, 0 * S, sb1, 1 * S, reps);
    SwOr(sb0, 6 * S, sb1, 2 * S, sb1, 3 * S, reps);
    SwAnd(sb0, 7 * S, sb1, 2 * S, sb1, 3 * S, reps);
    PipeBarrier<PIPE_V>();

    SwSub16(sb1, 0 * S, sb0, 4 * S, sb0, 5 * S, reps);
    SwSub16(sb1, 1 * S, sb0, 6 * S, sb0, 7 * S, reps);
    PipeBarrier<PIPE_V>();

    SwOr(sb0, (DST_SLOT + 0) * S, sb1, 0 * S, sb1, 0 * S, reps);
    SwOr(sb0, (DST_SLOT + 1) * S, sb1, 1 * S, sb1, 1 * S, reps);
    PipeBarrier<PIPE_V>();
}

template <int32_t S>
static __aicore__ __attribute__((always_inline)) inline void SwFinishHighLowXor64(SwBuf sb0, SwBuf sb1, uint8_t reps)
{
    SwOr(sb1, 0 * S, sb0, 0 * S, sb0, 0 * S, reps);
    SwOr(sb1, 1 * S, sb0, 2 * S, sb0, 2 * S, reps);
    SwOr(sb1, 2 * S, sb0, 3 * S, sb0, 3 * S, reps);
    SwOr(sb1, 3 * S, sb0, 1 * S, sb0, 1 * S, reps);
    PipeBarrier<PIPE_V>();
    SwXorPairToSb0Slots<S, 0>(sb0, sb1, reps);
}

// Compact 16-step 4-bit nibble-LUT modular reducer for general 64-bit moduli.
template <int32_t S>
static __aicore__ inline void SwReduceNibble64(SwBuf sb0, SwBuf sb1, SwBuf lut, int32_t lutOff, uint8_t reps)
{
    SetMaskNorm();
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
#pragma unroll 1
    for (int32_t step = 0; step < 16; ++step) {
        SwShr32(sb1, 0 * S, sb0, 3 * S, 28U, reps);
        SwShl32(sb1, 1 * S, sb0, 3 * S, 4U, reps);
        SwShr32(sb1, 2 * S, sb0, 2 * S, 28U, reps);
        SwShl32(sb1, 3 * S, sb0, 2 * S, 4U, reps);
        PipeBarrier<PIPE_V>();

        SwShl32(sb0, 4 * S, sb1, 0 * S, 2U, reps);
        SwOr(sb0, 3 * S, sb1, 1 * S, sb1, 2 * S, reps);
        SwOr(sb0, 2 * S, sb1, 3 * S, sb1, 3 * S, reps);
        PipeBarrier<PIPE_V>();

        SwGatherLutU32(sb1, 1 * S, lut, lutOff + 0, sb0, 4 * S, reps);
        SwGatherLutU32(sb1, 0 * S, lut, lutOff + 16, sb0, 4 * S, reps);
        PipeBarrier<PIPE_V>();

        SwOr(sb0, 5 * S, sb0, 2 * S, sb1, 1 * S, reps);
        SwAnd(sb1, 2 * S, sb0, 2 * S, sb1, 1 * S, reps);
        SwOr(sb0, 4 * S, sb0, 3 * S, sb1, 0 * S, reps);
        SwAnd(sb1, 3 * S, sb0, 3 * S, sb1, 0 * S, reps);
        PipeBarrier<PIPE_V>();

        SwSub16(sb0, 2 * S, sb0, 5 * S, sb1, 2 * S, reps);
        SwSub16(sb0, 3 * S, sb0, 4 * S, sb1, 3 * S, reps);
        PipeBarrier<PIPE_V>();
    }
    SwFinishHighLowXor64<S>(sb0, sb1, reps);
}

// Shared 5-wave 32-bit all-ones cyclotomic modular reduction (mod x^32 + x^31 + ... + 1).
template <bool RESET_MASK>
static __aicore__ __attribute__((always_inline)) inline void SwReduceCyclo32AllOnesPreOut(
    SwBuf bSb0, SwBuf bSb1, SwBuf bConst, int32_t s, uint8_t reps)
{
    if constexpr (RESET_MASK) {
        SetMaskNorm();
        SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
    }
    SwAndKnownParity<true>(bSb1, 0 * s, bSb0, 1 * s, bConst, 0, reps);
    SwShr32(bSb1, 2 * s, bSb0, 1 * s, 1U, reps);
    PipeBarrier<PIPE_V>();
    SwMuls32(bSb0, 3 * s, bSb1, 0 * s, -1, reps);
    SwOr(bSb0, 2 * s, bSb1, 2 * s, bSb1, 2 * s, reps);
    PipeBarrier<PIPE_V>();
    SwOr(bSb1, 0 * s, bSb0, 2 * s, bSb0, 3 * s, reps);
    SwAnd(bSb1, 1 * s, bSb0, 2 * s, bSb0, 3 * s, reps);
    PipeBarrier<PIPE_V>();
    SwSub16(bSb0, 1 * s, bSb1, 0 * s, bSb1, 1 * s, reps);
    PipeBarrier<PIPE_V>();
    SwOr(bSb1, 0 * s, bSb0, 0 * s, bSb0, 1 * s, reps);
    SwAnd(bSb1, 1 * s, bSb0, 0 * s, bSb0, 1 * s, reps);
    PipeBarrier<PIPE_V>();
}

template <int32_t S_IN>
static __aicore__ __attribute__((always_inline)) inline void SwDeinterleaveAb64Gather(
    SwBuf bSb0, SwBuf bAPack, SwBuf bBPack, SwBuf ub0, int32_t aOffI32, int32_t bOffI32, uint8_t reps)
{
    const uint8_t gReps = static_cast<uint8_t>(2U * reps);
    M32EnterGatherCount32();
    SwGatherMaskU32(bAPack, 0, ub0, aOffI32, 1U, gReps);
    SwGatherMaskU32(bSb0, 1 * S_IN, ub0, aOffI32, 2U, gReps);
    SwGatherMaskU32(bBPack, 0, ub0, bOffI32, 1U, gReps);
    SwGatherMaskU32(bSb0, 2 * S_IN, ub0, bOffI32, 2U, gReps);
    M32ExitGatherToNorm16();
    PipeBarrier<PIPE_V>();
}

template <int32_t S_OUT>
static __aicore__ __attribute__((always_inline)) inline void SwKaratsubaPrepMid64(
    SwBuf sb0, SwBuf sb1, SwBuf aPack, SwBuf bPack, int32_t curS1, uint8_t r1)
{
    SwOr(sb1, 0 * S_OUT, bPack, 0 * curS1, bPack, 0 * curS1, r1);
    SwOr(sb1, 1 * S_OUT, aPack, 2 * curS1, aPack, 2 * curS1, r1);
    SwOr(sb1, 2 * S_OUT, aPack, 0 * curS1, aPack, 0 * curS1, r1);
    SwOr(sb1, 3 * S_OUT, aPack, 1 * curS1, aPack, 1 * curS1, r1);
    SwOr(sb1, 4 * S_OUT, bPack, 2 * curS1, bPack, 2 * curS1, r1);
    SwOr(sb1, 5 * S_OUT, bPack, 1 * curS1, bPack, 1 * curS1, r1);
    PipeBarrier<PIPE_V>();

    SwOr(sb0, 4 * S_OUT, sb1, 0 * S_OUT, sb1, 1 * S_OUT, r1);
    SwAnd(sb0, 5 * S_OUT, sb1, 0 * S_OUT, sb1, 1 * S_OUT, r1);
    SwOr(sb0, 6 * S_OUT, sb1, 2 * S_OUT, sb1, 3 * S_OUT, r1);
    SwAnd(sb0, 7 * S_OUT, sb1, 2 * S_OUT, sb1, 3 * S_OUT, r1);
    SwOr(sb0, 8 * S_OUT, sb1, 4 * S_OUT, sb1, 3 * S_OUT, r1);
    SwAnd(sb0, 9 * S_OUT, sb1, 4 * S_OUT, sb1, 3 * S_OUT, r1);
    SwOr(sb0, 10 * S_OUT, sb1, 0 * S_OUT, sb1, 5 * S_OUT, r1);
    SwAnd(sb0, 11 * S_OUT, sb1, 0 * S_OUT, sb1, 5 * S_OUT, r1);
    PipeBarrier<PIPE_V>();

    SwSub16(sb1, 0 * S_OUT, sb0, 4 * S_OUT, sb0, 5 * S_OUT, r1);
    SwSub16(sb1, 1 * S_OUT, sb0, 6 * S_OUT, sb0, 7 * S_OUT, r1);
    SwSub16(sb1, 2 * S_OUT, sb0, 8 * S_OUT, sb0, 9 * S_OUT, r1);
    SwSub16(sb1, 3 * S_OUT, sb0, 10 * S_OUT, sb0, 11 * S_OUT, r1);
    PipeBarrier<PIPE_V>();

    SwOr(sb0, 4 * S_OUT, sb1, 0 * S_OUT, sb1, 1 * S_OUT, r1);
    SwAnd(sb0, 5 * S_OUT, sb1, 0 * S_OUT, sb1, 1 * S_OUT, r1);
    SwOr(sb0, 6 * S_OUT, sb1, 2 * S_OUT, sb1, 3 * S_OUT, r1);
    SwAnd(sb0, 7 * S_OUT, sb1, 2 * S_OUT, sb1, 3 * S_OUT, r1);
    PipeBarrier<PIPE_V>();
}

template <int32_t S_OUT>
static __aicore__ inline void SwKaratsubaCombine64ToSb1(SwBuf sb0, SwBuf sb1, SwBuf aPack, SwBuf bPack, int32_t curS1)
{
    const uint8_t r1 = static_cast<uint8_t>(curS1 >> 6);
    SetMaskNorm();
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
    SwKaratsubaPrepMid64<S_OUT>(sb0, sb1, aPack, bPack, curS1, r1);

    SwSub16(sb1, 0 * S_OUT, sb0, 4 * S_OUT, sb0, 5 * S_OUT, r1);
    SwSub16(sb1, 1 * S_OUT, sb0, 6 * S_OUT, sb0, 7 * S_OUT, r1);
    SwOr(sb1, 2 * S_OUT, aPack, 0 * curS1, aPack, 0 * curS1, r1);
    SwOr(sb1, 3 * S_OUT, bPack, 1 * curS1, bPack, 1 * curS1, r1);
    PipeBarrier<PIPE_V>();
}

template <int32_t S, uint8_t R1>
static __aicore__ __attribute__((always_inline)) inline void SwCombineRedPenta64Waves1To3(
    SwBuf sb0, SwBuf sb1, SwBuf aPack, SwBuf bPack, int32_t curS1, uint32_t e1, uint32_t e2, uint32_t e3)
{
    SwOr(sb1, 2 * S, aPack, 0 * curS1, bPack, 0 * curS1, R1);
    SwAnd(sb1, 13 * S, aPack, 0 * curS1, bPack, 0 * curS1, R1);
    SwOr(sb0, 6 * S, bPack, 0 * curS1, aPack, 1 * curS1, R1);
    SwOr(sb1, 4 * S, bPack, 2 * curS1, bPack, 2 * curS1, R1);
    SwAnd(sb0, 7 * S, bPack, 0 * curS1, aPack, 1 * curS1, R1);
    SwShr32(sb1, 1 * S, bPack, 1 * curS1, 32U - e2, R1);
    SwShr32(sb1, 6 * S, bPack, 1 * curS1, 32U - e1, R1);
    SwShl32(sb0, 3 * S, bPack, 1 * curS1, e2, R1);
    SwShl32(sb0, 8 * S, bPack, 1 * curS1, e1, R1);
    SwOr(sb0, 11 * S, aPack, 2 * curS1, aPack, 2 * curS1, R1);
    SwShr32(sb0, 10 * S, bPack, 1 * curS1, 32U - e3, R1);
    SwShl32(sb0, 12 * S, bPack, 1 * curS1, e3, R1);
    PipeBarrier<PIPE_V>();

    SwOr(sb0, 0 * S, bPack, 1 * curS1, sb1, 4 * S, R1);
    SwSub16(sb0, 2 * S, sb1, 2 * S, sb1, 13 * S, R1);
    SwOr(sb0, 4 * S, sb1, 6 * S, sb1, 1 * S, R1);
    SwAnd(sb0, 9 * S, sb1, 6 * S, sb1, 1 * S, R1);
    SwAnd(sb1, 7 * S, bPack, 1 * curS1, sb1, 4 * S, R1);
    SwAnd(sb1, 5 * S, sb0, 8 * S, sb0, 3 * S, R1);
    SwOr(sb1, 0 * S, sb0, 8 * S, sb0, 3 * S, R1);
    SwAnd(sb1, 9 * S, aPack, 1 * curS1, sb0, 11 * S, R1);
    SwOr(sb1, 8 * S, aPack, 1 * curS1, sb0, 11 * S, R1);
    SwSub16(sb1, 3 * S, sb0, 6 * S, sb0, 7 * S, R1);
    PipeBarrier<PIPE_V>();

    SwSub16(sb1, 6 * S, sb0, 0 * S, sb1, 7 * S, R1);
    SwSub16(sb1, 1 * S, sb0, 4 * S, sb0, 9 * S, R1);
    SwOr(sb1, 4 * S, sb0, 2 * S, bPack, 1 * curS1, R1);
    SwAnd(sb0, 5 * S, sb0, 2 * S, bPack, 1 * curS1, R1);
    SwSub16(sb0, 8 * S, sb1, 8 * S, sb1, 9 * S, R1);
    SwSub16(sb0, 13 * S, sb1, 0 * S, sb1, 5 * S, R1);
    SwOr(sb0, 6 * S, aPack, 0 * curS1, sb1, 3 * S, R1);
    SwAnd(sb0, 1 * S, aPack, 0 * curS1, sb1, 3 * S, R1);
    PipeBarrier<PIPE_V>();
}

template <int32_t S, uint8_t R1>
static __aicore__ __attribute__((always_inline)) inline void SwCombineRedPenta64Waves4To7(SwBuf sb0, SwBuf sb1)
{
    SwAnd(sb0, 7 * S, sb1, 1 * S, sb0, 10 * S, R1);
    SwAnd(sb0, 11 * S, sb1, 3 * S, sb1, 6 * S, R1);
    SwOr(sb0, 2 * S, sb1, 3 * S, sb1, 6 * S, R1);
    SwOr(sb1, 8 * S, sb1, 1 * S, sb0, 10 * S, R1);
    SwOr(sb1, 0 * S, sb0, 13 * S, sb0, 12 * S, R1);
    SwAnd(sb1, 7 * S, sb0, 13 * S, sb0, 12 * S, R1);
    SwSub16(sb1, 11 * S, sb0, 6 * S, sb0, 1 * S, R1);
    SwSub16(sb1, 9 * S, sb1, 4 * S, sb0, 5 * S, R1);
    PipeBarrier<PIPE_V>();

    SwOr(sb1, 12 * S, sb1, 9 * S, sb0, 8 * S, R1);
    SwSub16(sb1, 10 * S, sb0, 2 * S, sb0, 11 * S, R1);
    SwAnd(sb0, 3 * S, sb1, 9 * S, sb0, 8 * S, R1);
    SwSub16(sb0, 12 * S, sb1, 0 * S, sb1, 7 * S, R1);
    SwOr(sb0, 6 * S, sb1, 11 * S, sb1, 6 * S, R1);
    SwAnd(sb0, 13 * S, sb1, 11 * S, sb1, 6 * S, R1);
    SwSub16(sb1, 1 * S, sb1, 8 * S, sb0, 7 * S, R1);
    PipeBarrier<PIPE_V>();

    SwOr(sb0, 8 * S, sb1, 10 * S, sb1, 1 * S, R1);
    SwAnd(sb0, 11 * S, sb1, 10 * S, sb1, 1 * S, R1);
    SwSub16(sb1, 11 * S, sb1, 12 * S, sb0, 3 * S, R1);
    SwSub16(sb1, 8 * S, sb0, 6 * S, sb0, 13 * S, R1);
    PipeBarrier<PIPE_V>();

    SwAnd(sb0, 7 * S, sb1, 11 * S, sb0, 12 * S, R1);
    SwOr(sb0, 0 * S, sb1, 8 * S, sb1, 1 * S, R1);
    SwAnd(sb0, 13 * S, sb1, 8 * S, sb1, 1 * S, R1);
    SwOr(sb1, 6 * S, sb1, 11 * S, sb0, 12 * S, R1);
    SwSub16(sb1, 0 * S, sb0, 8 * S, sb0, 11 * S, R1);
    PipeBarrier<PIPE_V>();
}

template <int32_t S, uint8_t R1>
static __aicore__ __attribute__((always_inline)) inline void SwCombineRedPenta64Waves8To12(
    SwBuf sb0, SwBuf sb1, uint32_t e1, uint32_t e2, uint32_t e3)
{
    SwSub16(sb0, 4 * S, sb1, 6 * S, sb0, 7 * S, R1);
    SwShr32(sb0, 6 * S, sb1, 0 * S, 32U - e1, R1);
    SwShl32(sb0, 3 * S, sb1, 0 * S, e3, R1);
    SwShr32(sb0, 9 * S, sb1, 0 * S, 32U - e3, R1);
    SwShl32(sb0, 10 * S, sb1, 0 * S, e1, R1);
    SwShl32(sb0, 1 * S, sb1, 0 * S, e2, R1);
    SwShr32(sb1, 3 * S, sb1, 0 * S, 32U - e2, R1);
    SwSub16(sb1, 8 * S, sb0, 0 * S, sb0, 13 * S, R1);
    PipeBarrier<PIPE_V>();

    SwOr(sb1, 0 * S, sb0, 6 * S, sb1, 3 * S, R1);
    SwOr(sb1, 10 * S, sb0, 10 * S, sb0, 1 * S, R1);
    SwAnd(sb1, 1 * S, sb0, 9 * S, sb0, 4 * S, R1);
    SwAnd(sb0, 5 * S, sb0, 6 * S, sb1, 3 * S, R1);
    SwAnd(sb1, 5 * S, sb0, 3 * S, sb1, 8 * S, R1);
    SwAnd(sb1, 7 * S, sb0, 10 * S, sb0, 1 * S, R1);
    SwOr(sb1, 6 * S, sb0, 9 * S, sb0, 4 * S, R1);
    SwOr(sb0, 0 * S, sb0, 3 * S, sb1, 8 * S, R1);
    PipeBarrier<PIPE_V>();

    SwSub16(sb0, 11 * S, sb0, 0 * S, sb1, 5 * S, R1);
    SwSub16(sb0, 2 * S, sb1, 10 * S, sb1, 7 * S, R1);
    SwSub16(sb0, 8 * S, sb1, 0 * S, sb0, 5 * S, R1);
    SwSub16(sb0, 1 * S, sb1, 6 * S, sb1, 1 * S, R1);
    PipeBarrier<PIPE_V>();

    SwAnd(sb1, 1 * S, sb0, 8 * S, sb0, 1 * S, R1);
    SwAnd(sb1, 11 * S, sb0, 2 * S, sb0, 11 * S, R1);
    SwOr(sb1, 12 * S, sb0, 8 * S, sb0, 1 * S, R1);
    SwOr(sb1, 6 * S, sb0, 2 * S, sb0, 11 * S, R1);
    PipeBarrier<PIPE_V>();

    constexpr uint8_t dstRs = (R1 > 1U) ? 16U : 8U;
    SwSub16DstRs(sb0, 4 * S + 0, sb1, 6 * S, sb1, 11 * S, R1, dstRs);
    SwSub16DstRs(sb0, 4 * S + 64, sb1, 12 * S, sb1, 1 * S, R1, dstRs);
    PipeBarrier<PIPE_V>();
}

template <int32_t S, uint8_t R1>
static __aicore__ __attribute__((always_inline)) inline void SwCombineReducePentanomial64Fast12(
    SwBuf sb0, SwBuf sb1, SwBuf aPack, SwBuf bPack, int32_t curS1, uint32_t e1, uint32_t e2, uint32_t e3)
{
    SetMaskNorm();
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
    SwCombineRedPenta64Waves1To3<S, R1>(sb0, sb1, aPack, bPack, curS1, e1, e2, e3);
    SwCombineRedPenta64Waves4To7<S, R1>(sb0, sb1);
    SwCombineRedPenta64Waves8To12<S, R1>(sb0, sb1, e1, e2, e3);
}

template <int32_t S_IN>
static __aicore__ inline void SwKaratsubaEval64Sb01(SwBuf sb0, SwBuf sb1, SwBuf aPack, SwBuf bPack, int32_t curS1)
{
    const uint8_t r1 = static_cast<uint8_t>(curS1 >> 6);
    SetMaskNorm();
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
    SwOr(aPack, 0 * curS1, sb0, 0 * S_IN, sb0, 0 * S_IN, r1);
    SwOr(aPack, 1 * curS1, sb0, 1 * S_IN, sb0, 1 * S_IN, r1);
    SwOr(bPack, 0 * curS1, sb0, 2 * S_IN, sb0, 2 * S_IN, r1);
    SwOr(bPack, 1 * curS1, sb0, 3 * S_IN, sb0, 3 * S_IN, r1);
    SwOr(sb1, 0 * S_IN, sb0, 0 * S_IN, sb0, 1 * S_IN, r1);
    SwAnd(sb1, 1 * S_IN, sb0, 0 * S_IN, sb0, 1 * S_IN, r1);
    SwOr(sb1, 2 * S_IN, sb0, 2 * S_IN, sb0, 3 * S_IN, r1);
    SwAnd(sb1, 3 * S_IN, sb0, 2 * S_IN, sb0, 3 * S_IN, r1);
    PipeBarrier<PIPE_V>();

    SwSub16(aPack, 2 * curS1, sb1, 0 * S_IN, sb1, 1 * S_IN, r1);
    SwSub16(bPack, 2 * curS1, sb1, 2 * S_IN, sb1, 3 * S_IN, r1);
    PipeBarrier<PIPE_V>();
}

template <int32_t S_IN>
static __aicore__ inline void SwKaratsubaEval64DirectSb01(SwBuf sb0, SwBuf sb1, SwBuf aPack, SwBuf bPack, int32_t curS1)
{
    const uint8_t r1 = static_cast<uint8_t>(curS1 >> 6);
    SetMaskNorm();
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
    SwOr(aPack, 1 * curS1, sb0, 1 * S_IN, sb0, 1 * S_IN, r1);
    SwOr(bPack, 1 * curS1, sb0, 2 * S_IN, sb0, 2 * S_IN, r1);
    SwOr(sb1, 0 * S_IN, aPack, 0, sb0, 1 * S_IN, r1);
    SwAnd(sb1, 1 * S_IN, aPack, 0, sb0, 1 * S_IN, r1);
    SwOr(sb1, 2 * S_IN, bPack, 0, sb0, 2 * S_IN, r1);
    SwAnd(sb1, 3 * S_IN, bPack, 0, sb0, 2 * S_IN, r1);
    PipeBarrier<PIPE_V>();

    SwSub16(aPack, 2 * curS1, sb1, 0 * S_IN, sb1, 1 * S_IN, r1);
    SwSub16(bPack, 2 * curS1, sb1, 2 * S_IN, sb1, 3 * S_IN, r1);
    PipeBarrier<PIPE_V>();
}

template <int32_t S_OUT, bool PACK_INTERLEAVE4 = false>
static __aicore__ __attribute__((always_inline)) inline void SwKaratsubaCombine64Sb01(
    SwBuf sb0, SwBuf sb1, SwBuf aPack, SwBuf bPack, int32_t curS1)
{
    static_assert(!PACK_INTERLEAVE4 || (4 * S_OUT >= 1024), "PACK_INTERLEAVE4 uses sb0[0..1023] below 4*S_OUT");
    const uint8_t r1 = static_cast<uint8_t>(curS1 >> 6);
    SetMaskNorm();
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
    if constexpr (PACK_INTERLEAVE4) {
        SwOrDstRs(sb0, 0, aPack, 0 * curS1, aPack, 0 * curS1, r1, 32U);
        SwOrDstRs(sb0, 192, bPack, 1 * curS1, bPack, 1 * curS1, r1, 32U);
    } else {
        SwOr(sb0, 0 * S_OUT, aPack, 0 * curS1, aPack, 0 * curS1, r1);
        SwOr(sb0, 3 * S_OUT, bPack, 1 * curS1, bPack, 1 * curS1, r1);
    }
    SwKaratsubaPrepMid64<S_OUT>(sb0, sb1, aPack, bPack, curS1, r1);

    if constexpr (PACK_INTERLEAVE4) {
        SwSub16DstRs(sb0, 64, sb0, 4 * S_OUT, sb0, 5 * S_OUT, r1, 32U);
        SwSub16DstRs(sb0, 128, sb0, 6 * S_OUT, sb0, 7 * S_OUT, r1, 32U);
        PipeBarrier<PIPE_V>();
    } else {
        SwSub16(sb1, 0 * S_OUT, sb0, 4 * S_OUT, sb0, 5 * S_OUT, r1);
        SwSub16(sb1, 1 * S_OUT, sb0, 6 * S_OUT, sb0, 7 * S_OUT, r1);
        PipeBarrier<PIPE_V>();

        SwOr(sb0, 1 * S_OUT, sb1, 0 * S_OUT, sb1, 0 * S_OUT, r1);
        SwOr(sb0, 2 * S_OUT, sb1, 1 * S_OUT, sb1, 1 * S_OUT, r1);
        PipeBarrier<PIPE_V>();
    }
}

static __aicore__ inline void SwSetVaB32Interleave2(SwBuf sb0Pair, int32_t sb0Off, SwBuf sb1)
{
    RawSetVa16Linear((uint64_t)(sb1.p), 32ULL, (uint64_t)(sb0Pair.p + sb0Off), 32ULL);
}

static __aicore__ inline void Interleave2xU32B32InPlaceSb01(uint8_t reps)
{
    const uint16_t rs = (reps > 1U) ? 16U : 0U;
    scatter_vnchwconv_b32(VA0, VA2, reps, rs, rs);
    PipeBarrier<PIPE_V>();
    scatter_vnchwconv_b32(VA2, VA0, reps, rs, rs);
    PipeBarrier<PIPE_V>();
}

static __aicore__ inline void SwInterleave2xU32ToDst(
    SwBuf bSb0, int32_t sb0Off, SwBuf bDst, int32_t dstOff, uint8_t reps, bool waitMte3, event_t evCur)
{
    const uint16_t rs = (reps > 1U) ? 16U : 0U;
    RawSetVaSrc16Linear((uint64_t)(bSb0.p + sb0Off), 32ULL);
    scatter_vnchwconv_b32(VA0, VA2, reps, rs, rs);
    PipeBarrier<PIPE_V>();
    if (waitMte3) {
        WaitFlag<HardEvent::MTE3_V>(evCur);
    }
    RawSetVaSrc16Linear((uint64_t)(bDst.p + dstOff), 32ULL);
    scatter_vnchwconv_b32(VA2, VA0, reps, rs, rs);
    PipeBarrier<PIPE_V>();
}

static __aicore__ inline void Interleave4xU32B32PreSb0ToSb1(SwBuf bSb0, SwBuf bSb1, uint8_t reps)
{
    const uint8_t reps2 = static_cast<uint8_t>(2U * reps);
    scatter_vnchwconv_b32(VA0, VA2, reps2, 16U, 16U);
    PipeBarrier<PIPE_V>();

    SetMaskNorm();
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
    SwOrBlkStride(bSb0, 0 * 8, bSb1, 0 * 8, reps, 4U, 2U, 32U, 32U);
    SwOrBlkStride(bSb0, 1 * 8, bSb1, 1 * 8, reps, 4U, 2U, 32U, 32U);
    SwOrBlkStride(bSb0, 2 * 8, bSb1, 16 * 8, reps, 4U, 2U, 32U, 32U);
    SwOrBlkStride(bSb0, 3 * 8, bSb1, 17 * 8, reps, 4U, 2U, 32U, 32U);
    PipeBarrier<PIPE_V>();

    scatter_vnchwconv_b32(VA0, VA2, reps2, 16U, 16U);
    PipeBarrier<PIPE_V>();
}

static __aicore__ inline void Interleave4xU32B32FinishSb1ToSb2(SwBuf bYOut, int32_t yOff, SwBuf bSb1, uint8_t reps)
{
    SetMaskNorm();
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
    SwOrBlkStride(bYOut, yOff + 0 * 8, bSb1, 0 * 8, reps, 4U, 2U, 32U, 32U);
    SwOrBlkStride(bYOut, yOff + 1 * 8, bSb1, 1 * 8, reps, 4U, 2U, 32U, 32U);
    SwOrBlkStride(bYOut, yOff + 2 * 8, bSb1, 16 * 8, reps, 4U, 2U, 32U, 32U);
    SwOrBlkStride(bYOut, yOff + 3 * 8, bSb1, 17 * 8, reps, 4U, 2U, 32U, 32U);
    PipeBarrier<PIPE_V>();
}

static __aicore__ inline void SwPack2xU32ToStride16Sb01(
    SwBuf sb0, int32_t dstOff, int32_t y0Off, int32_t y1Off, SwBuf sb1, uint8_t reps)
{
    SetMaskNorm();
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
    SwOrDstRs(sb1, 0, sb0, y0Off, sb0, y0Off, reps, 16U);
    SwOrDstRs(sb1, 64, sb0, y1Off, sb0, y1Off, reps, 16U);
    PipeBarrier<PIPE_V>();
    SwOr(sb0, dstOff, sb1, 0, sb1, 0, static_cast<uint8_t>(2U * reps));
    PipeBarrier<PIPE_V>();
}

} // namespace DetailM32M64
} // namespace NsGf2Poly

#endif
