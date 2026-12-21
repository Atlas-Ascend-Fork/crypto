/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_GF2_POLY_M32_M64_CLMUL64_HPP
#define CANN_CRYPTO_GF2_POLY_M32_M64_CLMUL64_HPP

#include "gf2_poly_m32_m64_ops.hpp"

namespace NsGf2Poly {
namespace DetailM32M64 {

// 17-wave fused 64-bit carry-less multiplication modulo x^64 and 128-step vector Horner fallback.

template <int32_t DST_BASE, int32_t A_BASE, int32_t B_BASE, int32_t S>
static __aicore__ inline void SwEmit9ContigRev(SwBuf sb1, SwBuf sb0, uint8_t reps)
{
#pragma unroll 1
    for (int32_t i = 0; i < 3; ++i) {
        const int32_t aOff = (A_BASE + 4 - 2 * i) * S;
        const int32_t dOff = (DST_BASE + 3 * i) * S;
        SwMul32(sb1, dOff + 0 * S, sb0, aOff, sb0, (B_BASE + 0) * S, reps);
        SwMul32(sb1, dOff + 1 * S, sb0, aOff, sb0, (B_BASE + 2) * S, reps);
        SwMul32(sb1, dOff + 2 * S, sb0, aOff, sb0, (B_BASE + 4) * S, reps);
    }
}

template <int32_t S, int32_t MASK_ELEMS>
static __aicore__ __attribute__((always_inline)) inline void SwClmul64FusedWaves1To2(
    SwBuf sb0, SwBuf sb1, SwBuf sb2Scr, SwBuf cBase, int32_t nibBaseOff, uint8_t reps)
{
#pragma unroll 1
    for (int32_t r = 0; r < 4; ++r) {
        const int32_t mE = nibBaseOff + r * MASK_ELEMS;
        SwAnd(sb0, (2 * r) * S, sb1, 0 * S, cBase, mE + 64, reps);
        SwAnd(sb0, (8 + 2 * r) * S, sb1, 2 * S, cBase, mE + 64, reps);
        SwAnd(sb0, (2 * r + 1) * S, sb1, 3 * S, cBase, mE + 0, reps);
        SwAnd(sb0, (9 + 2 * r) * S, sb1, 1 * S, cBase, mE + 0, reps);
    }
    SwAnd(sb0, 16 * S, sb1, 0 * S, cBase, 3 * MASK_ELEMS + 64, reps);
    SwAnd(sb0, 18 * S, sb1, 0 * S, cBase, 4 * MASK_ELEMS + 64, reps);
    SwAnd(sb0, 20 * S, sb1, 0 * S, cBase, 5 * MASK_ELEMS + 64, reps);
    SwAnd(sb0, 17 * S, sb1, 1 * S, cBase, 3 * MASK_ELEMS + 0, reps);
    SwAnd(sb0, 19 * S, sb1, 1 * S, cBase, 4 * MASK_ELEMS + 0, reps);
    SwAnd(sb0, 21 * S, sb1, 1 * S, cBase, 5 * MASK_ELEMS + 0, reps);
    SwShr32(sb2Scr, 0 * S, sb1, 0 * S, 16U, reps);
    SwShr32(sb2Scr, 1 * S, sb1, 1 * S, 16U, reps);
    PipeBarrier<PIPE_V>();

#pragma unroll 1
    for (int32_t j = 0; j < 4; ++j) {
        const int32_t bi0 = (0 - j) & 3;
        const int32_t bi1 = (1 - j) & 3;
        SwMul32(sb1, (16 + 2 * j) * S, sb0, (2 * j) * S, sb0, (2 * bi0 + 1) * S, reps);
        SwMul32(sb1, (16 + 2 * j + 1) * S, sb0, (8 + 2 * j) * S, sb0, (8 + 2 * bi0 + 1) * S, reps);
        SwMul32(sb1, (24 + 2 * j) * S, sb0, (2 * j) * S, sb0, (2 * bi1 + 1) * S, reps);
        SwMul32(sb1, (24 + 2 * j + 1) * S, sb0, (8 + 2 * j) * S, sb0, (8 + 2 * bi1 + 1) * S, reps);
    }
    SwEmit9ContigRev<0, 16, 17, S>(sb1, sb0, reps);
    SwAnd(sb0, 23 * S, sb2Scr, 0 * S, cBase, 3 * MASK_ELEMS + 64, reps);
    SwAnd(sb0, 25 * S, sb2Scr, 0 * S, cBase, 4 * MASK_ELEMS + 64, reps);
    SwAnd(sb0, 27 * S, sb2Scr, 0 * S, cBase, 5 * MASK_ELEMS + 64, reps);
    SwAnd(sb0, 22 * S, sb2Scr, 1 * S, cBase, 3 * MASK_ELEMS + 0, reps);
    SwAnd(sb0, 24 * S, sb2Scr, 1 * S, cBase, 4 * MASK_ELEMS + 0, reps);
    SwAnd(sb0, 26 * S, sb2Scr, 1 * S, cBase, 5 * MASK_ELEMS + 0, reps);
    PipeBarrier<PIPE_V>();
}

template <int32_t S, int32_t MASK_ELEMS>
static __aicore__ __attribute__((always_inline)) inline void SwClmul64FusedWaves3To4(
    SwBuf sb0, SwBuf sb1, SwBuf sb2Scr, SwBuf cBase, uint8_t reps)
{
    SwAnd(sb0, 28 * S, sb1, 6 * S, cBase, 0 * MASK_ELEMS + 64, reps);
    SwAnd(sb0, 29 * S, sb1, 5 * S, cBase, 0 * MASK_ELEMS + 0, reps);
    SwAnd(sb0, 30 * S, sb1, 7 * S, cBase, 1 * MASK_ELEMS + 0, reps);
    SwAnd(sb0, 31 * S, sb1, 2 * S, cBase, 1 * MASK_ELEMS + 64, reps);
    SwAnd(sb0, 32 * S, sb1, 8 * S, cBase, 2 * MASK_ELEMS + 64, reps);
    SwAnd(sb0, 33 * S, sb1, 4 * S, cBase, 2 * MASK_ELEMS + 64, reps);
#pragma unroll 1
    for (int32_t p = 0; p < 8; ++p) {
        SwAdd32(sb2Scr, p * S, sb1, (16 + 2 * p) * S, sb1, (16 + 2 * p + 1) * S, reps);
    }
    SwAdd32(sb1, 9 * S, sb0, 16 * S, sb0, 23 * S, reps);
    SwAdd32(sb1, 10 * S, sb0, 18 * S, sb0, 25 * S, reps);
    SwAdd32(sb1, 11 * S, sb0, 20 * S, sb0, 27 * S, reps);
    SwAdd32(sb1, 12 * S, sb0, 22 * S, sb0, 17 * S, reps);
    SwAdd32(sb1, 13 * S, sb0, 24 * S, sb0, 19 * S, reps);
    SwAdd32(sb1, 14 * S, sb0, 26 * S, sb0, 21 * S, reps);
    PipeBarrier<PIPE_V>();

    SwAnd(sb0, 16 * S, sb1, 9 * S, cBase, 3 * MASK_ELEMS + 0, reps);
    SwAnd(sb0, 18 * S, sb1, 10 * S, cBase, 4 * MASK_ELEMS + 64, reps);
    SwAnd(sb0, 20 * S, sb1, 11 * S, cBase, 5 * MASK_ELEMS + 0, reps);
    SwAnd(sb0, 17 * S, sb1, 12 * S, cBase, 3 * MASK_ELEMS + 64, reps);
    SwAnd(sb0, 19 * S, sb1, 13 * S, cBase, 4 * MASK_ELEMS + 0, reps);
    SwAnd(sb0, 21 * S, sb1, 14 * S, cBase, 5 * MASK_ELEMS + 64, reps);
#pragma unroll 1
    for (int32_t j = 0; j < 4; ++j) {
        const int32_t bi2 = (2 - j) & 3;
        const int32_t bi3 = (3 - j) & 3;
        SwMul32(sb1, (24 + 2 * j) * S, sb0, (2 * j) * S, sb0, (2 * bi2 + 1) * S, reps);
        SwMul32(sb1, (24 + 2 * j + 1) * S, sb0, (8 + 2 * j) * S, sb0, (8 + 2 * bi2 + 1) * S, reps);
        SwMul32(sb1, (32 + j) * S, sb0, (2 * j) * S, sb0, (2 * bi3 + 1) * S, reps);
        SwMul32(sb1, (5 + j) * S, sb0, (8 + 2 * j) * S, sb0, (8 + 2 * bi3 + 1) * S, reps);
    }
    SwEmit9ContigRev<15, 22, 23, S>(sb1, sb0, reps);
    PipeBarrier<PIPE_V>();
}

template <int32_t S, int32_t MASK_ELEMS>
static __aicore__ __attribute__((always_inline)) inline void SwClmul64FusedWave5(
    SwBuf sb0, SwBuf sb1, SwBuf sb2Scr, SwBuf cBase, int32_t nibBaseOff, uint8_t reps)
{
    SwAdd32(sb1, 10 * S, sb0, 28 * S, sb0, 29 * S, reps);
    SwAdd32(sb1, 12 * S, sb0, 30 * S, sb0, 31 * S, reps);
    SwAdd32(sb1, 9 * S, sb0, 32 * S, sb0, 33 * S, reps);
    SwAnd(sb0, 8 * S, sb2Scr, 0 * S, cBase, nibBaseOff + 0 * MASK_ELEMS + 64, reps);
    SwAnd(sb0, 9 * S, sb2Scr, 1 * S, cBase, nibBaseOff + 0 * MASK_ELEMS + 0, reps);
    SwAnd(sb0, 10 * S, sb2Scr, 2 * S, cBase, nibBaseOff + 0 * MASK_ELEMS + 64, reps);
    SwAnd(sb0, 12 * S, sb2Scr, 4 * S, cBase, nibBaseOff + 1 * MASK_ELEMS + 64, reps);
    SwAnd(sb0, 13 * S, sb2Scr, 5 * S, cBase, nibBaseOff + 1 * MASK_ELEMS + 0, reps);
    SwAnd(sb0, 14 * S, sb2Scr, 6 * S, cBase, nibBaseOff + 1 * MASK_ELEMS + 64, reps);
    SwAnd(sb0, 22 * S, sb1, 21 * S, cBase, 0 * MASK_ELEMS + 0, reps);
    SwAnd(sb0, 23 * S, sb1, 20 * S, cBase, 0 * MASK_ELEMS + 64, reps);
    SwAnd(sb0, 24 * S, sb1, 22 * S, cBase, 1 * MASK_ELEMS + 64, reps);
    SwAnd(sb0, 25 * S, sb1, 17 * S, cBase, 1 * MASK_ELEMS + 0, reps);
    SwAnd(sb0, 26 * S, sb1, 23 * S, cBase, 2 * MASK_ELEMS + 0, reps);
    SwAnd(sb0, 27 * S, sb1, 19 * S, cBase, 2 * MASK_ELEMS + 0, reps);
#pragma unroll 1
    for (int32_t p = 0; p < 4; ++p) {
        SwAdd32(sb0, p * S, sb1, (24 + 2 * p) * S, sb1, (24 + 2 * p + 1) * S, reps);
        SwAdd32(sb0, (4 + p) * S, sb1, (32 + p) * S, sb1, (5 + p) * S, reps);
    }
    PipeBarrier<PIPE_V>();
}

template <int32_t S, int32_t MASK_ELEMS>
static __aicore__ __attribute__((always_inline)) inline void SwClmul64FusedWave6(
    SwBuf sb0, SwBuf sb1, SwBuf sb2Scr, SwBuf cBase, int32_t nibBaseOff, uint8_t reps)
{
    SwAdd32(sb2Scr, 0 * S, sb1, 10 * S, sb1, 1 * S, reps);
    SwAdd32(sb2Scr, 1 * S, sb1, 12 * S, sb1, 3 * S, reps);
    SwAdd32(sb2Scr, 2 * S, sb1, 9 * S, sb1, 0 * S, reps);
    SwEmit9ContigRev<20, 16, 17, S>(sb1, sb0, reps);
    SwAdd32(sb1, 31 * S, sb0, 22 * S, sb0, 23 * S, reps);
    SwAdd32(sb1, 33 * S, sb0, 24 * S, sb0, 25 * S, reps);
    SwAdd32(sb1, 32 * S, sb0, 26 * S, sb0, 27 * S, reps);
    SwAdd32(sb1, 29 * S, sb0, 8 * S, sb0, 9 * S, reps);
    SwAdd32(sb1, 34 * S, sb0, 12 * S, sb0, 13 * S, reps);
    SwAdd32(sb1, 30 * S, sb0, 10 * S, sb2Scr, 3 * S, reps);
    SwAdd32(sb1, 35 * S, sb0, 14 * S, sb2Scr, 7 * S, reps);
    SwAnd(sb1, 8 * S, sb0, 0 * S, cBase, nibBaseOff + 2 * MASK_ELEMS + 64, reps);
    SwAnd(sb1, 11 * S, sb0, 1 * S, cBase, nibBaseOff + 2 * MASK_ELEMS + 0, reps);
    SwAnd(sb1, 14 * S, sb0, 2 * S, cBase, nibBaseOff + 2 * MASK_ELEMS + 64, reps);
    SwAnd(sb1, 4 * S, sb0, 4 * S, cBase, nibBaseOff + 3 * MASK_ELEMS + 64, reps);
    SwAnd(sb1, 5 * S, sb0, 5 * S, cBase, nibBaseOff + 3 * MASK_ELEMS + 0, reps);
    SwAnd(sb1, 6 * S, sb0, 6 * S, cBase, nibBaseOff + 3 * MASK_ELEMS + 64, reps);
    SwAnd(sb1, 7 * S, sb0, 7 * S, cBase, nibBaseOff + 3 * MASK_ELEMS + 0, reps);
    PipeBarrier<PIPE_V>();
}

template <int32_t S, int32_t MASK_ELEMS>
static __aicore__ __attribute__((always_inline)) inline void SwClmul64FusedWaves7To8(
    SwBuf sb0, SwBuf sb1, SwBuf sb2Scr, SwBuf cBase, int32_t nibBaseOff, uint8_t reps)
{
    SwAdd32(sb2Scr, 5 * S, sb1, 14 * S, sb0, 3 * S, reps);
    SwAdd32(sb0, 0 * S, sb1, 8 * S, sb1, 11 * S, reps);
    SwAdd32(sb0, 2 * S, sb1, 4 * S, sb1, 5 * S, reps);
    SwAdd32(sb0, 1 * S, sb1, 6 * S, sb1, 7 * S, reps);
    SwAdd32(sb0, 4 * S, sb1, 29 * S, sb1, 30 * S, reps);
    SwAdd32(sb0, 5 * S, sb1, 34 * S, sb1, 35 * S, reps);
    SwAdd32(sb0, 31 * S, sb1, 31 * S, sb1, 16 * S, reps);
    SwAdd32(sb0, 32 * S, sb1, 33 * S, sb1, 18 * S, reps);
    SwAdd32(sb0, 33 * S, sb1, 32 * S, sb1, 15 * S, reps);
    SwAnd(sb0, 22 * S, sb1, 26 * S, cBase, 0 * MASK_ELEMS + 64, reps);
    SwAnd(sb0, 23 * S, sb1, 25 * S, cBase, 0 * MASK_ELEMS + 0, reps);
    SwAnd(sb0, 24 * S, sb1, 27 * S, cBase, 1 * MASK_ELEMS + 0, reps);
    SwAnd(sb0, 25 * S, sb1, 22 * S, cBase, 1 * MASK_ELEMS + 64, reps);
    SwAnd(sb0, 26 * S, sb1, 28 * S, cBase, 2 * MASK_ELEMS + 64, reps);
    SwAnd(sb0, 27 * S, sb1, 24 * S, cBase, 2 * MASK_ELEMS + 64, reps);
    SwAnd(sb1, 0 * S, sb2Scr, 0 * S, cBase, 0 * MASK_ELEMS + 64, reps);
    SwAnd(sb1, 1 * S, sb2Scr, 1 * S, cBase, 1 * MASK_ELEMS + 0, reps);
    SwAnd(sb1, 2 * S, sb2Scr, 2 * S, cBase, 2 * MASK_ELEMS + 64, reps);
    PipeBarrier<PIPE_V>();

    SwOr(sb2Scr, 0 * S, sb1, 0 * S, sb1, 1 * S, reps);
    SwAdd32(sb1, 6 * S, sb0, 2 * S, sb0, 1 * S, reps);
    SwAdd32(sb1, 16 * S, sb0, 22 * S, sb0, 23 * S, reps);
    SwAdd32(sb1, 18 * S, sb0, 24 * S, sb0, 25 * S, reps);
    SwAdd32(sb1, 17 * S, sb0, 26 * S, sb0, 27 * S, reps);
    SwAdd32(sb1, 3 * S, sb0, 0 * S, sb2Scr, 5 * S, reps);
    SwAnd(sb1, 4 * S, sb0, 4 * S, cBase, nibBaseOff + 0 * MASK_ELEMS + 64, reps);
    SwAnd(sb1, 5 * S, sb0, 5 * S, cBase, nibBaseOff + 1 * MASK_ELEMS + 0, reps);
    SwAnd(sb1, 30 * S, sb0, 31 * S, cBase, 0 * MASK_ELEMS + 0, reps);
    SwAnd(sb1, 31 * S, sb0, 32 * S, cBase, 1 * MASK_ELEMS + 64, reps);
    SwAnd(sb1, 32 * S, sb0, 33 * S, cBase, 2 * MASK_ELEMS + 0, reps);
    PipeBarrier<PIPE_V>();
}

template <int32_t S, int32_t MASK_ELEMS>
static __aicore__ __attribute__((always_inline)) inline void SwClmul64FusedWaves9To12(
    SwBuf sb0, SwBuf sb1, SwBuf sb2Scr, SwBuf cBase, int32_t nibBaseOff, uint8_t reps)
{
    SwAnd(sb0, 0 * S, sb1, 3 * S, cBase, nibBaseOff + 2 * MASK_ELEMS + 0, reps);
    SwAnd(sb0, 1 * S, sb1, 6 * S, cBase, nibBaseOff + 3 * MASK_ELEMS + 64, reps);
    SwOr(sb0, 2 * S, sb1, 4 * S, sb1, 5 * S, reps);
    SwOr(sb0, 25 * S, sb1, 30 * S, sb1, 31 * S, reps);
    SwAdd32(sb0, 18 * S, sb1, 16 * S, sb1, 21 * S, reps);
    SwAdd32(sb0, 19 * S, sb1, 18 * S, sb1, 23 * S, reps);
    SwAdd32(sb0, 20 * S, sb1, 17 * S, sb1, 20 * S, reps);
    SwOr(sb2Scr, 1 * S, sb2Scr, 0 * S, sb1, 2 * S, reps);
    PipeBarrier<PIPE_V>();

    SwOr(sb2Scr, 0 * S, sb0, 25 * S, sb1, 32 * S, reps);
    SwOr(sb1, 1 * S, sb0, 0 * S, sb0, 1 * S, reps);
    SwAnd(sb1, 18 * S, sb0, 18 * S, cBase, 0 * MASK_ELEMS + 64, reps);
    SwAnd(sb1, 19 * S, sb0, 19 * S, cBase, 1 * MASK_ELEMS + 0, reps);
    SwAnd(sb1, 20 * S, sb0, 20 * S, cBase, 2 * MASK_ELEMS + 64, reps);
    PipeBarrier<PIPE_V>();

    SwOr(sb0, 3 * S, sb0, 2 * S, sb1, 1 * S, reps);
    SwOr(sb0, 26 * S, sb2Scr, 1 * S, sb2Scr, 0 * S, reps);
    SwAnd(sb0, 27 * S, sb2Scr, 1 * S, sb2Scr, 0 * S, reps);
    SwOr(sb0, 17 * S, sb1, 18 * S, sb1, 19 * S, reps);
    PipeBarrier<PIPE_V>();

    SwOr(sb1, 23 * S, sb0, 17 * S, sb1, 20 * S, reps);
    SwSub16(sb1, 22 * S, sb0, 26 * S, sb0, 27 * S, reps);
    SwOr(sb1, 0 * S, sb2Scr, 0 * S, sb0, 3 * S, reps);
    SwAnd(sb1, 1 * S, sb2Scr, 0 * S, sb0, 3 * S, reps);
    PipeBarrier<PIPE_V>();
}

template <int32_t S>
static __aicore__ __attribute__((always_inline)) inline void SwClmul64FusedWaves13To17(
    SwBuf sb0, SwBuf sb1, SwBuf sb2Scr, uint8_t reps)
{
    SwOr(sb0, 18 * S, sb1, 22 * S, sb1, 23 * S, reps);
    SwAnd(sb0, 19 * S, sb1, 22 * S, sb1, 23 * S, reps);
    SwSub16(sb0, 29 * S, sb1, 0 * S, sb1, 1 * S, reps);
    PipeBarrier<PIPE_V>();

    SwSub16(sb1, 24 * S, sb0, 18 * S, sb0, 19 * S, reps);
    PipeBarrier<PIPE_V>();

    SwShl32(sb0, 31 * S, sb1, 24 * S, 16U, reps);
    SwShr32(sb0, 28 * S, sb1, 24 * S, 16U, reps);
    PipeBarrier<PIPE_V>();

    SwOr(sb1, 0 * S, sb2Scr, 1 * S, sb0, 31 * S, reps);
    SwAnd(sb1, 1 * S, sb2Scr, 1 * S, sb0, 31 * S, reps);
    SwOr(sb1, 2 * S, sb0, 29 * S, sb0, 28 * S, reps);
    SwAnd(sb1, 3 * S, sb0, 29 * S, sb0, 28 * S, reps);
    PipeBarrier<PIPE_V>();

    SwSub16(sb0, 0 * S, sb1, 0 * S, sb1, 1 * S, reps);
    SwSub16(sb0, 1 * S, sb1, 2 * S, sb1, 3 * S, reps);
    PipeBarrier<PIPE_V>();
}

template <int32_t S, int32_t MASK_ELEMS>
static __aicore__ __attribute__((always_inline)) inline void SwClmul64ModX64Fused17V3(
    SwBuf sb0, SwBuf sb1, SwBuf sb2Scr, SwBuf cBase, int32_t nibBaseOff, uint8_t reps)
{
    static_assert(34 * S <= 248 * 64, "34 sb0 slots must fit below VA_TBL_VEC=248");
    static_assert(36 * S <= 256 * 64, "36 sb1 slots must fit in 64 KiB SB1");
    SetMaskNorm();
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
    SwClmul64FusedWaves1To2<S, MASK_ELEMS>(sb0, sb1, sb2Scr, cBase, nibBaseOff, reps);
    SwClmul64FusedWaves3To4<S, MASK_ELEMS>(sb0, sb1, sb2Scr, cBase, reps);
    SwClmul64FusedWave5<S, MASK_ELEMS>(sb0, sb1, sb2Scr, cBase, nibBaseOff, reps);
    SwClmul64FusedWave6<S, MASK_ELEMS>(sb0, sb1, sb2Scr, cBase, nibBaseOff, reps);
    SwClmul64FusedWaves7To8<S, MASK_ELEMS>(sb0, sb1, sb2Scr, cBase, nibBaseOff, reps);
    SwClmul64FusedWaves9To12<S, MASK_ELEMS>(sb0, sb1, sb2Scr, cBase, nibBaseOff, reps);
    SwClmul64FusedWaves13To17<S>(sb0, sb1, sb2Scr, reps);
}

template <int32_t MASK_ELEMS>
static __aicore__ inline void SwInitClmulMasks10(SwBuf cBase)
{
    constexpr uint8_t M_REPS = static_cast<uint8_t>(MASK_ELEMS / 64);
    uint32_t m = 0x49249249U;
#pragma unroll 1
    for (int32_t i = 0; i < 3; ++i) {
        SwDup32(cBase, i * MASK_ELEMS, static_cast<int32_t>(m), M_REPS);
        SwDup32(cBase, (3 + i) * MASK_ELEMS, static_cast<int32_t>(m & 0xFFFFU), M_REPS);
        m <<= 1;
    }
#pragma unroll 1
    for (int32_t r = 0; r < 4; ++r) {
        SwDup32(cBase, (6 + r) * MASK_ELEMS, static_cast<int32_t>(0x11111111U << r), M_REPS);
    }
}

// Compact 128-step vector Horner fallback for general non-monomial 64-bit moduli.
template <int32_t S>
static __aicore__ inline void SwMulRedHorner64(SwBuf sb0, SwBuf sb1, SwBuf sb2Scr, uint64_t p64)
{
    static_assert((S % 64) == 0 && ((S / 64) & 1) == 1, "S must be an odd multiple of 64 int32s for opposite parity");
    constexpr uint8_t R1 = static_cast<uint8_t>(S / 64);
    constexpr uint8_t R2 = static_cast<uint8_t>(2 * R1);
    SetMaskNorm();
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
    SwDup32(sb2Scr, 0 * S, static_cast<int32_t>(static_cast<uint32_t>(p64)), R1);
    SwDup32(sb2Scr, 1 * S, static_cast<int32_t>(static_cast<uint32_t>(p64 >> 32)), R1);
    SwOr(sb2Scr, 2 * S, sb1, 0 * S, sb1, 0 * S, R1);
    SwOr(sb2Scr, 3 * S, sb1, 2 * S, sb1, 2 * S, R1);
    SwOr(sb0, 2 * S, sb1, 1 * S, sb1, 1 * S, R1);
    SwOr(sb0, 3 * S, sb1, 3 * S, sb1, 3 * S, R1);
    SwDup32(sb0, 0 * S, 0, R2);
    PipeBarrier<PIPE_V>();

#pragma unroll 1
    for (int32_t step = 0; step < 128; ++step) {
        const int32_t xOff = ((step & 1) * 2) * S;
        SwShr32(sb1, 0 * S, sb0, xOff, 31U, R2);
        SwShl32(sb1, 2 * S, sb0, xOff, 1U, R2);
        PipeBarrier<PIPE_V>();

        SwMuls32(sb0, 4 * S, sb1, 1 * S, -1, R1);
        SwOr(sb0, xOff + 1 * S, sb1, 3 * S, sb1, 0 * S, R1);
        SwOr(sb0, xOff + 0 * S, sb1, 2 * S, sb1, 2 * S, R1);
        PipeBarrier<PIPE_V>();

        SwAnd(sb1, 0 * S, sb0, 4 * S, sb2Scr, xOff + 0 * S, R1);
        SwAnd(sb1, 1 * S, sb0, 4 * S, sb2Scr, xOff + 1 * S, R1);
        PipeBarrier<PIPE_V>();

        SwOr(sb0, 7 * S, sb0, 0 * S, sb1, 0 * S, R2);
        SwAnd(sb1, 3 * S, sb0, 0 * S, sb1, 0 * S, R2);
        PipeBarrier<PIPE_V>();

        SwSub16(sb0, 0 * S, sb0, 7 * S, sb1, 3 * S, R2);
        PipeBarrier<PIPE_V>();
    }
}

template <uint32_t TOTAL_BYTES>
struct SwUbArena {
#if !defined(__CCE_AICORE__)
    TPipe cpuPipe;
    TBuf<TPosition::VECCALC> cpuBuf;
#endif
    SwBuf ub0;
    __aicore__ __attribute__((always_inline)) inline SwUbArena()
#if defined(__CCE_AICORE__)
        : ub0(reinterpret_cast<__ubuf__ int32_t*>(0))
    {}
#else
    {
        cpuPipe.InitBuffer(cpuBuf, TOTAL_BYTES);
        ub0 = SwBuf(cpuBuf.Get<int32_t>());
    }
#endif
};

struct SwBinaryGmSlice {
    __gm__ uint8_t* aGm;
    __gm__ uint8_t* bGm;
    __gm__ uint8_t* yGm;
    int64_t coreRows;
};

struct SwUnaryGmSlice {
    __gm__ uint8_t* tGm;
    __gm__ uint8_t* yGm;
    int64_t coreRows;
};

template <int32_t IN_BYTES, int32_t OUT_BYTES>
static __aicore__ __attribute__((always_inline)) inline bool SwResolveBinaryGm(
    GM_ADDR a, GM_ADDR b, GM_ADDR y, const Gf2PolyTilingData* td, SwBinaryGmSlice& io)
{
    int64_t startRow = 0;
    ComputeCoreRange(td, GetBlockIdx(), startRow, io.coreRows);
    if (io.coreRows <= 0) {
        return false;
    }
    io.aGm = (__gm__ uint8_t*)a + startRow * IN_BYTES;
    io.bGm = (__gm__ uint8_t*)b + startRow * IN_BYTES;
    io.yGm = (__gm__ uint8_t*)y + startRow * OUT_BYTES;
    return true;
}

template <int32_t IN_BYTES, int32_t OUT_BYTES>
static __aicore__ __attribute__((always_inline)) inline bool SwResolveUnaryGm(
    GM_ADDR t, GM_ADDR y, const Gf2PolyTilingData* td, SwUnaryGmSlice& io)
{
    int64_t startRow = 0;
    ComputeCoreRange(td, GetBlockIdx(), startRow, io.coreRows);
    if (io.coreRows <= 0) {
        return false;
    }
    io.tGm = (__gm__ uint8_t*)t + startRow * IN_BYTES;
    io.yGm = (__gm__ uint8_t*)y + startRow * OUT_BYTES;
    return true;
}

} // namespace DetailM32M64
} // namespace NsGf2Poly

#endif
