/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_GF2_POLY_WIDE32_REDUCE_HPP
#define CANN_CRYPTO_GF2_POLY_WIDE32_REDUCE_HPP

#include "gf2_poly_wide32_ops.hpp"

namespace NsGf2Poly {

// Modular reduction helpers for wide32: top-word pre-folding, 7-wave pentanomial folding, and LUT dense reduction.
template <int32_t NW, int32_t MODE>
static __aicore__ __attribute__((always_inline)) inline void W32PreFoldHtopW1(
    W32Ptr u, int32_t redKind, const uint32_t (&pentaExps)[3])
{
    if constexpr (MODE == OP_MODE_MUL_REDUCE) {
        if (__builtin_expect(redKind == 1, 1)) {
            constexpr int32_t htopEarly = (NW == 4) ? 524 : 545;
            W32Shr32(u.V(454), u.V(htopEarly), 32U - pentaExps[0], 3U);
            W32Shr32(u.V(457), u.V(htopEarly), 32U - pentaExps[1], 3U);
            W32Shr32(u.V(211), u.V(htopEarly), 32U - pentaExps[2], 3U);
        }
    }
}

template <int32_t MODE>
static __aicore__ __attribute__((always_inline)) inline void W32PreFoldHtopW2(W32Ptr u, int32_t redKind)
{
    if constexpr (MODE == OP_MODE_MUL_REDUCE) {
        if (__builtin_expect(redKind == 1, 1)) {
            W32Or16(u.V(604), u.V(454), u.V(457), 3U);
            W32And16(u.V(607), u.V(454), u.V(457), 3U);
        }
    }
}

template <int32_t MODE>
static __aicore__ __attribute__((always_inline)) inline void W32PreFoldHtopW3(W32Ptr u, int32_t redKind)
{
    if constexpr (MODE == OP_MODE_MUL_REDUCE) {
        if (__builtin_expect(redKind == 1, 1)) {
            W32Sub16(u.V(454), u.V(604), u.V(607), 3U);
        }
    }
}

template <int32_t MODE>
static __aicore__ __attribute__((always_inline)) inline void W32PreFoldHtopW4(W32Ptr u, int32_t redKind)
{
    if constexpr (MODE == OP_MODE_MUL_REDUCE) {
        if (__builtin_expect(redKind == 1, 1)) {
            W32Or16(u.V(604), u.V(454), u.V(211), 3U);
            W32And16(u.V(607), u.V(454), u.V(211), 3U);
        }
    }
}

template <int32_t MODE>
static __aicore__ __attribute__((always_inline)) inline void W32PreFoldHtopW5(W32Ptr u, int32_t redKind)
{
    W32PreFoldHtopW3<MODE>(u, redKind);
}

template <int32_t MODE>
static __aicore__ __attribute__((always_inline)) inline void W32PreFoldHtopW6(
    W32Ptr u, int32_t redKind, const uint32_t (&pentaExps)[3])
{
    if constexpr (MODE == OP_MODE_MUL_REDUCE) {
        if (__builtin_expect(redKind == 1, 1)) {
            W32Shl32(u.V(593), u.V(454), pentaExps[0], 3U);
            W32Shl32(u.V(599), u.V(454), pentaExps[1], 3U);
            W32Shl32(u.V(596), u.V(454), pentaExps[2], 3U);
        }
    }
}

template <int32_t MODE>
static __aicore__ __attribute__((always_inline)) inline void W32PreFoldHtopW7(W32Ptr u, int32_t redKind)
{
    if constexpr (MODE == OP_MODE_MUL_REDUCE) {
        if (__builtin_expect(redKind == 1, 1)) {
            W32Or16(u.V(210), u.V(599), u.V(596), 3U);
            W32And16(u.V(213), u.V(599), u.V(596), 3U);
            W32Or16(u.V(204), u.V(454), u.V(593), 3U);
            W32And16(u.V(207), u.V(454), u.V(593), 3U);
        }
    }
}

template <int32_t MODE>
static __aicore__ __attribute__((always_inline)) inline void W32PreFoldHtopW8(W32Ptr u, int32_t redKind)
{
    if constexpr (MODE == OP_MODE_MUL_REDUCE) {
        if (__builtin_expect(redKind == 1, 1)) {
            W32Sub16(u.V(451), u.V(204), u.V(207), 3U);
            W32Sub16(u.V(455), u.V(210), u.V(213), 3U);
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void W32ReducePentaV4Waves1To3(
    W32Ptr u, int32_t v, const uint32_t (&pentaExps)[3])
{
    const uint8_t span = static_cast<uint8_t>(4 * v);
    const uint8_t rem = static_cast<uint8_t>(3 * v);
    const uint8_t r1 = static_cast<uint8_t>(v);
    const int32_t h = 4 * v;
    constexpr int32_t sb2 = 512;

    const uint32_t e1 = pentaExps[0];
    const uint32_t e2 = pentaExps[1];
    const uint32_t e3 = pentaExps[2];

    W32RawEnterWave16();
    W32Or16(u.V(sb2 + 0), u.V(0), u.V(451), r1);
    W32And16(u.V(sb2 + 5), u.V(0), u.V(451), r1);
    W32Or16(u.V(sb2 + 10), u.V(h), u.V(455), r1);
    W32And16(u.V(sb2 + 15), u.V(h), u.V(455), r1);
    W32Shr32(u.V(257), u.V(h), 32U - e1, rem);
    W32Shr32(u.V(270), u.V(h), 32U - e2, rem);
    W32Shr32(u.V(283), u.V(h), 32U - e3, rem);
    W32Shl32(u.V(296), u.V(h), e1, span);
    W32Shl32(u.V(313), u.V(h), e2, span);
    W32Shl32(u.V(331), u.V(h), e3, span);
    PipeBarrier<PIPE_V>();

    W32Or16(u.V(sb2 + 20), u.V(331 + v), u.V(h + v), rem);
    W32And16(u.V(sb2 + 33), u.V(331 + v), u.V(h + v), rem);
    W32Or16(u.V(sb2 + 46), u.V(v), u.V(257), rem);
    W32And16(u.V(sb2 + 59), u.V(v), u.V(257), rem);
    W32Or16(u.V(52), u.V(296), u.V(313), span);
    W32And16(u.V(69), u.V(296), u.V(313), span);
    W32Or16(u.V(158), u.V(270), u.V(283), rem);
    W32And16(u.V(171), u.V(270), u.V(283), rem);
    W32Sub16(u.V(204), u.V(sb2 + 0), u.V(sb2 + 5), r1);
    W32Sub16(u.V(209), u.V(sb2 + 10), u.V(sb2 + 15), r1);
    PipeBarrier<PIPE_V>();

    W32Or16(u.V(sb2 + 0), u.V(204), u.V(331), r1);
    W32And16(u.V(sb2 + 5), u.V(204), u.V(331), r1);
    W32Sub16(u.V(256), u.V(52), u.V(69), span);
    W32Sub16(u.V(288), u.V(158), u.V(171), rem);
    W32Sub16(u.V(273), u.V(sb2 + 20), u.V(sb2 + 33), rem);
    W32Sub16(u.V(301), u.V(sb2 + 46), u.V(sb2 + 59), rem);
    PipeBarrier<PIPE_V>();
}

static __aicore__ __attribute__((always_inline)) inline void W32ReducePentaV4Waves4To7(W32Ptr u, int32_t v)
{
    const uint8_t rem = static_cast<uint8_t>(3 * v);
    const uint8_t r1 = static_cast<uint8_t>(v);
    const uint8_t half = static_cast<uint8_t>(v >> 1);
    constexpr int32_t sb2 = 512;

    W32Or16(u.V(sb2 + 60), u.V(209), u.V(256), r1);
    W32And16(u.V(sb2 + 65), u.V(209), u.V(256), r1);
    W32Or16(u.V(sb2 + 12), u.V(288), u.V(301), rem);
    W32And16(u.V(sb2 + 25), u.V(288), u.V(301), rem);
    W32Or16(u.V(60), u.V(256 + v), u.V(273), rem);
    W32And16(u.V(73), u.V(256 + v), u.V(273), rem);
    W32Sub16(u.V(351), u.V(sb2 + 0), u.V(sb2 + 5), r1);
    PipeBarrier<PIPE_V>();

    W32Sub16(u.V(273), u.V(60), u.V(73), rem);
    W32Sub16(u.V(v), u.V(sb2 + 12), u.V(sb2 + 25), rem);
    W32Sub16(u.V(204), u.V(sb2 + 60), u.V(sb2 + 65), r1);
    PipeBarrier<PIPE_V>();

    W32Or16(u.V(sb2 + 0), u.V(204), u.V(351), r1);
    W32And16(u.V(sb2 + 5), u.V(204), u.V(351), r1);
    W32Or16(u.V(sb2 + 12), u.V(v), u.V(273), rem);
    W32And16(u.V(sb2 + 25), u.V(v), u.V(273), rem);
    PipeBarrier<PIPE_V>();

    W32Sub16(u.V(0), u.V(sb2 + 0), u.V(sb2 + 5), half);
    W32Sub16(u.V(21).B(128), u.V(sb2 + 0 + half), u.V(sb2 + 5 + half), half);
#pragma unroll
    for (int32_t c = 0; c < 3; ++c) {
        W32Sub16(u.V(5 * (c + 1)), u.V(sb2 + 12 + c * v), u.V(sb2 + 25 + c * v), half);
        W32Sub16(u.V(21 + 5 * (c + 1)).B(128), u.V(sb2 + 12 + c * v + half), u.V(sb2 + 25 + c * v + half), half);
    }
    PipeBarrier<PIPE_V>();
}

static __aicore__ __attribute__((always_inline)) inline void W32ReducePentanomial32Hyper7V4(
    W32Ptr u, int32_t v, const uint32_t (&pentaExps)[3])
{
    W32ReducePentaV4Waves1To3(u, v, pentaExps);
    W32ReducePentaV4Waves4To7(u, v);
}

template <int32_t NW, int32_t C_BASE_VEC>
static __aicore__ __attribute__((always_inline)) inline void W32ReducePentaWaves1To3(
    W32Ptr u, const uint32_t (&pentaExps)[3])
{
    constexpr int32_t v = 3;
    constexpr int32_t spanI = NW * v;
    constexpr int32_t remI = (NW - 1) * v;
    constexpr uint8_t span = static_cast<uint8_t>(spanI);
    constexpr uint8_t rem = static_cast<uint8_t>(remI);
    constexpr uint8_t r1 = 3U;
    constexpr int32_t h = spanI;
    constexpr int32_t sb2 = C_BASE_VEC;

    const uint32_t e1 = pentaExps[0];
    const uint32_t e2 = pentaExps[1];
    const uint32_t e3 = pentaExps[2];

    W32RawEnterWave16();
    W32Or16(u.V(sb2 + 0), u.V(0), u.V(451), r1);
    W32And16(u.V(sb2 + 3), u.V(0), u.V(451), r1);
    W32Or16(u.V(sb2 + 6), u.V(h), u.V(455), r1);
    W32And16(u.V(sb2 + 9), u.V(h), u.V(455), r1);
    W32Shr32(u.V(256 + 16), u.V(h), 32U - e1, rem);
    W32Shr32(u.V(256 + 40), u.V(h), 32U - e2, rem);
    W32Shr32(u.V(256 + 63), u.V(h), 32U - e3, rem);
    W32Shl32(u.V(256 + 86), u.V(h), e1, span);
    W32Shl32(u.V(256 + 115), u.V(h), e2, span);
    W32Shl32(u.V(256 + 145), u.V(h), e3, span);
    PipeBarrier<PIPE_V>();

    W32Or16(u.V(sb2 + 54), u.V(256 + 145 + v), u.V(h + v), rem);
    W32And16(u.V(sb2 + 79), u.V(256 + 145 + v), u.V(h + v), rem);
    W32Or16(u.V(sb2 + 12), u.V(v), u.V(256 + 16), rem);
    W32And16(u.V(sb2 + 12 + remI), u.V(v), u.V(256 + 16), rem);
    W32Or16(u.V(52), u.V(256 + 86), u.V(256 + 115), span);
    W32And16(u.V(77), u.V(256 + 86), u.V(256 + 115), span);
    W32Or16(u.V(158), u.V(256 + 40), u.V(256 + 63), rem);
    W32And16(u.V(158 + remI), u.V(256 + 40), u.V(256 + 63), rem);
    W32Sub16(u.V(204), u.V(sb2 + 0), u.V(sb2 + 3), r1);
    W32Sub16(u.V(207), u.V(sb2 + 6), u.V(sb2 + 9), r1);
    PipeBarrier<PIPE_V>();

    W32Or16(u.V(sb2 + 0), u.V(204), u.V(256 + 145), r1);
    W32And16(u.V(sb2 + 3), u.V(204), u.V(256 + 145), r1);
    W32Sub16(u.V(256 + 16), u.V(52), u.V(77), span);
    W32Sub16(u.V(256 + 46), u.V(sb2 + 54), u.V(sb2 + 79), rem);
    W32Sub16(u.V(256 + 74), u.V(158), u.V(158 + remI), rem);
    W32Sub16(u.V(256 + 97), u.V(sb2 + 12), u.V(sb2 + 12 + remI), rem);
    PipeBarrier<PIPE_V>();
}

template <int32_t NW, int32_t C_BASE_VEC>
static __aicore__ __attribute__((always_inline)) inline void W32ReducePentaWaves4To7(W32Ptr u)
{
    constexpr int32_t v = 3;
    constexpr int32_t remI = (NW - 1) * v;
    constexpr uint8_t rem = static_cast<uint8_t>(remI);
    constexpr uint8_t r1 = 3U;
    constexpr int32_t sb2 = C_BASE_VEC;

    W32Or16(u.V(sb2 + 60), u.V(207), u.V(256 + 16), r1);
    W32And16(u.V(sb2 + 63), u.V(207), u.V(256 + 16), r1);
    W32Or16(u.V(sb2 + 8), u.V(256 + 74), u.V(256 + 97), rem);
    W32And16(u.V(sb2 + 8 + remI), u.V(256 + 74), u.V(256 + 97), rem);
    W32Or16(u.V(60), u.V(256 + 16 + v), u.V(256 + 46), rem);
    W32And16(u.V(85), u.V(256 + 16 + v), u.V(256 + 46), rem);
    W32Sub16(u.V(256 + 1), u.V(sb2 + 0), u.V(sb2 + 3), r1);
    PipeBarrier<PIPE_V>();

    W32Sub16(u.V(256 + 16), u.V(60), u.V(85), rem);
    W32Sub16(u.V(v), u.V(sb2 + 8), u.V(sb2 + 8 + remI), rem);
    W32Sub16(u.V(204), u.V(sb2 + 60), u.V(sb2 + 63), r1);
    PipeBarrier<PIPE_V>();

    W32Or16(u.V(sb2 + 0), u.V(204), u.V(256 + 1), r1);
    W32And16(u.V(sb2 + 3), u.V(204), u.V(256 + 1), r1);
    W32Or16(u.V(sb2 + 8), u.V(v), u.V(256 + 16), rem);
    W32And16(u.V(sb2 + 8 + remI), u.V(v), u.V(256 + 16), rem);
    PipeBarrier<PIPE_V>();

    W32Sub16(u.V(0), u.V(sb2 + 0), u.V(sb2 + 3), r1);
    W32Sub16(u.V(v), u.V(sb2 + 8), u.V(sb2 + 8 + remI), rem);
    PipeBarrier<PIPE_V>();
}

template <int32_t NW, int32_t C_BASE_VEC>
static __aicore__ __attribute__((always_inline)) inline void W32ReducePentanomial32Hyper7(
    W32Ptr u, const uint32_t (&pentaExps)[3])
{
    W32ReducePentaWaves1To3<NW, C_BASE_VEC>(u, pentaExps);
    W32ReducePentaWaves4To7<NW, C_BASE_VEC>(u);
}

template <int32_t NW, bool USE_V4>
static __aicore__ __attribute__((always_inline)) inline void W32BuildDenseLut32(W32Ptr u, W32Ptr lut32)
{
    constexpr uint8_t nTables = static_cast<uint8_t>(4 * NW);
    constexpr uint8_t halfBrcbReps = static_cast<uint8_t>(8 * NW);
    constexpr uint8_t fullVecReps = static_cast<uint8_t>(16 * NW);
    constexpr int32_t tblVecs = 16 * NW;

    const W32Ptr hiExp = u.V(256);
    const W32Ptr tAnd = u.V(256 + tblVecs);
    const W32Ptr loSeeds4 = u.V(512);
    const W32Ptr tmpEven = u.V(544);
    const W32Ptr tmpOdd = u.V(576);
    const W32Ptr loSrc = u.V(USE_V4 ? 712 : 704);
    const W32Ptr hiSrc = u.V(USE_V4 ? 716 : 712);

    if constexpr (USE_V4) {
        SetMaskNorm();
        SetVectorMask<int32_t>(0ULL, FULL_MASK);
        W32Dup32Raw(u.V(243), static_cast<int32_t>(0x000003FC), 1U);
    }

    W32RawEnterWave16();
    W32Dup16Strided(u.V(96), static_cast<int16_t>(-1), 2U, 1U, 8U);
    W32Dup16Strided(u.V(98), static_cast<int16_t>(0), 2U, 1U, 8U);
    W32Vshl0Strided16(tmpEven, loSrc, nTables, 1U, 0U, 8U, 2U);
    W32Vshl0Strided16(tmpOdd, loSrc.B(32), nTables, 1U, 0U, 8U, 2U);
    W32Brcb32(hiExp, hiSrc, halfBrcbReps, 2U, 16U);
    PipeBarrier<PIPE_V>();

    W32Dup16Strided(u.V(96).B(32), static_cast<int16_t>(0), 1U, 2U, 8U);
    W32Dup16Strided(u.V(98).B(32), static_cast<int16_t>(-1), 1U, 2U, 8U);
    W32RawOr16Strided(hiExp.B(32), hiExp, hiExp, halfBrcbReps, 2, 2, 2, 16, 16, 16);
    PipeBarrier<PIPE_V>();

    W32And16BcastFast(tmpEven, tmpEven, u.V(97), u.V(96), nTables);
    W32And16BcastFast(tmpOdd, tmpOdd, u.V(99), u.V(98), nTables);
    PipeBarrier<PIPE_V>();

    W32Or16(loSeeds4, tmpEven, tmpOdd, nTables);
    PipeBarrier<PIPE_V>();

#pragma unroll 1
    for (int32_t q = 0; q < 4; ++q) {
        W32RawAnd16Strided(tAnd.B(q * 256), hiExp.B(q * 256), loSeeds4, nTables, 1, 1, 1, 32, 32, 8);
        W32RawOr16Strided(lut32.B(q * 256), hiExp.B(q * 256), loSeeds4, nTables, 1, 1, 1, 32, 32, 8);
    }
    PipeBarrier<PIPE_V>();
    W32Sub16(lut32, lut32, tAnd, fullVecReps);
    PipeBarrier<PIPE_V>();
}

template <int32_t NW, int32_t V>
static __aicore__ __attribute__((always_inline)) inline void W32ApplyDenseWord32(W32Ptr u, W32Ptr lut32, int32_t idx)
{
    constexpr uint8_t limbReps = static_cast<uint8_t>(V);
    constexpr uint8_t allReps = static_cast<uint8_t>(NW * V);
    const W32Ptr off0 = u.V(540);
    const W32Ptr off1 = u.V(256);
    const W32Ptr tOr0 = u.V(556);
    const W32Ptr tAnd0 = u.V(585);
    const W32Ptr hiWord = u.V(idx * V);
    const int32_t gParity = 1 - (((idx - NW) * V) & 1);
    const W32Ptr g0 = u.V(256 + 16 + gParity);

    W32RawEnterWave16();
    W32Shl32(off0.V(0 * V), hiWord, 2U, limbReps);
    W32Shr32(off0.V(1 * V), hiWord, 6U, limbReps);
    W32Shr32(off0.V(2 * V), hiWord, 14U, limbReps);
    W32Shr32(off0.V(3 * V), hiWord, 22U, limbReps);
    PipeBarrier<PIPE_V>();
    W32And16BcastZeroCflt(off1, off0, u.V(243), u.V(243), static_cast<uint8_t>(4 * V));
    PipeBarrier<PIPE_V>();

#pragma unroll 1
    for (int32_t bIdx = 0; bIdx < 4; ++bIdx) {
        const W32Ptr offB = off1.V(bIdx * V);
#pragma unroll 1
        for (int32_t outW = 0; outW < NW; ++outW) {
            W32GatherU32(g0.V(outW * V), lut32.B((bIdx * NW + outW) * 1024), offB, limbReps);
        }
        W32RawEnterWave16();
        PipeBarrier<PIPE_V>();
        W32Or16(tOr0, u.V((idx - NW) * V), g0, allReps);
        W32And16(tAnd0, u.V((idx - NW) * V), g0, allReps);
        PipeBarrier<PIPE_V>();
        W32Sub16(u.V((idx - NW) * V), tOr0, tAnd0, allReps);
        PipeBarrier<PIPE_V>();
    }
}

template <int32_t NW, int32_t MODE>
static __aicore__ __attribute__((always_inline)) inline void W32ReduceDenseStep32(W32Ptr u)
{
    using Cfg = Wide32Cfg<NW, MODE>;
    const W32Ptr lut32 = u.V(112);
    W32BuildDenseLut32<NW, Cfg::USE_V4>(u, lut32);
#pragma unroll 1
    for (int32_t idx = 2 * NW - 1; idx >= NW; --idx) {
        W32ApplyDenseWord32<NW, Cfg::V>(u, lut32, idx);
    }
}

} // namespace NsGf2Poly

#endif
