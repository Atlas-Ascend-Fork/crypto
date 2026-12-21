/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_GF2_POLY_WIDE32_COMBINE_HPP
#define CANN_CRYPTO_GF2_POLY_WIDE32_COMBINE_HPP

#include "gf2_poly_wide32_setup.hpp"
#include "gf2_poly_wide32_clmul.hpp"
#include "gf2_poly_wide32_reduce.hpp"

namespace NsGf2Poly {

// Fused 128-bit and 256-bit Karatsuba interpolation/combine waves with overlapped top-word pre-folding.
template <int32_t C_BASE_VEC>
static __aicore__ __attribute__((always_inline)) inline void W32InterpWave1Group(
    W32Ptr u, int32_t v, uint8_t r1, int32_t zLoBase, int32_t g)
{
    const int32_t lo1 = zLoBase + (3 * g + 1) * v;
    const int32_t dlo = (g == 0) ? 256 : ((g == 1) ? (256 + 4 * v + 1) : (256 + 8 * v + 1));
    const int32_t hiG = C_BASE_VEC + 3 * g * v;
    const int32_t lo2V = C_BASE_VEC + (9 + g) * v + ((g == 2) ? 1 : 0);
    const int32_t c = 16 * g * v;
    W32Or16(u.V(c + 0 * v), u.V(hiG + 0 * v), u.V(lo1), r1);
    W32And16(u.V(c + 1 * v), u.V(hiG + 0 * v), u.V(lo1), r1);
    W32Or16(u.V(c + 2 * v), u.V(lo2V), u.V(dlo), r1);
    W32And16(u.V(c + 3 * v), u.V(lo2V), u.V(dlo), r1);
    W32Or16(u.V(c + 4 * v), u.V(hiG + 2 * v), u.V(hiG + 1 * v), r1);
    W32And16(u.V(c + 5 * v), u.V(hiG + 2 * v), u.V(hiG + 1 * v), r1);
}

template <int32_t C_BASE_VEC>
static __aicore__ __attribute__((always_inline)) inline void W32InterpWave2Group(
    W32Ptr u, int32_t v, uint8_t r1, int32_t g)
{
    const int32_t c = 16 * g * v;
    const int32_t tS = C_BASE_VEC + (13 + 2 * g) * v;
    const int32_t tX = 256 + 126 + 4 * g * v;
    const int32_t tY = 256 + 126 + (4 * g + 2) * v;
    W32Sub16(u.V(tS), u.V(c + 0 * v), u.V(c + 1 * v), r1);
    W32Sub16(u.V(tX), u.V(c + 2 * v), u.V(c + 3 * v), r1);
    W32Sub16(u.V(tY), u.V(c + 4 * v), u.V(c + 5 * v), r1);
}

template <int32_t C_BASE_VEC>
static __aicore__ __attribute__((always_inline)) inline void W32InterpWave3XorGroup(
    W32Ptr u, int32_t v, uint8_t r1, int32_t g)
{
    const int32_t c = 16 * g * v;
    const int32_t tS = C_BASE_VEC + (13 + 2 * g) * v;
    const int32_t tX = 256 + 126 + 4 * g * v;
    const int32_t tY = 256 + 126 + (4 * g + 2) * v;
    W32Or16(u.V(c + 0 * v), u.V(tS), u.V(tX), r1);
    W32And16(u.V(c + 1 * v), u.V(tS), u.V(tX), r1);
    W32Or16(u.V(c + 2 * v), u.V(tS), u.V(tY), r1);
    W32And16(u.V(c + 3 * v), u.V(tS), u.V(tY), r1);
}

template <int32_t C_BASE_VEC>
static __aicore__ __attribute__((always_inline)) inline void W32InterpWave3CopyGroup(
    W32Ptr u, int32_t v, uint8_t r1, int32_t g)
{
    const int32_t hiG = C_BASE_VEC + 3 * g * v;
    const int32_t dhi = (g == 0) ? (256 + 2 * v) : ((g == 1) ? (256 + 6 * v + 1) : (256 + 10 * v + 2));
    W32Copy16(u.V(dhi + v), u.V(hiG + 1 * v), r1);
}

static __aicore__ __attribute__((always_inline)) inline void W32InterpWave4Group(
    W32Ptr u, int32_t v, uint8_t r1, int32_t g)
{
    const int32_t c = 16 * g * v;
    const int32_t dlo = (g == 0) ? 256 : ((g == 1) ? (256 + 4 * v + 1) : (256 + 8 * v + 1));
    const int32_t dhi = (g == 0) ? (256 + 2 * v) : ((g == 1) ? (256 + 6 * v + 1) : (256 + 10 * v + 2));
    W32Sub16(u.V(dlo + v), u.V(c + 0 * v), u.V(c + 1 * v), r1);
    W32Sub16(u.V(dhi), u.V(c + 2 * v), u.V(c + 3 * v), r1);
}

template <int32_t NW, int32_t MODE>
static __aicore__ __attribute__((always_inline)) inline void W32InterpWaves1To2(
    W32Ptr u, int32_t v, uint8_t r1, int32_t redKind, const uint32_t (&pentaExps)[3])
{
    constexpr int32_t cBase = Wide32Cfg<NW, MODE>::C_BASE_VEC;
    const int32_t zLoBase = 256 + 72 * v;

    if constexpr (NW == 4 && MODE == OP_MODE_MUL) {
#pragma unroll 1
        for (int32_t g = 0; g < 3; ++g) {
            W32InterpWave1Group<cBase>(u, v, r1, zLoBase, g);
        }
    } else {
#pragma unroll
        for (int32_t g = 0; g < 3; ++g) {
            W32InterpWave1Group<cBase>(u, v, r1, zLoBase, g);
        }
    }
    if constexpr (NW == 4) {
        W32PreFoldHtopW1<NW, MODE>(u, redKind, pentaExps);
    }
    PipeBarrier<PIPE_V>();

    if constexpr (NW == 4) {
        W32PreFoldHtopW2<MODE>(u, redKind);
    }
    if constexpr (NW == 4 && MODE == OP_MODE_MUL) {
#pragma unroll 1
        for (int32_t g = 0; g < 3; ++g) {
            W32InterpWave2Group<cBase>(u, v, r1, g);
        }
    } else {
#pragma unroll
        for (int32_t g = 0; g < 3; ++g) {
            W32InterpWave2Group<cBase>(u, v, r1, g);
        }
    }
    PipeBarrier<PIPE_V>();
}

template <int32_t NW, int32_t MODE>
static __aicore__ __attribute__((always_inline)) inline void W32InterpWaves3To4(
    W32Ptr u, int32_t v, uint8_t r1, int32_t redKind)
{
    constexpr int32_t cBase = Wide32Cfg<NW, MODE>::C_BASE_VEC;

    if constexpr (NW == 4 && MODE == OP_MODE_MUL) {
#pragma unroll 1
        for (int32_t g = 0; g < 3; ++g) {
            W32InterpWave3XorGroup<cBase>(u, v, r1, g);
            W32InterpWave3CopyGroup<cBase>(u, v, r1, g);
        }
    } else {
#pragma unroll
        for (int32_t g = 0; g < 3; ++g) {
            W32InterpWave3XorGroup<cBase>(u, v, r1, g);
        }
#pragma unroll
        for (int32_t g = 0; g < 3; ++g) {
            W32InterpWave3CopyGroup<cBase>(u, v, r1, g);
        }
    }
    if constexpr (NW == 4) {
        W32PreFoldHtopW3<MODE>(u, redKind);
    }
    PipeBarrier<PIPE_V>();

    if constexpr (NW == 4) {
        W32PreFoldHtopW4<MODE>(u, redKind);
    }
    if constexpr (NW == 4 && MODE == OP_MODE_MUL) {
#pragma unroll 1
        for (int32_t g = 0; g < 3; ++g) {
            W32InterpWave4Group(u, v, r1, g);
        }
    } else {
#pragma unroll
        for (int32_t g = 0; g < 3; ++g) {
            W32InterpWave4Group(u, v, r1, g);
        }
    }
    PipeBarrier<PIPE_V>();
}

template <int32_t MODE>
static __aicore__ __attribute__((always_inline)) inline void W32InterpWaves5To8Nw4(
    W32Ptr u, int32_t v, uint8_t r2, int32_t redKind, const uint32_t (&pentaExps)[3])
{
    W32Or16(u.V(512), u.V(256 + 2 * v), u.V(256 + 4 * v + 1), r2);
    W32And16(u.V(519), u.V(256 + 2 * v), u.V(256 + 4 * v + 1), r2);
    W32Copy16(u.V(0 * v), u.V(256), r2);
    W32Copy16(u.V(6 * v), u.V(256 + 6 * v + 1), r2);
    W32Or16(u.V(12 * v + 2), u.V(256 + 8 * v + 1), u.V(256), r2);
    W32And16(u.V(14 * v + 3), u.V(256 + 8 * v + 1), u.V(256), r2);
    W32Or16(u.V(16 * v + 4), u.V(256 + 10 * v + 2), u.V(256 + 6 * v + 1), r2);
    W32And16(u.V(18 * v + 5), u.V(256 + 10 * v + 2), u.V(256 + 6 * v + 1), r2);
    W32PreFoldHtopW5<MODE>(u, redKind);
    PipeBarrier<PIPE_V>();

    const int32_t tS128 = 67;
    const int32_t tX128 = 256 + 12 * v + 2;
    const int32_t tY128 = 256 + 16 * v + 4;
    W32PreFoldHtopW6<MODE>(u, redKind, pentaExps);
    W32Sub16(u.V(tS128), u.V(512), u.V(519), r2);
    W32Sub16(u.V(tX128), u.V(12 * v + 2), u.V(14 * v + 3), r2);
    W32Sub16(u.V(tY128), u.V(16 * v + 4), u.V(18 * v + 5), r2);
    PipeBarrier<PIPE_V>();

    W32PreFoldHtopW7<MODE>(u, redKind);
    W32Or16(u.V(520), u.V(tS128), u.V(tX128), r2);
    W32And16(u.V(527), u.V(tS128), u.V(tX128), r2);
    W32Or16(u.V(534), u.V(tS128), u.V(tY128), r2);
    W32And16(u.V(541), u.V(tS128), u.V(tY128), r2);
    PipeBarrier<PIPE_V>();

    W32PreFoldHtopW8<MODE>(u, redKind);
    W32Sub16(u.V(2 * v), u.V(520), u.V(527), r2);
    W32Sub16(u.V(4 * v), u.V(534), u.V(541), r2);
    PipeBarrier<PIPE_V>();
}

static __aicore__ __attribute__((always_inline)) inline void W32InterpWave5Nw8Phase0(W32Ptr u)
{
    W32Or16(u.V(320 + 0), u.V(515), u.V(518), 3U);
    W32And16(u.V(320 + 9), u.V(515), u.V(518), 3U);
    W32Or16(u.V(320 + 3), u.V(512), u.V(521), 3U);
    W32And16(u.V(320 + 12), u.V(512), u.V(521), 3U);
    W32Or16(u.V(320 + 18), u.V(524), u.V(533), 3U);
    W32And16(u.V(320 + 27), u.V(524), u.V(533), 3U);
    W32Or16(u.V(320 + 21), u.V(527), u.V(530), 3U);
    W32And16(u.V(320 + 30), u.V(527), u.V(530), 3U);
    W32Or16(u.V(320 + 36), u.V(515), u.V(512), 3U);
    W32And16(u.V(320 + 39), u.V(515), u.V(512), 3U);
    W32Or16(u.V(320 + 42), u.V(518), u.V(521), 3U);
    W32And16(u.V(320 + 45), u.V(518), u.V(521), 3U);
    W32Or16(u.V(320 + 48), u.V(524), u.V(527), 3U);
    W32And16(u.V(320 + 51), u.V(524), u.V(527), 3U);
    W32Or16(u.V(320 + 54), u.V(533), u.V(530), 3U);
    W32And16(u.V(320 + 57), u.V(533), u.V(530), 3U);

    W32Copy16(u.V(0), u.V(515), 3U);
    W32Copy16(u.V(3), u.V(512), 3U);
    W32Copy16(u.V(9), u.V(518), 6U);
    W32Copy16(u.V(27), u.V(524), 6U);
    W32Copy16(u.V(36), u.V(533), 3U);
    W32Copy16(u.V(39), u.V(530), 3U);
}

static __aicore__ __attribute__((always_inline)) inline void W32InterpWave5Nw8Phase1Pre(W32Ptr u)
{
    W32Or16(u.V(320 + 0), u.V(536), u.V(543), 6U);
    W32And16(u.V(320 + 9), u.V(536), u.V(543), 6U);
    W32Or16(u.V(320 + 36), u.V(536), u.V(539), 3U);
    W32And16(u.V(320 + 39), u.V(536), u.V(539), 3U);
    W32Or16(u.V(320 + 42), u.V(543), u.V(546), 3U);
    W32And16(u.V(320 + 45), u.V(543), u.V(546), 3U);
    W32Copy16(u.V(0), u.V(536), 6U);
    W32Copy16(u.V(9), u.V(543), 6U);
}

static __aicore__ __attribute__((always_inline)) inline void W32InterpWave5Nw8Phase1Post(W32Ptr u)
{
    W32Copy16(u.V(27), u.V(499), 6U);
    W32Copy16(u.V(36), u.V(506), 6U);
    W32Copy16(u.V(170), u.V(256), 6U);
    W32Or16(u.V(558), u.V(499), u.V(506), 6U);
    W32And16(u.V(565), u.V(499), u.V(506), 6U);
    W32Or16(u.V(572), u.V(499), u.V(502), 3U);
    W32And16(u.V(575), u.V(499), u.V(502), 3U);
    W32Or16(u.V(578), u.V(506), u.V(509), 3U);
    W32And16(u.V(581), u.V(506), u.V(509), 3U);
}

template <int32_t NW, int32_t MODE>
static __aicore__ __attribute__((always_inline)) inline void W32InterpWave5Nw8(
    W32Ptr u, int32_t phase, int32_t redKind, const uint32_t (&pentaExps)[3])
{
    if (phase == 0) {
        W32InterpWave5Nw8Phase0(u);
    } else if (phase == 1) {
        W32InterpWave5Nw8Phase1Pre(u);
    }

    W32Or16(u.V(128), u.V(262), u.V(269), 6U);
    W32And16(u.V(135), u.V(262), u.V(269), 6U);
    W32Or16(u.V(142), u.V(281), u.V(256), 6U);
    W32And16(u.V(149), u.V(281), u.V(256), 6U);
    W32Or16(u.V(156), u.V(288), u.V(275), 6U);
    W32And16(u.V(163), u.V(288), u.V(275), 6U);

    if (phase == 1) {
        W32InterpWave5Nw8Phase1Post(u);
    } else if (phase == 2) {
        W32Copy16(u.V(99), u.V(256), 6U);
        W32Copy16(u.V(117), u.V(275), 6U);
        W32PreFoldHtopW1<NW, MODE>(u, redKind, pentaExps);
    }
    PipeBarrier<PIPE_V>();
}

template <int32_t NW, int32_t MODE>
static __aicore__ __attribute__((always_inline)) inline void W32InterpWave6Nw8(W32Ptr u, int32_t phase, int32_t redKind)
{
    constexpr int32_t tS128 = Wide32Cfg<NW, MODE>::C_BASE_VEC + 1;
    constexpr int32_t tX128 = 584;
    constexpr int32_t tY128 = 590;

    if (phase == 2) {
        W32PreFoldHtopW2<MODE>(u, redKind);
    }
    W32Sub16(u.V(tS128), u.V(128), u.V(135), 6U);
    W32Sub16(u.V(tX128), u.V(142), u.V(149), 6U);
    W32Sub16(u.V(tY128), u.V(156), u.V(163), 6U);
    if (phase == 0) {
        W32Sub16(u.V(6), u.V(320 + 36), u.V(320 + 39), 3U);
        W32Sub16(u.V(15), u.V(320 + 42), u.V(320 + 45), 3U);
        W32Sub16(u.V(18), u.V(320 + 0), u.V(320 + 9), 6U);
        W32Sub16(u.V(33), u.V(320 + 48), u.V(320 + 51), 3U);
        W32Sub16(u.V(42), u.V(320 + 54), u.V(320 + 57), 3U);
        W32Sub16(u.V(45), u.V(320 + 18), u.V(320 + 27), 6U);
    } else if (phase == 1) {
        W32Sub16(u.V(6), u.V(320 + 36), u.V(320 + 39), 3U);
        W32Sub16(u.V(15), u.V(320 + 42), u.V(320 + 45), 3U);
        W32Sub16(u.V(18), u.V(320 + 0), u.V(320 + 9), 6U);
        W32Sub16(u.V(33), u.V(572), u.V(575), 3U);
        W32Sub16(u.V(42), u.V(578), u.V(581), 3U);
        W32Sub16(u.V(45), u.V(558), u.V(565), 6U);
    }
    PipeBarrier<PIPE_V>();
}

template <int32_t NW, int32_t MODE>
static __aicore__ __attribute__((always_inline)) inline void W32InterpWaves7To8Nw8(
    W32Ptr u, int32_t phase, int32_t redKind)
{
    constexpr int32_t tS128 = Wide32Cfg<NW, MODE>::C_BASE_VEC + 1;
    constexpr int32_t tX128 = 584;
    constexpr int32_t tY128 = 590;

    if (phase < 2) {
        W32Or16(u.V(320 + 0), u.V(18), u.V(21), 3U);
        W32And16(u.V(320 + 3), u.V(18), u.V(21), 3U);
        W32Or16(u.V(320 + 6), u.V(45), u.V(48), 3U);
        W32And16(u.V(320 + 9), u.V(45), u.V(48), 3U);
        W32Or16(u.V(66), u.V(tS128), u.V(tX128), 6U);
        W32And16(u.V(73), u.V(tS128), u.V(tX128), 6U);
        W32Or16(u.V(80), u.V(tS128), u.V(tY128), 6U);
        W32And16(u.V(87), u.V(tS128), u.V(tY128), 6U);
    } else {
        W32Or16(u.V(320), u.V(tS128), u.V(tX128), 6U);
        W32And16(u.V(327), u.V(tS128), u.V(tX128), 6U);
        W32Or16(u.V(334), u.V(tS128), u.V(tY128), 6U);
        W32And16(u.V(341), u.V(tS128), u.V(tY128), 6U);
        W32PreFoldHtopW3<MODE>(u, redKind);
    }
    PipeBarrier<PIPE_V>();

    if (phase == 2) {
        W32PreFoldHtopW4<MODE>(u, redKind);
        W32Sub16(u.V(105), u.V(320), u.V(327), 6U);
        W32Sub16(u.V(111), u.V(334), u.V(341), 6U);
    } else if (phase == 0) {
        W32Copy16(u.V(512), u.V(256), 6U);
        W32Copy16(u.V(530), u.V(275), 6U);
        W32Sub16(u.V(518), u.V(66), u.V(73), 6U);
        W32Sub16(u.V(524), u.V(80), u.V(87), 6U);
        W32Sub16(u.V(24), u.V(320 + 0), u.V(320 + 3), 3U);
        W32Sub16(u.V(51), u.V(320 + 6), u.V(320 + 9), 3U);
    } else {
        W32Copy16(u.V(542), u.V(275), 6U);
        W32Sub16(u.V(536), u.V(80), u.V(87), 6U);
        W32Sub16(u.V(24), u.V(320 + 0), u.V(320 + 3), 3U);
        W32Sub16(u.V(51), u.V(320 + 6), u.V(320 + 9), 3U);
        W32Copy16(u.V(499), u.V(170), 6U);
        W32Sub16(u.V(505), u.V(66), u.V(73), 6U);
    }
    PipeBarrier<PIPE_V>();
}

template <int32_t NW, int32_t MODE>
static __aicore__ __attribute__((always_inline)) inline void W32InterpCombine128Fused(
    W32Ptr u, int32_t vIn, int32_t phase, int32_t redKind, const uint32_t (&pentaExps)[3])
{
    const int32_t v = (NW == 4 && MODE == OP_MODE_MUL) ? vIn : 3;
    const uint8_t r1 = static_cast<uint8_t>(v);
    const uint8_t r2 = static_cast<uint8_t>(2 * v);

    W32InterpWaves1To2<NW, MODE>(u, v, r1, redKind, pentaExps);
    W32InterpWaves3To4<NW, MODE>(u, v, r1, redKind);
    if constexpr (NW == 4) {
        (void)phase;
        W32InterpWaves5To8Nw4<MODE>(u, v, r2, redKind, pentaExps);
    } else {
        W32InterpWave5Nw8<NW, MODE>(u, phase, redKind, pentaExps);
        W32InterpWave6Nw8<NW, MODE>(u, phase, redKind);
        W32InterpWaves7To8Nw8<NW, MODE>(u, phase, redKind);
    }
}

template <int32_t MODE>
static __aicore__ __attribute__((always_inline)) inline void W32Karatsuba256CombineFinal(
    W32Ptr u, int32_t redKind, const uint32_t (&pentaExps)[3])
{
    constexpr uint8_t r4 = 12U;

    W32Or16(u.V(256), u.V(99), u.V(512), r4);
    W32And16(u.V(269), u.V(99), u.V(512), r4);
    W32Or16(u.V(282), u.V(111), u.V(536), r4);
    W32And16(u.V(295), u.V(111), u.V(536), r4);
    W32Copy16(u.V(0), u.V(512), r4);
    W32Copy16(u.V(36), u.V(536), r4);
    W32Or16(u.V(60), u.V(524), u.V(499), r4);
    W32And16(u.V(73), u.V(524), u.V(499), r4);
    W32PreFoldHtopW5<MODE>(u, redKind);
    PipeBarrier<PIPE_V>();

    W32PreFoldHtopW6<MODE>(u, redKind, pentaExps);
    W32Sub16(u.V(549), u.V(60), u.V(73), r4);
    W32Sub16(u.V(86), u.V(256), u.V(269), r4);
    W32Sub16(u.V(98), u.V(282), u.V(295), r4);
    PipeBarrier<PIPE_V>();

    W32Or16(u.V(256), u.V(86), u.V(549), r4);
    W32And16(u.V(269), u.V(86), u.V(549), r4);
    W32Or16(u.V(282), u.V(98), u.V(549), r4);
    W32And16(u.V(295), u.V(98), u.V(549), r4);
    W32PreFoldHtopW7<MODE>(u, redKind);
    PipeBarrier<PIPE_V>();

    W32PreFoldHtopW8<MODE>(u, redKind);
    W32Sub16(u.V(12), u.V(256), u.V(269), r4);
    W32Sub16(u.V(24), u.V(282), u.V(295), r4);
    PipeBarrier<PIPE_V>();
}

template <int32_t NW, int32_t MODE>
static __aicore__ __attribute__((always_inline)) inline void W32Karatsuba256AfterFirstEval(
    W32Ptr u, int32_t redKind, const uint32_t (&pentaExps)[3], W32Ptr inA, W32Ptr inB, __gm__ uint8_t* aGm,
    __gm__ uint8_t* bGm, int64_t nextOff, int32_t nextRows, bool aligned32)
{
#pragma unroll 1
    for (int32_t p = 0; p < 3; ++p) {
        W32Clmul32Ultra19<NW, MODE>(u, 3);
        if (p == 2 && nextRows > 0) {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            W32IssueCopyIn<NW>(inA, inB, aGm, bGm, nextOff, nextRows, aligned32);
        }
        W32InterpCombine128Fused<NW, MODE>(u, 3, p, redKind, pentaExps);
    }
    W32Karatsuba256CombineFinal<MODE>(u, redKind, pentaExps);
}

} // namespace NsGf2Poly

#endif
