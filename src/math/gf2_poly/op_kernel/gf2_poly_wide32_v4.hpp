/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_GF2_POLY_WIDE32_V4_HPP
#define CANN_CRYPTO_GF2_POLY_WIDE32_V4_HPP

#include "gf2_poly_wide32_ops.hpp"

namespace NsGf2Poly {

// Zero-conflict V=4/2 (256/128-row) evaluation, 19-slot 32-bit CLMUL, and fused 128-bit interpolation for m=128.
static __aicore__ __attribute__((always_inline)) inline void W32EvalFirstPassV4Wave1(W32Ptr u, int32_t v, uint8_t r1)
{
    W32RawEnterWave16();
    W32Or16(u.V(512), u.V(0), u.V(261), r1);
    W32And16(u.V(517), u.V(0), u.V(261), r1);
    W32Or16(u.V(524), u.V(0), u.V(269), r1);
    W32And16(u.V(529), u.V(0), u.V(269), r1);
    W32Or16(u.V(536), u.V(4 * v), u.V(269), r1);
    W32And16(u.V(541), u.V(4 * v), u.V(269), r1);
    W32Or16(u.V(548), u.V(4 * v), u.V(261), r1);
    W32And16(u.V(553), u.V(4 * v), u.V(261), r1);
    W32Or16(u.V(560), u.V(37), u.V(280), r1);
    W32And16(u.V(565), u.V(37), u.V(280), r1);
    W32Or16(u.V(572), u.V(37), u.V(288), r1);
    W32And16(u.V(577), u.V(37), u.V(288), r1);
    W32Or16(u.V(584), u.V(37 + 4 * v), u.V(288), r1);
    W32And16(u.V(589), u.V(37 + 4 * v), u.V(288), r1);
    W32Or16(u.V(596), u.V(37 + 4 * v), u.V(280), r1);
    W32And16(u.V(601), u.V(37 + 4 * v), u.V(280), r1);
    PipeBarrier<PIPE_V>();
}

static __aicore__ __attribute__((always_inline)) inline void W32EvalFirstPassV4(W32Ptr u, int32_t v)
{
    const uint8_t r1 = static_cast<uint8_t>(v);
    W32EvalFirstPassV4Wave1(u, v, r1);

    W32Copy16(u.V(1 * v), u.V(261), r1);
    W32Copy16(u.V(3 * v), u.V(269), r1);
    W32Copy16(u.V(37 + 1 * v), u.V(280), r1);
    W32Copy16(u.V(37 + 3 * v), u.V(288), r1);
    W32Sub16(u.V(2 * v), u.V(512), u.V(517), r1);
    W32Sub16(u.V(6 * v), u.V(524), u.V(529), r1);
    W32Sub16(u.V(5 * v), u.V(536), u.V(541), r1);
    W32Sub16(u.V(7 * v), u.V(548), u.V(553), r1);
    W32Sub16(u.V(37 + 2 * v), u.V(560), u.V(565), r1);
    W32Sub16(u.V(37 + 6 * v), u.V(572), u.V(577), r1);
    W32Sub16(u.V(37 + 5 * v), u.V(584), u.V(589), r1);
    W32Sub16(u.V(37 + 7 * v), u.V(596), u.V(601), r1);
    W32Sub16(u.V(297), u.V(548), u.V(553), r1);
    W32Sub16(u.V(304), u.V(596), u.V(601), r1);
    PipeBarrier<PIPE_V>();

    W32Or16(u.V(512), u.V(6 * v), u.V(297), r1);
    W32And16(u.V(517), u.V(6 * v), u.V(297), r1);
    W32Or16(u.V(524), u.V(37 + 6 * v), u.V(304), r1);
    W32And16(u.V(529), u.V(37 + 6 * v), u.V(304), r1);
    PipeBarrier<PIPE_V>();

    W32Sub16(u.V(8 * v), u.V(512), u.V(517), r1);
    W32Sub16(u.V(37 + 8 * v), u.V(524), u.V(529), r1);
    PipeBarrier<PIPE_V>();
}

static __aicore__ __attribute__((always_inline)) inline void W32Clmul32V4Waves1To4(W32Ptr u, uint8_t reps)
{
    W32RawEnterWave16();
    MaskDual<true, 5, false>(u.V(257), u.V(37), u, reps);
    MaskDual<false, 5, false>(u.V(330), u.V(0), u, reps);
    MaskDual<true, 4, false>(u.V(403), u.V(37), u, reps);
    MaskDual<false, 4, false>(u.V(366), u.V(0), u, reps);
    MaskDual<true, 3, false>(u.V(293), u.V(37), u, reps);
    MaskDual<false, 3, false>(u.V(476), u.V(0), u, reps);
    W32Shr32(u.V(512), u.V(37), 16U, reps);
    W32Shr32(u.V(549), u.V(0), 16U, reps);
    PipeBarrier<PIPE_V>();

    W32Mul32(u.V(147), u.V(366), u.V(403), reps);
    W32Mul32(u.V(660), u.V(476), u.V(257), reps);
    W32Mul32(u.V(220), u.V(366), u.V(293), reps);
    W32Mul32(u.V(74), u.V(330), u.V(257), reps);
    W32Mul32(u.V(586), u.V(330), u.V(403), reps);
    W32Mul32(u.V(110), u.V(476), u.V(403), reps);
    W32Mul32(u.V(623), u.V(366), u.V(257), reps);
    W32Mul32(u.V(183), u.V(476), u.V(293), reps);
    W32And16(u.V(439), u.V(37), u.V(512), reps);
    PipeBarrier<PIPE_V>();

    MaskDual<true, 0, false>(u.V(366), u.V(623), u, reps);
    MaskDual<false, 1, false>(u.V(476), u.V(74), u, reps);
    MaskDual<false, 1, false>(u.V(403), u.V(110), u, reps);
    MaskDual<true, 0, false>(u.V(257), u.V(183), u, reps);
    PipeBarrier<PIPE_V>();

    MaskDual<false, 2, false>(u.V(74), u.V(660), u, reps);
    W32Mul32(u.V(110), u.V(330), u.V(293), reps);
    W32Add32(u.V(623), u.V(257), u.V(366), reps);
    W32Add32(u.V(183), u.V(403), u.V(476), reps);
    PipeBarrier<PIPE_V>();
}

static __aicore__ __attribute__((always_inline)) inline void W32Clmul32V4Waves5To8(W32Ptr u, uint8_t reps)
{
    MaskDual<false, 2, false>(u.V(257), u.V(110), u, reps);
    W32Add32(u.V(293), u.V(183), u.V(220), reps);
    W32Add32(u.V(330), u.V(623), u.V(586), reps);
    W32Or16(u.V(476), u.V(37), u.V(512), reps);
    W32And16(u.V(366), u.V(0), u.V(549), reps);
    W32Or16(u.V(403), u.V(0), u.V(549), reps);
    PipeBarrier<PIPE_V>();

    W32Add32(u.V(586), u.V(74), u.V(257), reps);
    W32Sub16(u.V(37), u.V(476), u.V(439), reps);
    MaskDual<false, 3, false>(u.V(220), u.V(512), u, reps);
    MaskDual<true, 1, false>(u.V(183), u.V(293), u, reps);
    MaskDual<false, 0, false>(u.V(110), u.V(330), u, reps);
    W32Sub16(u.V(0), u.V(403), u.V(366), reps);
    PipeBarrier<PIPE_V>();

    MaskDual<false, 5, false>(u.V(476), u.V(512), u, reps);
    MaskDual<true, 5, false>(u.V(257), u.V(549), u, reps);
    MaskDual<false, 4, false>(u.V(330), u.V(512), u, reps);
    MaskDual<true, 4, false>(u.V(439), u.V(549), u, reps);
    MaskDual<true, 3, false>(u.V(293), u.V(549), u, reps);
    W32Or16(u.V(403), u.V(110), u.V(183), reps);
    W32Add32(u.V(366), u.V(586), u.V(147), reps);
    PipeBarrier<PIPE_V>();

    W32Mul32(u.V(512), u.V(257), u.V(220), reps);
    W32Mul32(u.V(74), u.V(257), u.V(476), reps);
    W32Mul32(u.V(623), u.V(439), u.V(330), reps);
    W32Mul32(u.V(147), u.V(293), u.V(330), reps);
    W32Mul32(u.V(183), u.V(257), u.V(330), reps);
    W32Mul32(u.V(549), u.V(293), u.V(476), reps);
    W32Mul32(u.V(660), u.V(439), u.V(220), reps);
    W32Mul32(u.V(586), u.V(293), u.V(220), reps);
    W32Mul32(u.V(110), u.V(439), u.V(476), reps);
    PipeBarrier<PIPE_V>();
}

static __aicore__ __attribute__((always_inline)) inline void W32Clmul32V4Waves9To12(W32Ptr u, uint8_t reps)
{
    MaskDual<false, 2, false>(u.V(220), u.V(366), u, reps);
    MaskDual<false, 2, false>(u.V(439), u.V(512), u, reps);
    MaskDual<false, 1, false>(u.V(330), u.V(74), u, reps);
    MaskDual<true, 1, false>(u.V(257), u.V(147), u, reps);
    MaskDual<false, 0, false>(u.V(293), u.V(110), u, reps);
    MaskDual<false, 0, false>(u.V(476), u.V(586), u, reps);
    PipeBarrier<PIPE_V>();

    MaskDual<true, 5, false>(u.V(366), u.V(37), u, reps);
    MaskDual<true, 2, false>(u.V(110), u.V(549), u, reps);
    W32Add32(u.V(147), u.V(257), u.V(330), reps);
    W32Add32(u.V(74), u.V(476), u.V(293), reps);
    PipeBarrier<PIPE_V>();

    MaskDual<true, 4, false>(u.V(476), u.V(37), u, reps);
    MaskDual<false, 4, false>(u.V(293), u.V(0), u, reps);
    MaskDual<true, 3, false>(u.V(330), u.V(37), u, reps);
    W32Add32(u.V(257), u.V(147), u.V(660), reps);
    W32Add32(u.V(512), u.V(74), u.V(183), reps);
    W32Add32(u.V(586), u.V(110), u.V(439), reps);
    W32Or16(u.V(549), u.V(403), u.V(220), reps);
    PipeBarrier<PIPE_V>();

    MaskDual<false, 5, false>(u.V(439), u.V(0), u, reps);
    MaskDual<false, 3, false>(u.V(403), u.V(0), u, reps);
    W32Add32(u.V(183), u.V(586), u.V(623), reps);
    W32Mul32(u.V(37), u.V(293), u.V(476), reps);
    W32Mul32(u.V(220), u.V(293), u.V(330), reps);
    W32Mul32(u.V(110), u.V(293), u.V(366), reps);
    MaskDual<true, 1, false>(u.V(147), u.V(257), u, reps);
    MaskDual<false, 0, false>(u.V(74), u.V(512), u, reps);
    PipeBarrier<PIPE_V>();
}

static __aicore__ __attribute__((always_inline)) inline void W32Clmul32V4Waves13To17(W32Ptr u, uint8_t reps)
{
    W32Mul32(u.V(623), u.V(439), u.V(330), reps);
    W32Mul32(u.V(0), u.V(403), u.V(366), reps);
    W32Mul32(u.V(512), u.V(439), u.V(366), reps);
    W32Mul32(u.V(586), u.V(403), u.V(476), reps);
    W32Mul32(u.V(660), u.V(403), u.V(330), reps);
    W32Or16(u.V(257), u.V(74), u.V(147), reps);
    MaskDual<false, 0, false>(u.V(293), u.V(110), u, reps);
    PipeBarrier<PIPE_V>();

    MaskDual<false, 2, false>(u.V(403), u.V(0), u, reps);
    MaskDual<true, 2, false>(u.V(110), u.V(623), u, reps);
    MaskDual<false, 1, false>(u.V(147), u.V(512), u, reps);
    MaskDual<false, 0, false>(u.V(366), u.V(660), u, reps);
    MaskDual<true, 2, false>(u.V(330), u.V(183), u, reps);
    MaskDual<false, 1, false>(u.V(74), u.V(586), u, reps);
    PipeBarrier<PIPE_V>();

    W32Add32(u.V(586), u.V(403), u.V(110), reps);
    W32Add32(u.V(623), u.V(74), u.V(147), reps);
    W32Add32(u.V(0), u.V(366), u.V(293), reps);
    W32Or16(u.V(512), u.V(257), u.V(330), reps);
    W32Mul32(u.V(183), u.V(439), u.V(476), reps);
    PipeBarrier<PIPE_V>();

    W32And16(u.V(366), u.V(549), u.V(512), reps);
    W32Or16(u.V(257), u.V(549), u.V(512), reps);
    W32Add32(u.V(293), u.V(586), u.V(37), reps);
    W32Add32(u.V(330), u.V(623), u.V(220), reps);
    W32Add32(u.V(403), u.V(0), u.V(183), reps);
    PipeBarrier<PIPE_V>();

    W32Sub16(u.V(74), u.V(257), u.V(366), reps);
    MaskDual<true, 2, false>(u.V(110), u.V(293), u, reps);
    MaskDual<false, 1, false>(u.V(37), u.V(330), u, reps);
    MaskDual<true, 0, false>(u.V(0), u.V(403), u, reps);
    PipeBarrier<PIPE_V>();
}

static __aicore__ __attribute__((always_inline)) inline void W32Clmul32V4Waves18To24(
    W32Ptr u, int32_t v, uint8_t reps, uint8_t r1)
{
    W32Or16(u.V(257), u.V(0), u.V(37), reps);
    PipeBarrier<PIPE_V>();

    W32Or16(u.V(623), u.V(257), u.V(110), reps);
    PipeBarrier<PIPE_V>();

    W32And16(u.V(330), u.V(74), u.V(623), reps);
    W32Or16(u.V(257), u.V(74), u.V(623), reps);
    PipeBarrier<PIPE_V>();

    W32Sub16(u.V(0), u.V(257), u.V(330), reps);
    PipeBarrier<PIPE_V>();

    W32Shr32(u.V(623), u.V(0), 16U, reps);
    W32Shl32(u.V(586), u.V(0), 16U, reps);
    PipeBarrier<PIPE_V>();

    W32And16(u.V(37), u.V(512), u.V(623), reps);
    W32Or16(u.V(74), u.V(512), u.V(623), reps);
    W32And16(u.V(147), u.V(549), u.V(586), reps);
    W32Or16(u.V(0), u.V(549), u.V(586), reps);
    PipeBarrier<PIPE_V>();

    static constexpr int32_t kDlo[3] = {256, 274, 293};
    static constexpr int32_t kLo2[3] = {549, 553, 558};
#pragma unroll
    for (int32_t g = 0; g < 3; ++g) {
        const int32_t o0 = (3 * g + 0) * v;
        const int32_t o1 = (3 * g + 1) * v;
        const int32_t o2 = (3 * g + 2) * v;
        W32Sub16(u.V(512 + 8 * g), u.V(74 + o0), u.V(37 + o0), r1);
        W32Sub16(u.V(537 + 4 * g), u.V(74 + o1), u.V(37 + o1), r1);
        W32Sub16(u.V(516 + 8 * g), u.V(74 + o2), u.V(37 + o2), r1);
        W32Sub16(u.V(kDlo[g]), u.V(0 + o0), u.V(147 + o0), r1);
        W32Sub16(u.V(357 + 12 * g), u.V(0 + o1), u.V(147 + o1), r1);
        W32Sub16(u.V(kLo2[g]), u.V(0 + o2), u.V(147 + o2), r1);
    }
    PipeBarrier<PIPE_V>();
}

static __aicore__ __attribute__((always_inline)) inline void W32Clmul32V4_19(W32Ptr u, int32_t v)
{
    const uint8_t reps = static_cast<uint8_t>(9 * v);
    const uint8_t r1 = static_cast<uint8_t>(v);
    W32Clmul32V4Waves1To4(u, reps);
    W32Clmul32V4Waves5To8(u, reps);
    W32Clmul32V4Waves9To12(u, reps);
    W32Clmul32V4Waves13To17(u, reps);
    W32Clmul32V4Waves18To24(u, v, reps, r1);
}

static __aicore__ __attribute__((always_inline)) inline void W32InterpCombineV4Waves1To2(
    W32Ptr u, uint8_t r1, int32_t redKind, const uint32_t (&pentaExps)[3])
{
    static constexpr int32_t kDlo[3] = {256, 274, 293};
    static constexpr int32_t kLo2[3] = {549, 553, 558};

#pragma unroll
    for (int32_t g = 0; g < 3; ++g) {
        const int32_t c = 30 * g;
        W32Or16(u.V(c + 0), u.V(512 + 8 * g), u.V(357 + 12 * g), r1);
        W32And16(u.V(c + 5), u.V(512 + 8 * g), u.V(357 + 12 * g), r1);
        W32Or16(u.V(c + 10), u.V(kLo2[g]), u.V(kDlo[g]), r1);
        W32And16(u.V(c + 15), u.V(kLo2[g]), u.V(kDlo[g]), r1);
        W32Or16(u.V(c + 20), u.V(516 + 8 * g), u.V(537 + 4 * g), r1);
        W32And16(u.V(c + 25), u.V(516 + 8 * g), u.V(537 + 4 * g), r1);
    }
    if (__builtin_expect(redKind == 1, 1)) {
        W32Shr32(u.V(211), u.V(541), 32U - pentaExps[2], r1);
        W32Shr32(u.V(440), u.V(541), 32U - pentaExps[0], r1);
        W32Shr32(u.V(445), u.V(541), 32U - pentaExps[1], r1);
    }
    PipeBarrier<PIPE_V>();

    if (__builtin_expect(redKind == 1, 1)) {
        W32Or16(u.V(604), u.V(440), u.V(445), r1);
        W32And16(u.V(609), u.V(440), u.V(445), r1);
    }
#pragma unroll
    for (int32_t g = 0; g < 3; ++g) {
        const int32_t c = 30 * g;
        W32Sub16(u.V(561 + 8 * g), u.V(c + 0), u.V(c + 5), r1);
        W32Sub16(u.V(390 + 16 * g), u.V(c + 10), u.V(c + 15), r1);
        W32Sub16(u.V(398 + 16 * g), u.V(c + 20), u.V(c + 25), r1);
    }
    PipeBarrier<PIPE_V>();
}

static __aicore__ __attribute__((always_inline)) inline void W32InterpCombineV4Waves3To4(
    W32Ptr u, int32_t v, uint8_t r1, int32_t redKind)
{
    static constexpr int32_t kDlo[3] = {256, 274, 293};
    static constexpr int32_t kDhi[3] = {265, 283, 302};

#pragma unroll
    for (int32_t g = 0; g < 3; ++g) {
        const int32_t c = 30 * g;
        W32Or16(u.V(c + 0), u.V(561 + 8 * g), u.V(390 + 16 * g), r1);
        W32And16(u.V(c + 5), u.V(561 + 8 * g), u.V(390 + 16 * g), r1);
        W32Or16(u.V(c + 10), u.V(561 + 8 * g), u.V(398 + 16 * g), r1);
        W32And16(u.V(c + 15), u.V(561 + 8 * g), u.V(398 + 16 * g), r1);
    }
#pragma unroll
    for (int32_t g = 0; g < 3; ++g) {
        W32Copy16(u.V(kDhi[g] + v), u.V(537 + 4 * g), r1);
    }
    if (__builtin_expect(redKind == 1, 1)) {
        W32Sub16(u.V(440), u.V(604), u.V(609), r1);
    }
    PipeBarrier<PIPE_V>();

    if (__builtin_expect(redKind == 1, 1)) {
        W32Or16(u.V(604), u.V(440), u.V(211), r1);
        W32And16(u.V(609), u.V(440), u.V(211), r1);
    }
#pragma unroll
    for (int32_t g = 0; g < 3; ++g) {
        const int32_t c = 30 * g;
        W32Sub16(u.V(kDlo[g] + v), u.V(c + 0), u.V(c + 5), r1);
        W32Sub16(u.V(kDhi[g]), u.V(c + 10), u.V(c + 15), r1);
    }
    PipeBarrier<PIPE_V>();
}

static __aicore__ __attribute__((always_inline)) inline void W32InterpCombineV4Waves5To6(
    W32Ptr u, int32_t v, uint8_t r1, uint8_t r2, int32_t redKind, const uint32_t (&pentaExps)[3])
{
    W32Or16(u.V(512), u.V(265), u.V(274), r2);
    W32And16(u.V(521), u.V(265), u.V(274), r2);
    W32Copy16(u.V(0), u.V(256), r2);
    W32Copy16(u.V(6 * v), u.V(283), r2);
    W32Or16(u.V(32), u.V(293), u.V(256), r2);
    W32And16(u.V(41), u.V(293), u.V(256), r2);
    W32Or16(u.V(50), u.V(302), u.V(283), r2);
    W32And16(u.V(59), u.V(302), u.V(283), r2);
    if (__builtin_expect(redKind == 1, 1)) {
        W32Sub16(u.V(220), u.V(604), u.V(609), r1);
    }
    PipeBarrier<PIPE_V>();

    if (__builtin_expect(redKind == 1, 1)) {
        W32Shl32(u.V(441), u.V(220), pentaExps[0], r1);
        W32Shl32(u.V(446), u.V(220), pentaExps[1], r1);
        W32Shl32(u.V(451), u.V(220), pentaExps[2], r1);
    }
    W32Sub16(u.V(320), u.V(32), u.V(41), r2);
    W32Sub16(u.V(330), u.V(50), u.V(59), r2);
    W32Sub16(u.V(71), u.V(512), u.V(521), r2);
    PipeBarrier<PIPE_V>();
}

static __aicore__ __attribute__((always_inline)) inline void W32InterpCombineV4Waves7To8(
    W32Ptr u, int32_t v, uint8_t r1, uint8_t r2, int32_t redKind)
{
    if (__builtin_expect(redKind == 1, 1)) {
        W32Or16(u.V(592), u.V(220), u.V(441), r1);
        W32And16(u.V(597), u.V(220), u.V(441), r1);
        W32Or16(u.V(602), u.V(446), u.V(451), r1);
        W32And16(u.V(607), u.V(446), u.V(451), r1);
    }
    W32Or16(u.V(520), u.V(71), u.V(320), r2);
    W32And16(u.V(529), u.V(71), u.V(320), r2);
    W32Or16(u.V(538), u.V(71), u.V(330), r2);
    W32And16(u.V(547), u.V(71), u.V(330), r2);
    PipeBarrier<PIPE_V>();

    if (__builtin_expect(redKind == 1, 1)) {
        W32Sub16(u.V(451), u.V(592), u.V(597), r1);
        W32Sub16(u.V(455), u.V(602), u.V(607), r1);
    }
    W32Sub16(u.V(2 * v), u.V(520), u.V(529), r2);
    W32Sub16(u.V(4 * v), u.V(538), u.V(547), r2);
    PipeBarrier<PIPE_V>();
}

static __aicore__ __attribute__((always_inline)) inline void W32InterpCombine128FusedV4(
    W32Ptr u, int32_t v, int32_t redKind, const uint32_t (&pentaExps)[3])
{
    const uint8_t r1 = static_cast<uint8_t>(v);
    const uint8_t r2 = static_cast<uint8_t>(2 * v);
    W32InterpCombineV4Waves1To2(u, r1, redKind, pentaExps);
    W32InterpCombineV4Waves3To4(u, v, r1, redKind);
    W32InterpCombineV4Waves5To6(u, v, r1, r2, redKind, pentaExps);
    W32InterpCombineV4Waves7To8(u, v, r1, r2, redKind);
}

static __aicore__ __attribute__((always_inline)) inline void W32RepackSoAV4ForInterleave(W32Ptr u)
{
    W32RawEnterWave16();
    W32Copy16(u.V(512), u.V(0), 16U);
    PipeBarrier<PIPE_V>();
#pragma unroll
    for (int32_t c = 0; c < 4; ++c) {
        W32Copy16(u.V(5 * c), u.V(512 + 4 * c), 2U);
        W32Copy16(u.V(21 + 5 * c).B(128), u.V(512 + 4 * c + 2), 2U);
    }
    PipeBarrier<PIPE_V>();
}

} // namespace NsGf2Poly

#endif
