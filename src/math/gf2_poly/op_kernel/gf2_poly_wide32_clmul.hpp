/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_GF2_POLY_WIDE32_CLMUL_HPP
#define CANN_CRYPTO_GF2_POLY_WIDE32_CLMUL_HPP

#include "gf2_poly_wide32_ops.hpp"

namespace NsGf2Poly {

// 19-wave, 24-slot (9, 9, 6) zero-bank-conflict 32-bit carry-less multiply core for V=3/1 pipelines.
static __aicore__ __attribute__((always_inline)) inline void W32Clmul32UltraWaves1To3(
    W32Ptr u, W32Ptr a, W32Ptr b, W32Ptr c, int32_t S, uint8_t reps)
{
    W32RawEnterWave16();

    MaskDual<true, 5, false>(b.B(3 * S), a.B(1 * S), u, reps);
    MaskDual<false, 5, false>(b.B(0 * S), a.B(0 * S), u, reps);
    MaskDual<true, 4, false>(b.B(5 * S), a.B(1 * S), u, reps);
    MaskDual<false, 4, false>(b.B(4 * S), a.B(0 * S), u, reps);
    W32Shr32(c.B(0 * S), a.B(1 * S), 16U, reps);
    MaskDual<true, 3, true>(b.B(1 * S), a.B(1 * S), u, reps);
    W32Shr32(c.B(1 * S), a.B(0 * S), 16U, reps);
    MaskDual<false, 3, true>(b.B(2 * S), a.B(0 * S), u, reps);
    PipeBarrier<PIPE_V>();

    W32And16(b.B(8 * S), a.B(1 * S), c.B(0 * S), reps);
    W32And16(b.B(6 * S), a.B(0 * S), c.B(1 * S), reps);
    W32Or16(b.B(7 * S), a.B(0 * S), c.B(1 * S), reps);
    MaskDual<false, 3, false>(a.B(7 * S), c.B(0 * S), u, reps);
    W32Mul32(c.B(2 * S), b.B(4 * S), b.B(5 * S), reps);
    W32Mul32(a.B(4 * S), b.B(0 * S), b.B(1 * S), reps);
    W32Mul32(a.B(3 * S), b.B(2 * S), b.B(3 * S), reps);
    W32Mul32(c.B(3 * S), b.B(4 * S), b.B(1 * S), reps);
    W32Mul32(a.B(6 * S), b.B(0 * S), b.B(3 * S), reps);
    W32Mul32(a.B(2 * S), b.B(2 * S), b.B(5 * S), reps);
    W32Mul32(a.B(5 * S), b.B(0 * S), b.B(5 * S), reps);
    W32Mul32(c.B(4 * S), b.B(4 * S), b.B(3 * S), reps);
    W32Mul32(a.B(8 * S), b.B(2 * S), b.B(1 * S), reps);
    PipeBarrier<PIPE_V>();

    MaskDual<false, 2, false>(b.B(2 * S), a.B(4 * S), u, reps);
    MaskDual<false, 1, false>(b.B(1 * S), a.B(6 * S), u, reps);
    MaskDual<false, 1, false>(b.B(0 * S), a.B(2 * S), u, reps);
    MaskDual<true, 2, true>(c.B(5 * S), a.B(3 * S), u, reps);
    W32Sub16(a.B(0 * S), b.B(7 * S), b.B(6 * S), reps);
    MaskDual<false, 0, false>(b.B(3 * S), c.B(4 * S), u, reps);
    MaskDual<false, 0, false>(b.B(4 * S), a.B(8 * S), u, reps);
    W32Or16(b.B(5 * S), a.B(1 * S), c.B(0 * S), reps);
    PipeBarrier<PIPE_V>();
}

static __aicore__ __attribute__((always_inline)) inline void W32Clmul32UltraWaves4To6(
    W32Ptr u, W32Ptr a, W32Ptr b, W32Ptr c, int32_t S, uint8_t reps)
{
    MaskDual<false, 5, false>(a.B(3 * S), c.B(0 * S), u, reps);
    MaskDual<false, 4, false>(b.B(7 * S), c.B(0 * S), u, reps);
    MaskDual<true, 5, false>(a.B(8 * S), c.B(1 * S), u, reps);
    MaskDual<true, 3, false>(b.B(6 * S), c.B(1 * S), u, reps);
    MaskDual<true, 4, false>(a.B(6 * S), c.B(1 * S), u, reps);
    W32Add32(a.B(1 * S), c.B(5 * S), b.B(2 * S), reps);
    W32Add32(c.B(4 * S), b.B(0 * S), b.B(1 * S), reps);
    W32Add32(a.B(4 * S), b.B(4 * S), b.B(3 * S), reps);
    W32Sub16(a.B(2 * S), b.B(5 * S), b.B(8 * S), reps);
    PipeBarrier<PIPE_V>();

    W32Mul32(c.B(0 * S), a.B(6 * S), b.B(7 * S), reps);
    W32Mul32(c.B(5 * S), b.B(6 * S), a.B(3 * S), reps);
    W32Mul32(c.B(1 * S), b.B(6 * S), a.B(7 * S), reps);
    W32Mul32(b.B(5 * S), a.B(8 * S), a.B(7 * S), reps);
    W32Mul32(b.B(8 * S), a.B(6 * S), a.B(7 * S), reps);
    W32Mul32(b.B(3 * S), a.B(8 * S), a.B(3 * S), reps);
    W32Mul32(b.B(4 * S), a.B(6 * S), a.B(3 * S), reps);
    W32Add32(b.B(2 * S), a.B(1 * S), c.B(2 * S), reps);
    W32Add32(b.B(1 * S), c.B(4 * S), c.B(3 * S), reps);
    W32Add32(b.B(0 * S), a.B(4 * S), a.B(5 * S), reps);
    PipeBarrier<PIPE_V>();

    MaskDual<true, 2, false>(a.B(1 * S), c.B(5 * S), u, reps);
    MaskDual<true, 2, false>(a.B(4 * S), b.B(5 * S), u, reps);
    MaskDual<false, 0, false>(a.B(5 * S), b.B(4 * S), u, reps);
    MaskDual<false, 2, false>(a.B(7 * S), b.B(2 * S), u, reps);
    MaskDual<true, 1, false>(a.B(3 * S), b.B(1 * S), u, reps);
    MaskDual<false, 0, false>(a.B(6 * S), b.B(0 * S), u, reps);
    W32Mul32(c.B(4 * S), b.B(6 * S), b.B(7 * S), reps);
    MaskDual<true, 1, true>(c.B(2 * S), b.B(3 * S), u, reps);
    W32Mul32(c.B(3 * S), a.B(8 * S), b.B(7 * S), reps);
    PipeBarrier<PIPE_V>();
}

static __aicore__ __attribute__((always_inline)) inline void W32Clmul32UltraWaves7To9(
    W32Ptr u, W32Ptr a, W32Ptr b, W32Ptr c, int32_t S, uint8_t reps)
{
    MaskDual<false, 5, false>(b.B(5 * S), a.B(2 * S), u, reps);
    MaskDual<false, 5, false>(b.B(4 * S), a.B(0 * S), u, reps);
    MaskDual<false, 4, false>(b.B(7 * S), a.B(2 * S), u, reps);
    MaskDual<false, 4, false>(b.B(2 * S), a.B(0 * S), u, reps);
    MaskDual<false, 3, false>(b.B(3 * S), a.B(2 * S), u, reps);
    MaskDual<false, 3, false>(b.B(6 * S), a.B(0 * S), u, reps);
    MaskDual<true, 0, false>(a.B(8 * S), c.B(1 * S), u, reps);
    MaskDual<false, 1, false>(b.B(1 * S), c.B(4 * S), u, reps);
    W32Add32(c.B(5 * S), a.B(1 * S), a.B(4 * S), reps);
    W32Or16(b.B(0 * S), a.B(6 * S), a.B(3 * S), reps);
    PipeBarrier<PIPE_V>();

    W32Add32(c.B(4 * S), a.B(8 * S), a.B(5 * S), reps);
    W32Mul32(a.B(3 * S), b.B(6 * S), b.B(5 * S), reps);
    W32Mul32(a.B(2 * S), b.B(4 * S), b.B(5 * S), reps);
    W32Mul32(a.B(4 * S), b.B(6 * S), b.B(7 * S), reps);
    W32Mul32(c.B(1 * S), b.B(6 * S), b.B(3 * S), reps);
    W32Mul32(a.B(6 * S), b.B(2 * S), b.B(5 * S), reps);
    W32Add32(a.B(0 * S), c.B(5 * S), c.B(0 * S), reps);
    W32Add32(a.B(1 * S), b.B(1 * S), c.B(2 * S), reps);
    PipeBarrier<PIPE_V>();

    W32Add32(c.B(0 * S), a.B(1 * S), b.B(8 * S), reps);
    MaskDual<false, 1, true>(b.B(5 * S), a.B(2 * S), u, reps);
    MaskDual<false, 1, false>(b.B(6 * S), a.B(4 * S), u, reps);
    MaskDual<false, 0, true>(c.B(5 * S), a.B(6 * S), u, reps);
    W32Or16(c.B(2 * S), b.B(0 * S), a.B(7 * S), reps);
    W32Mul32(a.B(5 * S), b.B(4 * S), b.B(3 * S), reps);
    W32Add32(b.B(1 * S), c.B(4 * S), c.B(3 * S), reps);
    MaskDual<true, 0, false>(a.B(8 * S), c.B(1 * S), u, reps);
    PipeBarrier<PIPE_V>();
}

static __aicore__ __attribute__((always_inline)) inline void W32Clmul32UltraWaves10To13(
    W32Ptr u, W32Ptr a, W32Ptr b, W32Ptr c, int32_t S, uint8_t reps)
{
    W32Add32(b.B(0 * S), a.B(8 * S), c.B(5 * S), reps);
    MaskDual<true, 2, true>(c.B(3 * S), a.B(5 * S), u, reps);
    MaskDual<false, 2, true>(b.B(8 * S), a.B(0 * S), u, reps);
    MaskDual<true, 2, true>(c.B(4 * S), a.B(3 * S), u, reps);
    W32Mul32(a.B(6 * S), b.B(2 * S), b.B(7 * S), reps);
    W32Add32(a.B(1 * S), b.B(6 * S), b.B(5 * S), reps);
    W32Mul32(c.B(1 * S), b.B(4 * S), b.B(7 * S), reps);
    W32Mul32(a.B(4 * S), b.B(2 * S), b.B(3 * S), reps);
    MaskDual<false, 1, false>(a.B(7 * S), c.B(0 * S), u, reps);
    MaskDual<true, 0, false>(a.B(2 * S), b.B(1 * S), u, reps);
    PipeBarrier<PIPE_V>();

    W32Add32(b.B(2 * S), a.B(1 * S), a.B(4 * S), reps);
    W32Or16(b.B(1 * S), a.B(2 * S), a.B(7 * S), reps);
    W32Add32(a.B(3 * S), c.B(4 * S), c.B(3 * S), reps);
    W32Add32(a.B(0 * S), b.B(0 * S), c.B(1 * S), reps);
    PipeBarrier<PIPE_V>();

    MaskDual<false, 1, true>(c.B(3 * S), b.B(2 * S), u, reps);
    W32Add32(b.B(0 * S), a.B(3 * S), a.B(6 * S), reps);
    MaskDual<false, 0, true>(c.B(0 * S), a.B(0 * S), u, reps);
    W32Or16(c.B(1 * S), b.B(1 * S), b.B(8 * S), reps);
    PipeBarrier<PIPE_V>();

    MaskDual<false, 2, false>(a.B(1 * S), b.B(0 * S), u, reps);
    W32And16(b.B(2 * S), c.B(2 * S), c.B(1 * S), reps);
    W32Or16(a.B(0 * S), c.B(0 * S), c.B(3 * S), reps);
    W32Or16(b.B(1 * S), c.B(2 * S), c.B(1 * S), reps);
    PipeBarrier<PIPE_V>();
}

template <int32_t C_BASE_VEC>
static __aicore__ __attribute__((always_inline)) inline void W32Clmul32UltraWaves14To19(
    W32Ptr u, W32Ptr a, W32Ptr b, W32Ptr c, int32_t v, int32_t S, uint8_t reps, uint8_t r1)
{
    W32Sub16(c.B(3 * S), b.B(1 * S), b.B(2 * S), reps);
    W32Or16(b.B(0 * S), a.B(0 * S), a.B(1 * S), reps);
    PipeBarrier<PIPE_V>();

    W32And16(a.B(0 * S), c.B(3 * S), b.B(0 * S), reps);
    W32Or16(a.B(1 * S), c.B(3 * S), b.B(0 * S), reps);
    PipeBarrier<PIPE_V>();

    W32Sub16(b.B(0 * S), a.B(1 * S), a.B(0 * S), reps);
    PipeBarrier<PIPE_V>();

    W32Shr32(c.B(0 * S), b.B(0 * S), 16U, reps);
    W32Shl32(c.B(3 * S), b.B(0 * S), 16U, reps);
    PipeBarrier<PIPE_V>();

    W32And16(a.B(0 * S), c.B(1 * S), c.B(0 * S), reps);
    W32Or16(a.B(3 * S), c.B(1 * S), c.B(0 * S), reps);
    W32And16(a.B(1 * S), c.B(2 * S), c.B(3 * S), reps);
    W32Or16(a.B(2 * S), c.B(2 * S), c.B(3 * S), reps);
    PipeBarrier<PIPE_V>();

    W32Sub16(c, a.B(3 * S), a.B(0 * S), reps);
#pragma unroll
    for (int32_t g = 0; g < 3; ++g) {
        const int32_t sLo0 = (3 * g + 0) * v * 256;
        const int32_t sLo1 = (3 * g + 1) * v * 256;
        const int32_t sLo2 = (3 * g + 2) * v * 256;
        const int32_t dlo = (g == 0) ? 256 : ((g == 1) ? (256 + 4 * v + 1) : (256 + 8 * v + 1));
        const int32_t lo2V = C_BASE_VEC + (9 + g) * v + ((g == 2) ? 1 : 0);
        W32Sub16(u.V(dlo), a.B(2 * S + sLo0), a.B(1 * S + sLo0), r1);
        W32Sub16(u.V(256 + 72 * v + (3 * g + 1) * v), a.B(2 * S + sLo1), a.B(1 * S + sLo1), r1);
        W32Sub16(u.V(lo2V), a.B(2 * S + sLo2), a.B(1 * S + sLo2), r1);
    }
    PipeBarrier<PIPE_V>();
}

template <int32_t NW, int32_t MODE>
static __aicore__ __attribute__((always_inline)) inline void W32Clmul32Ultra19(W32Ptr u, int32_t vIn)
{
    using Cfg = Wide32Cfg<NW, MODE>;
    const int32_t v = (NW == 4 && MODE == OP_MODE_MUL) ? vIn : 3;
    const int32_t sVecs = 9 * v;
    const uint8_t reps = static_cast<uint8_t>(sVecs);
    const uint8_t r1 = static_cast<uint8_t>(v);
    const int32_t S = sVecs * 256;
    const W32Ptr a = u;
    const W32Ptr b = u.V(256);
    const W32Ptr c = u.V(Cfg::C_BASE_VEC);

    W32Clmul32UltraWaves1To3(u, a, b, c, S, reps);
    W32Clmul32UltraWaves4To6(u, a, b, c, S, reps);
    W32Clmul32UltraWaves7To9(u, a, b, c, S, reps);
    W32Clmul32UltraWaves10To13(u, a, b, c, S, reps);
    W32Clmul32UltraWaves14To19<Cfg::C_BASE_VEC>(u, a, b, c, v, S, reps, r1);
}

} // namespace NsGf2Poly

#endif
