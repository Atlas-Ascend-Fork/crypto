/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_GF2_POLY_M8_CORE_HPP
#define CANN_CRYPTO_GF2_POLY_M8_CORE_HPP

#include "gf2_poly_m8_ops.hpp"

namespace NsGf2Poly {

// Core m=8 carry-less multiply waves, 256-entry uint16 LUT construction, and factored/LUT modular reduction waves.

struct M8SfMulCtx {
    M8Ptr m49;
    M8Ptr m92;
    M8Ptr m24;
    M8Ptr m1249;
    M8Ptr m4924;
    M8Ptr m2492A;
    M8Ptr m00FF;
    M8Ptr m00FFC;
    M8Ptr m01FE;
    M8Ptr lut16;
};

static constexpr int32_t M8_S_VECS = 33;

static __aicore__ __attribute__((always_inline)) inline void SetupM8SfMulMasksZp(M8SfMulCtx& ctx, M8Ptr u0)
{
    ctx.m49 = u0.V(0);
    ctx.m92 = u0.V(2);
    ctx.m24 = u0.V(4);
    ctx.m1249 = u0.V(6);
    ctx.m4924 = u0.V(8);
    ctx.m2492A = u0.V(10);
    M8PDup16(ctx.m49, static_cast<int16_t>(0x0049), 2U);
    M8PDup16(ctx.m92, static_cast<int16_t>(0x0092), 2U);
    M8PDup16(ctx.m24, static_cast<int16_t>(0x0024), 2U);
    M8PDup16(ctx.m1249, static_cast<int16_t>(0x1249), 2U);
    M8PDup16(ctx.m4924, static_cast<int16_t>(0x4924), 2U);
    M8PDup16(ctx.m2492A, static_cast<int16_t>(0x2492), 2U);
}

template <bool NEED_SB2_00FF = false>
static __aicore__ __attribute__((always_inline)) inline void PreInitM8LutMasksZp(
    M8SfMulCtx& ctx, M8Ptr u0, int32_t m00V, int32_t m01V, int32_t m00CV = 660)
{
    ctx.m00FF = u0.V(m00V);
    ctx.m01FE = u0.V(m01V);
    ctx.lut16 = u0.V(508);
    M8PDup16(ctx.m00FF, static_cast<int16_t>(0x00FF), 2U);
    M8PDup16(ctx.m01FE, static_cast<int16_t>(0x01FE), 2U);
    if constexpr (NEED_SB2_00FF) {
        ctx.m00FFC = u0.V(m00CV);
        M8PDup16(ctx.m00FFC, static_cast<int16_t>(0x00FF), 2U);
    }
}

static __aicore__ __attribute__((always_inline)) inline uint64_t M8PackU16x4(const uint16_t* v)
{
    return static_cast<uint64_t>(v[0]) | (static_cast<uint64_t>(v[1]) << 16) | (static_cast<uint64_t>(v[2]) << 32) |
           (static_cast<uint64_t>(v[3]) << 48);
}

static __aicore__ __attribute__((always_inline)) inline void M8BuildLutSeedsZp(M8Ptr stgS1, uint32_t pLoRaw)
{
    const uint32_t pLo = pLoRaw & 0xFFU;
    uint32_t basis[8];
    uint32_t cur = pLo;
#pragma unroll 1
    for (int32_t bit = 0; bit < 8; ++bit) {
        basis[bit] = cur;
        cur = ((cur << 1) & 0xFFU) ^ (pLo & (0U - ((cur >> 7) & 1U)));
    }
    uint16_t lo16[16];
    uint16_t hi16[16];
    lo16[0] = 0U;
    hi16[0] = 0U;
#pragma unroll 1
    for (int32_t bit = 0; bit < 4; ++bit) {
        const uint16_t rvLo = static_cast<uint16_t>(basis[bit]);
        const uint16_t rvHi = static_cast<uint16_t>(basis[4 + bit]);
        const int32_t step = 1 << bit;
#pragma unroll 1
        for (int32_t p = 0; p < step; ++p) {
            lo16[step + p] = static_cast<uint16_t>(lo16[p] ^ rvLo);
            hi16[step + p] = static_cast<uint16_t>(hi16[p] ^ rvHi);
        }
    }
#pragma unroll 1
    for (int32_t q = 0; q < 4; ++q) {
        M8StoreU64(stgS1, static_cast<uint32_t>(q), M8PackU16x4(&hi16[4 * q]));
        M8StoreU64(stgS1, static_cast<uint32_t>(32 + q), M8PackU16x4(&lo16[4 * q]));
    }
}

static __aicore__ __attribute__((always_inline)) inline void FinishM8LutZp(
    M8SfMulCtx& ctx, M8Ptr stgS1, M8Ptr stgS2, uint32_t pLoRaw)
{
    M8BuildLutSeedsZp(stgS1, pLoRaw);
    M8SetSV<EVENT_ID0>();
    M8WaitSV<EVENT_ID0>();
    PipeBarrier<PIPE_V>();

    const M8Ptr hiSeeds = stgS1.V(0);
    const M8Ptr loBlk = stgS1.V(1);
    const M8Ptr hiExp = stgS1.V(2);
    const M8Ptr tOr = stgS2.V(0);
    const M8Ptr tAnd = stgS2.V(3);

    M8PBrcb16(hiExp, hiSeeds, 2U);
    PipeBarrier<PIPE_V>();
    const BinaryRepeatParams lutComb{1, 1, 0, 8, 8, 0};
    M8PVor(tOr, hiExp, loBlk, 2U, lutComb);
    M8PVand(tAnd, hiExp, loBlk, 2U, lutComb);
    PipeBarrier<PIPE_V>();
    M8PVsub16(ctx.lut16, tOr, tAnd, 2U);
    PipeBarrier<PIPE_V>();
}

static __aicore__ __attribute__((always_inline)) inline void M8FinishSfMulLutSetup(
    M8SfMulCtx& ctx, M8Ptr u0, M8Ptr modLocal)
{
    PreInitM8LutMasksZp<false>(ctx, u0, 12, 14);
    M8WaitMte2S<EVENT_ID0>();
    FinishM8LutZp(ctx, u0.V(256), u0.V(512), static_cast<uint32_t>(M8LoadU8(modLocal, 0U)));
}

// 3-sub-bank UB slot layout and 9-product wave shared across single-tile and streaming Clmul8 schedules.
struct M8ClmulSlots {
    M8Ptr a0, a1, a2, a3;
    M8Ptr b0, b1, b2, b3, b4, b5;
    M8Ptr c0, c1, c2, c3, c4;

    template <int32_t S_VECS, int32_t A_VEC>
    static __aicore__ __attribute__((always_inline)) inline M8ClmulSlots Make(M8Ptr u0)
    {
        static_assert((S_VECS & 1) == 1 && (A_VEC & 1) == 0, "Parity invariant");
        constexpr int32_t S = S_VECS * 128;
        M8ClmulSlots s;
        s.a0 = u0.V(A_VEC).I16(0 * S);
        s.a1 = u0.V(A_VEC).I16(1 * S);
        s.a2 = u0.V(A_VEC).I16(2 * S);
        s.a3 = u0.V(A_VEC).I16(3 * S);
        s.b0 = u0.V(256).I16(0 * S);
        s.b1 = u0.V(256).I16(1 * S);
        s.b2 = u0.V(256).I16(2 * S);
        s.b3 = u0.V(256).I16(3 * S);
        s.b4 = u0.V(256).I16(4 * S);
        s.b5 = u0.V(256).I16(5 * S);
        s.c0 = u0.V(512).I16(0 * S);
        s.c1 = u0.V(512).I16(1 * S);
        s.c2 = u0.V(512).I16(2 * S);
        s.c3 = u0.V(512).I16(3 * S);
        s.c4 = u0.V(512).I16(4 * S);
        return s;
    }
};

static __aicore__ __attribute__((always_inline)) inline void M8Clmul9ProductsWave(const M8ClmulSlots& s, uint8_t reps)
{
    M8PVmul16(s.c0, s.b4, s.b5, reps);
    M8PVmul16(s.c1, s.b2, s.b5, reps);
    M8PVmul16(s.c2, s.b4, s.b3, reps);
    M8PVmul16(s.c3, s.b0, s.b5, reps);
    M8PVmul16(s.c4, s.b4, s.b1, reps);
    M8PVmul16(s.a0, s.b2, s.b3, reps);
    M8PVmul16(s.a1, s.b0, s.b3, reps);
    M8PVmul16(s.a2, s.b2, s.b1, reps);
    M8PVmul16(s.a3, s.b0, s.b1, reps);
    PipeBarrier<PIPE_V>();
}

// Shift-free 7-wave 3-sub-bank 8-bit carry-less multiplication (26 vector ops, zero shifts).
template <bool OUT_IN_S0, int32_t S_VECS = M8_S_VECS, int32_t A_VEC = 108>
static __aicore__ __attribute__((always_inline)) inline void Clmul8SfPre6Zp(
    M8Ptr u0, const M8SfMulCtx& ctx, uint8_t repsEven)
{
    const uint8_t hr = static_cast<uint8_t>(repsEven >> 1);
    const BinaryRepeatParams binCont{1, 1, 1, 8, 8, 8};
    const M8ClmulSlots s = M8ClmulSlots::Make<S_VECS, A_VEC>(u0);

    M8PAndRp16<false>(s.b0, s.c0, ctx.m49, hr);
    M8PAndRp16<true>(s.b1, s.c1, ctx.m49, hr);
    M8PAndRp16<false>(s.b2, s.c0, ctx.m92, hr);
    M8PAndRp16<true>(s.b3, s.c1, ctx.m92, hr);
    M8PAndRp16<false>(s.b4, s.c0, ctx.m24, hr);
    M8PAndRp16<true>(s.b5, s.c1, ctx.m24, hr);
    PipeBarrier<PIPE_V>();

    M8Clmul9ProductsWave(s, repsEven);

    M8PVadd16(s.b0, s.c1, s.c2, repsEven);
    M8PVadd16(s.b1, s.c3, s.c4, repsEven);
    M8PVadd16(s.b2, s.a1, s.a2, repsEven);
    M8PAndRp16<false>(s.b3, s.c0, ctx.m2492A, hr);
    PipeBarrier<PIPE_V>();

    M8PVadd16(s.c0, s.a3, s.b0, repsEven);
    M8PVadd16(s.c1, s.a0, s.b1, repsEven);
    M8PVadd16(s.c2, s.b2, s.b3, repsEven);
    PipeBarrier<PIPE_V>();

    M8PAndRp16<false>(s.b0, s.c0, ctx.m1249, hr);
    M8PAndRp16<true>(s.b1, s.c1, ctx.m4924, hr);
    M8PAndRp16<false>(s.b3, s.c2, ctx.m2492A, hr);
    PipeBarrier<PIPE_V>();

    if constexpr (OUT_IN_S0) {
        M8PVor(s.c0, s.b0, s.b1, repsEven, binCont);
    } else {
        M8PVor(s.a0, s.b0, s.b1, repsEven, binCont);
    }
    PipeBarrier<PIPE_V>();
}

template <bool OUT_IN_S0, int32_t S_VECS = M8_S_VECS, int32_t A_VEC = 108, bool TRAIL_BAR = true>
static __aicore__ __attribute__((always_inline)) inline void Clmul8Sf7Zp(
    M8Ptr zOut, M8Ptr u0, const M8SfMulCtx& ctx, uint8_t repsEven)
{
    constexpr int32_t S = S_VECS * 128;
    const BinaryRepeatParams binCont{1, 1, 1, 8, 8, 8};
    Clmul8SfPre6Zp<OUT_IN_S0, S_VECS, A_VEC>(u0, ctx, repsEven);
    if constexpr (OUT_IN_S0) {
        M8PVor(zOut, u0.V(512), u0.V(256).I16(3 * S), repsEven, binCont);
    } else {
        M8PVor(zOut, u0.V(A_VEC), u0.V(256).I16(3 * S), repsEven, binCont);
    }
    if constexpr (TRAIL_BAR) {
        PipeBarrier<PIPE_V>();
    }
}

// Lookup-free 27-op factored reduction for pLo = (1 + x^a)(1 + x^b) with a + b <= 4 (0x1B, 0x0F).
struct M8FactoredParams {
    bool isFactored;
    uint32_t a, b;
    uint32_t s1, s2, s3;
};

static __aicore__ __attribute__((always_inline)) inline void DecodeM8Factored(uint32_t pLo, M8FactoredParams& fp)
{
    fp.isFactored = false;
    fp.a = 1U;
    fp.b = 3U;
    fp.s1 = 15U;
    fp.s2 = 13U;
    fp.s3 = 12U;
    if (pLo == 0x1BU) {
        fp.isFactored = true;
    } else if (pLo == 0x0FU) {
        fp.isFactored = true;
        fp.b = 2U;
        fp.s2 = 14U;
        fp.s3 = 13U;
    }
}

template <bool C_FIRST>
static __aicore__ __attribute__((always_inline)) inline void M8FactoredWaves1To2(
    M8Ptr a0, M8Ptr a1, M8Ptr b0, M8Ptr b1, M8Ptr b2, M8Ptr s3Slot, M8Ptr c0, M8Ptr c1, M8Ptr tIn,
    const M8FactoredParams& fp, uint8_t reps)
{
    const BinaryRepeatParams binCont{1, 1, 1, 8, 8, 8};
    M8PVshr16(b0, tIn, 8U, reps);
    M8PVshr16(b1, tIn, fp.s3, reps);
    M8PVshr16(b2, tIn, fp.s1, reps);
    M8PVshr16(s3Slot, tIn, fp.s2, reps);
    PipeBarrier<PIPE_V>();

    if constexpr (C_FIRST) {
        M8PVor(c0, b2, s3Slot, reps, binCont);
        M8PVand(c1, b2, s3Slot, reps, binCont);
        M8PVor(a0, b0, b1, reps, binCont);
        M8PVand(a1, b0, b1, reps, binCont);
    } else {
        M8PVor(a0, b0, b1, reps, binCont);
        M8PVand(a1, b0, b1, reps, binCont);
        M8PVor(c0, b2, s3Slot, reps, binCont);
        M8PVand(c1, b2, s3Slot, reps, binCont);
    }
    PipeBarrier<PIPE_V>();
}

static __aicore__ __attribute__((always_inline)) inline void M8FactoredWaves7To9(
    M8Ptr a0, M8Ptr a1, M8Ptr a2, M8Ptr b0, M8Ptr b1, M8Ptr c1, M8Ptr tIn, uint32_t shiftB, uint8_t reps)
{
    const BinaryRepeatParams binCont{1, 1, 1, 8, 8, 8};
    M8PVor(a0, b0, c1, reps, binCont);
    M8PVand(a1, b0, c1, reps, binCont);
    PipeBarrier<PIPE_V>();

    M8PVsub16(b1, a0, a1, reps);
    PipeBarrier<PIPE_V>();

    M8PVor(a0, tIn, b1, reps, binCont);
    M8PVand(a1, tIn, b1, reps, binCont);
    M8PVshl16(a2, b1, shiftB, reps);
    PipeBarrier<PIPE_V>();
}

static __aicore__ __attribute__((always_inline)) inline void M8FactoredWaves10To12(
    M8Ptr dstRaw, M8Ptr a0, M8Ptr a1, M8Ptr a2, M8Ptr b1, M8Ptr c0, M8Ptr c1, uint8_t reps)
{
    const BinaryRepeatParams binCont{1, 1, 1, 8, 8, 8};
    M8PVsub16(b1, a0, a1, reps);
    PipeBarrier<PIPE_V>();

    M8PVor(c0, a2, b1, reps, binCont);
    M8PVand(c1, a2, b1, reps, binCont);
    PipeBarrier<PIPE_V>();

    M8PVsub16(dstRaw, c0, c1, reps);
    PipeBarrier<PIPE_V>();
}

// Single-chunk 8,192-row (64-vector) factored modular reduction.
static __aicore__ __attribute__((always_inline)) inline void Reduce8FactoredSingle8K(
    M8Ptr yOut, M8Ptr inT0, M8Ptr m00FF, M8Ptr u0, const M8FactoredParams& fp, uint8_t reps)
{
    const BinaryRepeatParams binCont{1, 1, 1, 8, 8, 8};
    const M8Ptr a0 = u0.V(38);
    const M8Ptr a1 = u0.V(103);
    const M8Ptr a2 = u0.V(168);
    const M8Ptr b0 = u0.V(256);
    const M8Ptr b2 = u0.V(321);
    const M8Ptr b1 = u0.V(385);
    const M8Ptr c0 = u0.V(512);
    const M8Ptr c1 = u0.V(641);

    M8FactoredWaves1To2<true>(a0, a1, b0, b1, b2, a2, c0, c1, inT0, fp, reps);

    M8PVsub16(b0, a0, a1, reps);
    M8PVsub16(b1, c0, c1, reps);
    PipeBarrier<PIPE_V>();

    M8PVor(a0, b0, b1, reps, binCont);
    M8PVand(a1, b0, b1, reps, binCont);
    PipeBarrier<PIPE_V>();

    M8PVsub16(c1, a0, a1, reps);
    PipeBarrier<PIPE_V>();

    M8PVshl16(b0, c1, fp.a, reps);
    PipeBarrier<PIPE_V>();

    M8FactoredWaves7To9(a0, a1, a2, b0, b1, c1, inT0, fp.b, reps);
    M8FactoredWaves10To12(a0, a0, a1, a2, b1, c0, c1, reps);

    M8PAndRp16Gen<false>(b0, a0, m00FF, reps);
    PipeBarrier<PIPE_V>();

    M8PCastS16ToF16(c0, b0, reps);
    PipeBarrier<PIPE_V>();

    M8PCastF16ToU8Z(yOut, c0, reps);
}

// General 16-bit vgather LUT modular reduction waves for arbitrary degree-8 monic moduli.
static __aicore__ __attribute__((always_inline)) inline void M8Reduce8LutTail6Waves(
    M8Ptr a0, M8Ptr a1, M8Ptr b0, M8Ptr b2, M8Ptr c0, M8Ptr c1, M8Ptr lut16, uint8_t reps)
{
    const BinaryRepeatParams binCont{1, 1, 1, 8, 8, 8};
    M8PCastS16ToF16(b2, c0, reps);
    PipeBarrier<PIPE_V>();
    M8PCastF16ToS32R(a0, b2, reps);
    PipeBarrier<PIPE_V>();
    M8PGatherU16(c1, lut16, a0, reps);
    PipeBarrier<PIPE_V>();
    M8PVor(a0, b0, c1, reps, binCont);
    M8PVand(a1, b0, c1, reps, binCont);
    PipeBarrier<PIPE_V>();
    M8PVsub16(b0, a0, a1, reps);
    PipeBarrier<PIPE_V>();
    M8PCastS16ToF16(c0, b0, reps);
    PipeBarrier<PIPE_V>();
}

static __aicore__ __attribute__((always_inline)) inline void M8Reduce8LutCoreGen(
    M8Ptr a0, M8Ptr a1, M8Ptr b0, M8Ptr b1, M8Ptr b2, M8Ptr c0, M8Ptr c1, const M8SfMulCtx& lctx, uint8_t reps)
{
    M8PAndRp16Gen<true>(c0, b1, lctx.m01FE, reps);
    PipeBarrier<PIPE_V>();
    M8Reduce8LutTail6Waves(a0, a1, b0, b2, c0, c1, lctx.lut16, reps);
}

template <int32_t S_VECS>
static __aicore__ __attribute__((always_inline)) inline void Extract8LoHiLutZp(
    M8Ptr zIn, M8Ptr u0, M8Ptr m00Pair, uint8_t repsEven)
{
    constexpr int32_t S = S_VECS * 128;
    const uint8_t hr = static_cast<uint8_t>(repsEven >> 1);
    const M8Ptr b0 = u0.V(256).I16(0 * S);
    const M8Ptr b1 = u0.V(256).I16(1 * S);
    M8PAndRp16<false>(b0, zIn, m00Pair, hr);
    M8PVshr16(b1, zIn, 7U, repsEven);
    PipeBarrier<PIPE_V>();
}

template <int32_t S_VECS, int32_t A_VEC>
static __aicore__ __attribute__((always_inline)) inline void Reduce8LutPre8Zp(
    M8Ptr u0, const M8SfMulCtx& ctx, uint8_t repsEven)
{
    static_assert((S_VECS & 1) == 1 && (A_VEC & 1) == 0, "Parity invariant");
    constexpr int32_t S = S_VECS * 128;
    const uint8_t hr = static_cast<uint8_t>(repsEven >> 1);

    const M8Ptr a0 = u0.V(A_VEC).I16(0 * S);
    const M8Ptr a1 = u0.V(A_VEC).I16(1 * S);
    const M8Ptr b0 = u0.V(256).I16(0 * S);
    const M8Ptr b1 = u0.V(256).I16(1 * S);
    const M8Ptr b2 = u0.V(256).I16(2 * S);
    const M8Ptr c0 = u0.V(512).I16(0 * S);
    const M8Ptr c1 = u0.V(512).I16(1 * S);

    M8PAndRp16<true>(c0, b1, ctx.m01FE, hr);
    PipeBarrier<PIPE_V>();
    M8Reduce8LutTail6Waves(a0, a1, b0, b2, c0, c1, ctx.lut16, repsEven);
}

template <bool SYNC_VMTE2>
static __aicore__ __attribute__((always_inline)) inline void M8CastPairU8ToS16(
    M8Ptr u0, M8Ptr aIn, M8Ptr bIn, uint8_t repsEven)
{
    constexpr int32_t S = M8_S_VECS * 128;
    const M8Ptr halfA = u0.V(256).I16(0 * S);
    const M8Ptr halfB = u0.V(256).I16(1 * S);
    const M8Ptr aI16 = u0.V(512).I16(0 * S);
    const M8Ptr bI16 = u0.V(512).I16(1 * S);

    M8PCastU8ToF16(halfA, aIn, repsEven);
    M8PCastU8ToF16(halfB, bIn, repsEven);
    if constexpr (SYNC_VMTE2) {
        M8SyncVMte2<EVENT_ID0>();
    }
    PipeBarrier<PIPE_V>();
    M8PCastF16ToS16R(aI16, halfA, repsEven);
    M8PCastF16ToS16R(bI16, halfB, repsEven);
    PipeBarrier<PIPE_V>();
}

static __aicore__ __attribute__((always_inline)) inline void M8Clmul8AndLutReduceZp(
    M8Ptr yOut, M8Ptr u0, const M8SfMulCtx& ctx, uint8_t repsEven)
{
    constexpr int32_t S = M8_S_VECS * 128;
    const M8Ptr zI16 = u0.V(512).I16(4 * S);
    Clmul8Sf7Zp<false, M8_S_VECS, 108, true>(zI16, u0, ctx, repsEven);
    Extract8LoHiLutZp<M8_S_VECS>(zI16, u0, ctx.m00FF, repsEven);
    Reduce8LutPre8Zp<M8_S_VECS, 108>(u0, ctx, repsEven);
    M8PCastF16ToU8Z(yOut, u0.V(512), repsEven);
    PipeBarrier<PIPE_V>();
}

} // namespace NsGf2Poly

#endif
