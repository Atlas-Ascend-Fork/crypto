/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_GF2_POLY_WIDE32_SETUP_HPP
#define CANN_CRYPTO_GF2_POLY_WIDE32_SETUP_HPP

#include "gf2_poly_wide32_ops.hpp"

namespace NsGf2Poly {

template <bool USE_V4, int32_t V>
static __aicore__ __attribute__((always_inline)) inline void W32InitVaTablesNw4(
    W32Ptr vaTbl, uint64_t uBase, uint64_t yBase)
{
    static constexpr int32_t kABVecV4[8] = {0, 261, 269, 16, 37, 280, 288, 53};
    static constexpr int32_t kABVecV3[8] = {0, 3, 9, 12, 27, 30, 36, 39};
    constexpr uint64_t kHalfLimb = static_cast<uint64_t>(V) * 128ULL;
#pragma unroll 1
    for (int32_t idx = 0; idx < 8; ++idx) {
        const int32_t pairBase = (idx < 4) ? 0 : 32;
        const int32_t c = idx & 3;
        const int32_t vecIdx = USE_V4 ? kABVecV4[idx] : kABVecV3[idx];
        const uint64_t pC = uBase + static_cast<uint64_t>(vecIdx) * 256ULL;
        W32StoreVaEntry(vaTbl, pairBase, 2 * c, pC);
        W32StoreVaEntry(vaTbl, pairBase, 2 * c + 1, pC + 32ULL);
        W32StoreVaEntry(vaTbl, pairBase, 2 * (4 + c), pC + kHalfLimb);
        W32StoreVaEntry(vaTbl, pairBase, 2 * (4 + c) + 1, pC + kHalfLimb + 32ULL);
    }
#pragma unroll 1
    for (int32_t c = 0; c < 4; ++c) {
        if constexpr (USE_V4) {
            const uint64_t zE = uBase + static_cast<uint64_t>(5 * c) * 256ULL;
            const uint64_t zO = uBase + static_cast<uint64_t>(21 + 5 * c) * 256ULL + 128ULL;
            W32StoreVaEntry(vaTbl, 80, c, zE);
            W32StoreVaEntry(vaTbl, 80, 4 + c, zO);
            W32StoreVaEntry(vaTbl, 80, 8 + c, zE + 32ULL);
            W32StoreVaEntry(vaTbl, 80, 12 + c, zO + 32ULL);
        } else {
            const uint64_t zC = uBase + static_cast<uint64_t>(3 * c) * 256ULL;
            W32StoreVaEntry(vaTbl, 80, c, zC);
            W32StoreVaEntry(vaTbl, 80, 4 + c, zC + 384ULL);
            W32StoreVaEntry(vaTbl, 80, 8 + c, zC + 32ULL);
            W32StoreVaEntry(vaTbl, 80, 12 + c, zC + 416ULL);
        }
    }
#pragma unroll 1
    for (int32_t col = 0; col < 8; ++col) {
        W32StoreVaEntry(vaTbl, 64, 2 * col, yBase + static_cast<uint64_t>(col) * 32ULL);
        W32StoreVaEntry(vaTbl, 64, 2 * col + 1, yBase + static_cast<uint64_t>(8 + col) * 32ULL);
    }
}

template <int32_t OUT_NW>
static __aicore__ __attribute__((always_inline)) inline void W32InitVaTablesNw8(
    W32Ptr vaTbl, uint64_t uBase, uint64_t yBase)
{
    static constexpr int32_t kABVec[16] = {0, 3, 9, 12, 515, 512, 518, 521, 27, 30, 36, 39, 100, 103, 109, 106};
#pragma unroll 1
    for (int32_t idx = 0; idx < 16; ++idx) {
        const int32_t pairBase = (idx < 8) ? 0 : 32;
        const int32_t c = idx & 7;
        const uint64_t pC = uBase + static_cast<uint64_t>(kABVec[idx]) * 256ULL;
        W32StoreVaEntry(vaTbl, pairBase, 2 * c, pC);
        W32StoreVaEntry(vaTbl, pairBase, 2 * c + 1, pC + 32ULL);
    }
#pragma unroll 1
    for (int32_t c = 0; c < 8; ++c) {
        const uint64_t zLo = uBase + static_cast<uint64_t>(3 * c) * 256ULL;
        W32StoreVaEntry(vaTbl, 80, c, zLo);
        W32StoreVaEntry(vaTbl, 80, 8 + c, zLo + 32ULL);
        if constexpr (OUT_NW == 8) {
            W32StoreVaEntry(vaTbl, 64, 2 * c, yBase + static_cast<uint64_t>(c) * 32ULL);
            W32StoreVaEntry(vaTbl, 64, 2 * c + 1, yBase + static_cast<uint64_t>(8 + c) * 32ULL);
        } else {
            const uint64_t zHi = uBase + static_cast<uint64_t>(3 * (8 + c)) * 256ULL;
            W32StoreVaEntry(vaTbl, 64, 2 * c, yBase + static_cast<uint64_t>(c) * 64ULL);
            W32StoreVaEntry(vaTbl, 64, 2 * c + 1, yBase + static_cast<uint64_t>(8 + c) * 64ULL);
            W32StoreVaEntry(vaTbl, 96, 2 * c, yBase + static_cast<uint64_t>(c) * 64ULL + 32ULL);
            W32StoreVaEntry(vaTbl, 96, 2 * c + 1, yBase + static_cast<uint64_t>(8 + c) * 64ULL + 32ULL);
            W32StoreVaEntry(vaTbl, 112, c, zHi);
            W32StoreVaEntry(vaTbl, 112, 8 + c, zHi + 32ULL);
        }
    }
}

template <int32_t NW, int32_t MODE>
static __aicore__ __attribute__((always_inline)) inline void W32InitVaTables32(
    W32Ptr vaTbl, W32Ptr u, W32Ptr inA, W32Ptr inB, W32Ptr outY)
{
    using Cfg = Wide32Cfg<NW, MODE>;
    const uint64_t uBase = reinterpret_cast<uint64_t>(u.p);
    const uint64_t aBase = reinterpret_cast<uint64_t>(inA.p);
    const uint64_t bBase = reinterpret_cast<uint64_t>(inB.p);
    const uint64_t yBase = reinterpret_cast<uint64_t>(outY.p);

#pragma unroll 1
    for (int32_t r = 0; r < 16; ++r) {
        const uint64_t rOff = static_cast<uint64_t>(r) * 32ULL;
        W32StoreVaEntry(vaTbl, 16, r, aBase + rOff);
        W32StoreVaEntry(vaTbl, 48, r, bBase + rOff);
    }
    if constexpr (NW == 4) {
        W32InitVaTablesNw4<Cfg::USE_V4, Cfg::V>(vaTbl, uBase, yBase);
    } else {
        W32InitVaTablesNw8<Cfg::OUT_NW>(vaTbl, uBase, yBase);
    }
}

static __aicore__ __attribute__((always_inline)) inline void W32UpdateVaTablesNw4V2Tail(W32Ptr vaTbl, W32Ptr u)
{
    const uint64_t uBase = reinterpret_cast<uint64_t>(u.p);
    static constexpr int32_t kABVecV2[8] = {0, 261, 269, 8, 37, 280, 288, 45};
#pragma unroll 1
    for (int32_t idx = 0; idx < 8; ++idx) {
        const int32_t pairBase = (idx < 4) ? 0 : 32;
        const int32_t c = idx & 3;
        const uint64_t pC = uBase + static_cast<uint64_t>(kABVecV2[idx]) * 256ULL;
        W32StoreVaEntry(vaTbl, pairBase, 2 * c, pC);
        W32StoreVaEntry(vaTbl, pairBase, 2 * c + 1, pC + 32ULL);
        W32StoreVaEntry(vaTbl, pairBase, 2 * (4 + c), pC + 256ULL);
        W32StoreVaEntry(vaTbl, pairBase, 2 * (4 + c) + 1, pC + 288ULL);
    }
}

template <int32_t NW, int32_t MODE>
static __aicore__ __attribute__((always_inline)) inline void W32InitDualBroadcastMasks(W32Ptr u, W32Ptr vaTbl)
{
    using Cfg = Wide32Cfg<NW, MODE>;
    const int32_t kMasks[6] = {0x49249249, 0x12492492, 0x24924924, 0x00009249, 0x00002492, 0x00004924};
    SetMaskNorm();
    SetVectorMask<int32_t>(0ULL, FULL_MASK);
#pragma unroll 1
    for (int32_t i = 0; i < 6; ++i) {
        W32Dup32Raw(u.V(724 + 2 * i), kMasks[i], 2U);
    }
    PipeBarrier<PIPE_V>();
    W32RawEnterWave16();
    if constexpr (!Cfg::USE_V4) {
        W32Copy16(u.V(244), u.V(724), 12U);
    }
    if constexpr (!(NW == 4 && MODE == OP_MODE_MUL)) {
        W32LoadVa32FromUb(vaTbl);
    }
    PipeBarrier<PIPE_V>();
}

template <int32_t NW>
static __aicore__ __attribute__((always_inline)) inline void W32IssueCopyIn(
    W32Ptr inA, W32Ptr inB, __gm__ uint8_t* aGm, __gm__ uint8_t* bGm, int64_t rowOff, int32_t rows, bool aligned32)
{
    constexpr int32_t wBytes = NW * 4;
    const uint32_t bytes = static_cast<uint32_t>(rows * wBytes);
    if constexpr (NW == 8) {
        (void)aligned32;
        W32RawGmToUb32B(inA, aGm + rowOff * wBytes, bytes);
        W32RawGmToUb32B(inB, bGm + rowOff * wBytes, bytes);
    } else {
        if (__builtin_expect(aligned32 && ((rows & 1) == 0), 1)) {
            W32RawGmToUb32B(inA, aGm + rowOff * wBytes, bytes);
            W32RawGmToUb32B(inB, bGm + rowOff * wBytes, bytes);
        } else {
            W32RawGmToUb(inA, aGm + rowOff * wBytes, bytes);
            W32RawGmToUb(inB, bGm + rowOff * wBytes, bytes);
        }
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
}

template <int32_t OUT_BYTES>
static __aicore__ __attribute__((always_inline)) inline void W32IssueCopyOut(
    __gm__ uint8_t* yDst, W32Ptr outY, int32_t curRows, bool aligned32)
{
    const uint32_t bytes = static_cast<uint32_t>(curRows * OUT_BYTES);
    if constexpr (OUT_BYTES >= 32) {
        (void)aligned32;
        W32RawUbToGm32B(yDst, outY, bytes);
    } else {
        if (__builtin_expect(aligned32 && ((curRows & 1) == 0), 1)) {
            W32RawUbToGm32B(yDst, outY, bytes);
        } else {
            W32RawUbToGm(yDst, outY, bytes);
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline bool W32TryParsePenta16(
    uint16_t pLo16, uint32_t (&pentaExps)[3])
{
    int32_t cnt = 0;
#pragma unroll 1
    for (int32_t e = 1; e < 16; ++e) {
        if ((pLo16 & (1U << e)) != 0U) {
            if (cnt < 3) {
                pentaExps[cnt] = static_cast<uint32_t>(e);
            }
            ++cnt;
        }
    }
    if (cnt == 3) {
        return true;
    }
    if (cnt == 1) {
        pentaExps[1] = pentaExps[0];
        pentaExps[2] = pentaExps[0];
        return true;
    }
    return false;
}

template <int32_t NW>
static __aicore__ __attribute__((always_inline)) inline void W32FinishInspectModPoly32(
    W32Ptr modU32, uint32_t (&p32)[NW], int32_t& redKind, uint32_t (&pentaExps)[3])
{
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

    int32_t highNonZero32 = -1;
#pragma unroll 1
    for (int32_t w = 0; w < NW; ++w) {
        const uint32_t val = W32LoadU32(modU32, static_cast<uint32_t>(w));
        p32[w] = val;
        if (val != 0U) {
            highNonZero32 = w;
        }
    }
    if (highNonZero32 < 0) {
        redKind = 0;
        return;
    }
    if (highNonZero32 == 0 && (p32[0] >> 16) == 0U && (p32[0] & 1U) != 0U) {
        if (W32TryParsePenta16(static_cast<uint16_t>(p32[0] & 0xFFFFU), pentaExps)) {
            redKind = 1;
            return;
        }
    }
    redKind = 2;
}

template <int32_t NW>
static __aicore__ __attribute__((always_inline)) inline void W32StoreNibbleSeedTable(
    W32Ptr loSeeds1, W32Ptr hiSeeds, const uint32_t (&w32Basis)[32][NW], int32_t byteIdx, int32_t outW)
{
    const uint32_t baseOff = static_cast<uint32_t>((byteIdx * NW + outW) * 16);
#pragma unroll 1
    for (int32_t k = 0; k < 16; ++k) {
        uint32_t lv = 0U;
        uint32_t hv = 0U;
#pragma unroll 1
        for (int32_t b = 0; b < 4; ++b) {
            if (((k >> b) & 1) != 0) {
                lv ^= w32Basis[8 * byteIdx + b][outW];
                hv ^= w32Basis[8 * byteIdx + 4 + b][outW];
            }
        }
        W32StoreU32(loSeeds1, baseOff + static_cast<uint32_t>(k), lv);
        W32StoreU32(hiSeeds, baseOff + static_cast<uint32_t>(k), hv);
    }
}

template <int32_t NW, bool USE_V4>
static __aicore__ __attribute__((always_inline)) inline void W32InitDenseStepSeeds32(
    W32Ptr u, const uint32_t (&p32)[NW])
{
    uint32_t w32Basis[32][NW];
    uint32_t polyCur[NW];
#pragma unroll 1
    for (int32_t limbIdx = 0; limbIdx < NW; ++limbIdx) {
        polyCur[limbIdx] = p32[limbIdx];
    }
#pragma unroll 1
    for (int32_t bitIdx = 0; bitIdx < 32; ++bitIdx) {
#pragma unroll 1
        for (int32_t limbIdx = 0; limbIdx < NW; ++limbIdx) {
            w32Basis[bitIdx][limbIdx] = polyCur[limbIdx];
        }
        StepPolyMod32<NW>(polyCur, p32, 1);
    }

    const W32Ptr loSeeds1 = u.V(USE_V4 ? 712 : 704);
    const W32Ptr hiSeeds = u.V(USE_V4 ? 716 : 712);
#pragma unroll 1
    for (int32_t byteIdx = 0; byteIdx < 4; ++byteIdx) {
#pragma unroll 1
        for (int32_t outW = 0; outW < NW; ++outW) {
            W32StoreNibbleSeedTable<NW>(loSeeds1, hiSeeds, w32Basis, byteIdx, outW);
        }
    }
}

template <int32_t NW, int32_t MODE>
static __aicore__ __attribute__((always_inline)) inline void W32DeinterleaveBothAoSToSoAU32(
    W32Ptr u, W32Ptr aosA, W32Ptr aosB, W32Ptr vaTbl, int32_t v)
{
    if constexpr (NW == 4 && MODE == OP_MODE_MUL) {
        (void)vaTbl;
        W32EnterGatherCount32();
        const uint8_t reps = static_cast<uint8_t>(4 * v);
        W32GatherMaskU32(u.V(0 * v), aosA, 3U, reps, 1U, 8U);
        W32GatherMaskU32(u.V(1 * v), aosA, 4U, reps, 1U, 8U);
        W32GatherMaskU32(u.V(3 * v), aosA, 5U, reps, 1U, 8U);
        W32GatherMaskU32(u.V(4 * v), aosA, 6U, reps, 1U, 8U);
        W32GatherMaskU32(u.V(9 * v), aosB, 3U, reps, 1U, 8U);
        W32GatherMaskU32(u.V(10 * v), aosB, 4U, reps, 1U, 8U);
        W32GatherMaskU32(u.V(12 * v), aosB, 5U, reps, 1U, 8U);
        W32GatherMaskU32(u.V(13 * v), aosB, 6U, reps, 1U, 8U);
        W32RawEnterWave16();
        PipeBarrier<PIPE_V>();
    } else {
        (void)u;
        (void)aosA;
        (void)aosB;
        const uint8_t deintReps = (NW == 4) ? static_cast<uint8_t>(2 * v) : 12U;
        scatter_vnchwconv_b32(VA0, VA2, deintReps, 2U, 16U);
        W32LoadVa32FromUb(vaTbl.B(32 * 8));
        scatter_vnchwconv_b32(VA0, VA2, deintReps, 2U, 16U);
        W32RawEnterWave16();
        PipeBarrier<PIPE_V>();
    }
}

template <int32_t NW, int32_t C32>
static __aicore__ __attribute__((always_inline)) inline void W32InterleaveSoAU32ToAoS(
    W32Ptr u, W32Ptr vaTbl, int32_t vIn)
{
    if constexpr (C32 == 4) {
        (void)u;
        (void)vaTbl;
        scatter_vnchwconv_b32(VA0, VA2, static_cast<uint8_t>(2 * vIn), 16U, 2U);
        PipeBarrier<PIPE_V>();
    } else if constexpr (C32 == 8) {
        if constexpr (NW == 4) {
            (void)vaTbl;
            if (vIn != 3) {
                W32SetVaSrcInterleave8V1(u);
                scatter_vnchwconv_b32(VA0, VA2, 4U, 16U, 2U);
                PipeBarrier<PIPE_V>();
                return;
            }
            scatter_vnchwconv_b32(VA0, VA2, 12U, 16U, 2U);
            PipeBarrier<PIPE_V>();
        } else {
            (void)u;
            (void)vaTbl;
            (void)vIn;
            scatter_vnchwconv_b32(VA0, VA2, 12U, 16U, 2U);
            PipeBarrier<PIPE_V>();
        }
    } else {
        (void)u;
        (void)vIn;
        scatter_vnchwconv_b32(VA0, VA2, 12U, 32U, 2U);
        W32LoadVa32FromUb(vaTbl.B(96 * 8));
        scatter_vnchwconv_b32(VA0, VA2, 12U, 32U, 2U);
        PipeBarrier<PIPE_V>();
    }
}

template <int32_t NW>
static __aicore__ __attribute__((always_inline)) inline void W32EvalFirstPassWave1(
    W32Ptr u, int32_t v, uint8_t r1, uint8_t r2)
{
    W32RawEnterWave16();
    W32Or16(u.V(256 + 0 * v), u.V(0 * v), u.V(3 * v), r2);
    W32And16(u.V(256 + 3 * v), u.V(0 * v), u.V(3 * v), r2);
    W32Or16(u.V(256 + 6 * v), u.V(9 * v), u.V(12 * v), r2);
    W32And16(u.V(256 + 9 * v), u.V(9 * v), u.V(12 * v), r2);
    W32Or16(u.V(256 + 12 * v), u.V(0 * v), u.V(1 * v), r1);
    W32And16(u.V(256 + 13 * v), u.V(0 * v), u.V(1 * v), r1);
    W32Or16(u.V(256 + 14 * v), u.V(3 * v), u.V(4 * v), r1);
    W32And16(u.V(256 + 15 * v), u.V(3 * v), u.V(4 * v), r1);
    W32Or16(u.V(256 + 16 * v), u.V(9 * v), u.V(10 * v), r1);
    W32And16(u.V(256 + 17 * v), u.V(9 * v), u.V(10 * v), r1);
    W32Or16(u.V(256 + 18 * v), u.V(12 * v), u.V(13 * v), r1);
    W32And16(u.V(256 + 19 * v), u.V(12 * v), u.V(13 * v), r1);
    if constexpr (NW == 8) {
        W32Or16(u.V(320 + 0), u.V(0), u.V(515), 3U);
        W32And16(u.V(320 + 7), u.V(0), u.V(515), 3U);
        W32Or16(u.V(320 + 3), u.V(3), u.V(512), 3U);
        W32And16(u.V(320 + 10), u.V(3), u.V(512), 3U);
        W32Or16(u.V(320 + 14), u.V(9), u.V(518), 6U);
        W32And16(u.V(320 + 21), u.V(9), u.V(518), 6U);
        W32Or16(u.V(550), u.V(27), u.V(100), 6U);
        W32And16(u.V(557), u.V(27), u.V(100), 6U);
        W32Or16(u.V(564), u.V(36), u.V(109), 3U);
        W32And16(u.V(571), u.V(36), u.V(109), 3U);
        W32Or16(u.V(567), u.V(39), u.V(106), 3U);
        W32And16(u.V(574), u.V(39), u.V(106), 3U);
    }
    PipeBarrier<PIPE_V>();
}

template <int32_t NW>
static __aicore__ __attribute__((always_inline)) inline void W32EvalFirstPass(W32Ptr u, int32_t v)
{
    const uint8_t r1 = static_cast<uint8_t>(v);
    const uint8_t r2 = static_cast<uint8_t>(2 * v);

    W32EvalFirstPassWave1<NW>(u, v, r1, r2);

    if constexpr (NW == 8) {
        W32Sub16(u.V(536), u.V(320 + 0), u.V(320 + 7), 6U);
        W32Sub16(u.V(543), u.V(320 + 14), u.V(320 + 21), 6U);
    }
    W32Sub16(u.V(2 * v), u.V(256 + 12 * v), u.V(256 + 13 * v), r1);
    W32Sub16(u.V(5 * v), u.V(256 + 14 * v), u.V(256 + 15 * v), r1);
    W32Sub16(u.V(6 * v), u.V(256 + 0 * v), u.V(256 + 3 * v), r2);
    W32Sub16(u.V(11 * v), u.V(256 + 16 * v), u.V(256 + 17 * v), r1);
    W32Sub16(u.V(14 * v), u.V(256 + 18 * v), u.V(256 + 19 * v), r1);
    W32Sub16(u.V(15 * v), u.V(256 + 6 * v), u.V(256 + 9 * v), r2);
    if constexpr (NW == 8) {
        W32Sub16(u.V(499), u.V(550), u.V(557), 6U);
        W32Sub16(u.V(506), u.V(564), u.V(571), 6U);
    }
    PipeBarrier<PIPE_V>();

    W32Or16(u.V(256 + 0 * v), u.V(6 * v), u.V(7 * v), r1);
    W32And16(u.V(256 + 1 * v), u.V(6 * v), u.V(7 * v), r1);
    W32Or16(u.V(256 + 2 * v), u.V(15 * v), u.V(16 * v), r1);
    W32And16(u.V(256 + 3 * v), u.V(15 * v), u.V(16 * v), r1);
    if constexpr (NW == 8) {
        W32Copy16(u.V(524), u.V(100), 6U);
        W32Copy16(u.V(533), u.V(109), 3U);
        W32Copy16(u.V(530), u.V(106), 3U);
    }
    PipeBarrier<PIPE_V>();

    W32Sub16(u.V(8 * v), u.V(256 + 0 * v), u.V(256 + 1 * v), r1);
    W32Sub16(u.V(17 * v), u.V(256 + 2 * v), u.V(256 + 3 * v), r1);
    PipeBarrier<PIPE_V>();
}

} // namespace NsGf2Poly

#endif
