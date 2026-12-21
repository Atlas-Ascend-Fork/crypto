/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_GF2_POLY_REDUCE_WIDE_M128_HPP
#define CANN_CRYPTO_GF2_POLY_REDUCE_WIDE_M128_HPP

#include "gf2_poly_reduce_wide_lut.hpp"

namespace NsGf2Poly {

template <int32_t L16, int32_t MODE>
class Gf2PolyM32Plus;

// GF(2)[x] m=128 standalone double-width modular reduction (8-wave B32 cyclotomic hot path and LUT32 fallback).
template <>
class Gf2PolyM32Plus<8, OP_MODE_REDUCE> {
public:
    static constexpr int32_t NW = 4;
    static constexpr int32_t V_LIMB = 8; // 8 vecs/limb = 512 uint32_t = 512 rows
    static constexpr int32_t TILE_CAP = 512;

    __aicore__ inline Gf2PolyM32Plus() {}

    __aicore__ inline void Init(
        GM_ADDR /*a*/, GM_ADDR /*b*/, GM_ADDR t, GM_ADDR modPoly, GM_ADDR y, const Gf2PolyTilingData* td)
    {
        int64_t startRow = 0;
        int64_t coreRows = 0;
        ComputeCoreRange(td, GetBlockIdx(), startRow, coreRows);
        if (coreRows <= 0) {
            return;
        }

        __gm__ uint8_t* const tGm = (__gm__ uint8_t*)t + startRow * 32;
        __gm__ uint8_t* const modGm = (__gm__ uint8_t*)modPoly;
        __gm__ uint8_t* const yGm = (__gm__ uint8_t*)y + startRow * 16;
        const bool aligned32 = ((reinterpret_cast<uint64_t>(tGm) | reinterpret_cast<uint64_t>(yGm)) & 31ULL) == 0ULL;

        RedUbArena<> arena;
        const RedPtr u = arena.Base();
        const RedPtr vaTbl = u.V(244);
        const int32_t numTiles = static_cast<int32_t>((coreRows + TILE_CAP - 1) / TILE_CAP);

        IssueUpfrontDma128(u, tGm, modGm, coreRows, numTiles, aligned32);
        InitVaTables128(vaTbl, u.V(0), u.V(64), u.V(128), u.V(257), u.V(608), u.V(512), u.V(544));
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);

        RedEnterNorm16();
        UbDup32(u.V(192), 1, static_cast<uint8_t>(V_LIMB));
        UbDup32(u.V(200), 0, static_cast<uint8_t>(V_LIMB));
        PipeBarrier<PIPE_V>();

        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        const uint64_t q0 = UbLoadU64(u.V(242), 0);
        const uint64_t q1 = UbLoadU64(u.V(242), 1);
        const int32_t modKind = ((q0 & q1) == ~0ULL) ? 3 : (((q0 | q1) == 0ULL) ? 0 : 2);

        if (__builtin_expect(modKind == 3, 1)) {
            RunCycloLoop128(u, vaTbl, numTiles, coreRows, tGm, yGm, aligned32);
            return;
        }
        RunColdLoop128(u, vaTbl, modKind, q0, q1, numTiles, coreRows, tGm, yGm);
    }

    __aicore__ inline void Process() {}

private:
    struct Tile128Ctx {
        int32_t buf;
        int32_t curRows;
        event_t ev;
        RedPtr inSlot;
        RedPtr outSlot;
    };

    static __aicore__ __attribute__((always_inline)) inline void IssueUpfrontDma128(
        RedPtr u, __gm__ uint8_t* tGm, __gm__ uint8_t* modGm, int64_t coreRows, int32_t numTiles, bool aligned32)
    {
        const int32_t rows0 = static_cast<int32_t>((coreRows < TILE_CAP) ? coreRows : TILE_CAP);
        UbGmToUbAlign8(u.V(242), modGm, 17U);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        UbGmToUbFast(u.V(0), tGm, static_cast<uint32_t>(rows0 * 32), aligned32);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (numTiles > 1) {
            const int64_t rem1 = coreRows - TILE_CAP;
            const int32_t rows1 = static_cast<int32_t>((rem1 < TILE_CAP) ? rem1 : TILE_CAP);
            UbGmToUbFast(u.V(64), tGm + TILE_CAP * 32, static_cast<uint32_t>(rows1 * 32), aligned32);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        }
    }

    static __aicore__ __attribute__((always_inline)) inline Tile128Ctx BeginTile128(
        RedPtr u, int32_t tIdx, int64_t coreRows)
    {
        const int32_t buf = tIdx & 1;
        const int64_t remT = coreRows - static_cast<int64_t>(tIdx) * TILE_CAP;
        const int32_t curRows = static_cast<int32_t>((remT < TILE_CAP) ? remT : TILE_CAP);
        const event_t ev = (buf == 0) ? EVENT_ID0 : EVENT_ID1;
        WaitFlag<HardEvent::MTE2_V>(ev);
        return Tile128Ctx{buf, curRows, ev, (buf == 0) ? u.V(0) : u.V(64), (buf == 0) ? u.V(512) : u.V(544)};
    }

    template <bool USE_FAST_DMA>
    static __aicore__ __attribute__((always_inline)) inline void FinishTile128(
        __gm__ uint8_t* yGm, const Tile128Ctx& ctx, int32_t tIdx, int32_t numTiles, bool aligned32)
    {
        __gm__ uint8_t* const yDst = yGm + static_cast<int64_t>(tIdx) * (TILE_CAP * 16);
        const uint32_t outBytes = static_cast<uint32_t>(ctx.curRows * 16);
        SetFlag<HardEvent::V_MTE3>(ctx.ev);
        WaitFlag<HardEvent::V_MTE3>(ctx.ev);
        if constexpr (USE_FAST_DMA) {
            UbToGmFast(yDst, ctx.outSlot, outBytes, aligned32);
        } else {
            (void)aligned32;
            UbToGmAlign8(yDst, ctx.outSlot, outBytes);
        }
        if (tIdx + 2 < numTiles) {
            SetFlag<HardEvent::MTE3_V>(ctx.ev);
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void RunCycloLoop128(
        RedPtr u, RedPtr vaTbl, int32_t numTiles, int64_t coreRows, __gm__ uint8_t* tGm, __gm__ uint8_t* yGm,
        bool aligned32)
    {
#pragma unroll 1
        for (int32_t tIdx = 0; tIdx < numTiles; ++tIdx) {
            const Tile128Ctx ctx = BeginTile128(u, tIdx, coreRows);
            RunB32CycloTile(
                u, vaTbl, ctx.buf, ctx.curRows, tIdx, numTiles, coreRows, tGm, ctx.inSlot, ctx.ev, aligned32);
            FinishTile128<true>(yGm, ctx, tIdx, numTiles, aligned32);
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void RunColdLoop128(
        RedPtr u, RedPtr vaTbl, int32_t modKind, uint64_t q0, uint64_t q1, int32_t numTiles, int64_t coreRows,
        __gm__ uint8_t* tGm, __gm__ uint8_t* yGm)
    {
        if (modKind == 2) {
            uint32_t p32[NW];
            p32[0] = static_cast<uint32_t>(q0);
            p32[1] = static_cast<uint32_t>(q0 >> 32);
            p32[2] = static_cast<uint32_t>(q1);
            p32[3] = static_cast<uint32_t>(q1 >> 32);
            RedInitStepLut32(u, p32);
        }

#pragma unroll 1
        for (int32_t tIdx = 0; tIdx < numTiles; ++tIdx) {
            const Tile128Ctx ctx = BeginTile128(u, tIdx, coreRows);
            if (modKind == 0) {
                RedDeinterleaveAndPrefetch128<false>(
                    vaTbl, ctx.buf, ctx.curRows, tIdx, numTiles, coreRows, tGm, ctx.inSlot, ctx.ev, false);
                RedPVshl0Copy16(u.V(608), u.V(128), 32U, 1U, 1U, 8U, 8U);
                RedInterleaveOut128(vaTbl, ctx.buf, ctx.curRows, tIdx, ctx.ev);
            } else {
                RedReduceStepLut32Tile(
                    u, vaTbl, ctx.buf, ctx.curRows, tIdx, numTiles, coreRows, tGm, ctx.inSlot, ctx.ev);
            }
            FinishTile128<false>(yGm, ctx, tIdx, numTiles, false);
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void InitVaTables128(
        RedPtr vaTbl, RedPtr in0, RedPtr in1, RedPtr lo, RedPtr hi, RedPtr ySoa, RedPtr out0, RedPtr out1)
    {
        const uint64_t loA = reinterpret_cast<uint64_t>(lo.p);
        const uint64_t hiA = reinterpret_cast<uint64_t>(hi.p);
        const uint64_t ySoaA = reinterpret_cast<uint64_t>(ySoa.p);
        const uint64_t inA[2] = {reinterpret_cast<uint64_t>(in0.p), reinterpret_cast<uint64_t>(in1.p)};
        const uint64_t outA[2] = {reinterpret_cast<uint64_t>(out0.p), reinterpret_cast<uint64_t>(out1.p)};

#pragma unroll 1
        for (int32_t b = 0; b < 2; ++b) {
            const RedPtr dTbl = vaTbl.V(b);
            const RedPtr iTbl = vaTbl.V(2 + b);
#pragma unroll 1
            for (int32_t c = 0; c < 4; ++c) {
                const uint64_t pLo = loA + static_cast<uint64_t>(c) * 2048ULL;
                const uint64_t pHi = hiA + static_cast<uint64_t>(c) * 2048ULL;
                UbStoreVaEntry(dTbl, 0, 2 * c, pLo);
                UbStoreVaEntry(dTbl, 0, 2 * c + 1, pLo + 32ULL);
                UbStoreVaEntry(dTbl, 0, 8 + 2 * c, pHi);
                UbStoreVaEntry(dTbl, 0, 8 + 2 * c + 1, pHi + 32ULL);
                const uint64_t pY = ySoaA + static_cast<uint64_t>(c) * 2048ULL;
                UbStoreVaEntry(iTbl, 16, c, pY);
                UbStoreVaEntry(iTbl, 16, 4 + c, pY + 32ULL);
                UbStoreVaEntry(iTbl, 16, 8 + c, pY + 64ULL);
                UbStoreVaEntry(iTbl, 16, 12 + c, pY + 96ULL);
            }
#pragma unroll 1
            for (int32_t k = 0; k < 8; ++k) {
                UbStoreVaEntry(dTbl, 16, k, inA[b] + static_cast<uint64_t>(2 * k) * 32ULL);
                UbStoreVaEntry(dTbl, 16, 8 + k, inA[b] + static_cast<uint64_t>(2 * k + 1) * 32ULL);
                UbStoreVaEntry(iTbl, 0, 2 * k, outA[b] + static_cast<uint64_t>(k) * 32ULL);
                UbStoreVaEntry(iTbl, 0, 2 * k + 1, outA[b] + static_cast<uint64_t>(8 + k) * 32ULL);
            }
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void RunB32CycloComputeWaves(RedPtr u)
    {
        const BinaryRepeatParams binCont{1, 1, 1, 8, 8, 8};
        const RedPtr lo = u.V(128);
        const RedPtr car = u.V(160);
        const RedPtr yOr = u.V(160);
        const RedPtr mask1 = u.V(192);
        const RedPtr zeroV = u.V(200);
        const RedPtr yAnd = u.V(209);
        const RedPtr hi = u.V(257);
        const RedPtr shrFin = u.V(289);
        const RedPtr mid = u.V(289);
        const RedPtr shr = u.V(576);
        const RedPtr tOr = u.V(608);
        const RedPtr ySoa = u.V(608);
        const RedPtr tAnd = u.V(641);
        const RedPtr lsb = u.V(673);
        const RedPtr neg = u.V(682);

        UbVshr32(shr, hi, 1U, 32U);
        UbVand(lsb, hi, mask1, 8U, binCont);
        UbVshl32(car, hi.V(8), 31U, 24U);
        PipeBarrier<PIPE_V>();

        UbVor(shrFin, shr, car, 24U, binCont);
        RedPVshl0Copy16(shrFin.V(24), shr.V(24), 8U, 1U, 1U, 8U, 8U);
        UbVsub32(neg, zeroV, lsb, 8U);
        PipeBarrier<PIPE_V>();

        UbVor(tOr, lo, shrFin, 32U, binCont);
        UbVand(tAnd, lo, shrFin, 32U, binCont);
        PipeBarrier<PIPE_V>();

        UbVsub16(mid, tOr, tAnd, 32U, binCont);
        PipeBarrier<PIPE_V>();

#pragma unroll
        for (int32_t w = 0; w < 4; ++w) {
            UbVor(yOr.V(w * 8), mid.V(w * 8), neg, 8U, binCont);
            UbVand(yAnd.V(w * 8), mid.V(w * 8), neg, 8U, binCont);
        }
        PipeBarrier<PIPE_V>();

        UbVsub16(ySoa, yOr, yAnd, 32U, binCont);
    }

    static __aicore__ __attribute__((always_inline)) inline void RunB32CycloTile(
        RedPtr u, RedPtr vaTbl, int32_t buf, int32_t curRows, int32_t tIdx, int32_t numTiles, int64_t coreRows,
        __gm__ uint8_t* tGm, RedPtr inSlot, event_t ev, bool aligned32)
    {
        RedDeinterleaveAndPrefetch128<true>(vaTbl, buf, curRows, tIdx, numTiles, coreRows, tGm, inSlot, ev, aligned32);
        RunB32CycloComputeWaves(u);
        RedInterleaveOut128(vaTbl, buf, curRows, tIdx, ev);
    }
};

} // namespace NsGf2Poly

#endif
