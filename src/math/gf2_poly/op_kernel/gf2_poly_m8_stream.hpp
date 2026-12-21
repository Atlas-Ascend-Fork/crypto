/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_GF2_POLY_M8_STREAM_HPP
#define CANN_CRYPTO_GF2_POLY_M8_STREAM_HPP

#include "gf2_poly_m8_core.hpp"
#include "gf2_poly_m8_single.hpp"
#include "gf2_poly_m8_tiny.hpp"

namespace NsGf2Poly {

// Direct-UB 32-byte aligned software-pipelined and double-buffered streaming engine for large m=8 batches.
template <int32_t MODE>
class Gf2PolyM8 {
public:
    static constexpr int32_t TILE_ROWS_MUL = 41 * 128;
    static constexpr int32_t TILE_ROWS_MR = 32 * 128;
    static constexpr int32_t TILE_ROWS_RED = 52 * 128;
    static constexpr int32_t RED_S_VECS = 52;

    __aicore__ inline Gf2PolyM8() {}

    __aicore__ __attribute__((always_inline)) inline void Init(
        GM_ADDR a, GM_ADDR b, GM_ADDR t, GM_ADDR modPoly, GM_ADDR y, const Gf2PolyTilingData* td)
    {
        M8CoreSession sess;
        if (!sess.Init(td)) {
            return;
        }
        if constexpr (MODE == OP_MODE_MUL) {
            RunMul(
                sess.u0, (__gm__ uint8_t*)a + sess.startRow, (__gm__ uint8_t*)b + sess.startRow,
                (__gm__ uint8_t*)y + sess.startRow * 2, sess.coreRows);
        } else if constexpr (MODE == OP_MODE_MUL_REDUCE) {
            RunMulReduce(
                sess.u0, (__gm__ uint8_t*)a + sess.startRow, (__gm__ uint8_t*)b + sess.startRow,
                (__gm__ uint8_t*)modPoly, (__gm__ uint8_t*)y + sess.startRow, sess.coreRows,
                static_cast<int32_t>(td->ubTileRows));
        } else {
            RunReduce(
                sess.u0, (__gm__ uint8_t*)t + sess.startRow * 2, (__gm__ uint8_t*)modPoly,
                (__gm__ uint8_t*)y + sess.startRow, sess.coreRows);
        }
    }

    __aicore__ inline void Process() {}

private:
    struct M8StreamMulSlots {
        M8Ptr m1249, m4924, m2492;
        M8Ptr m49, m92, m24;
        M8Ptr aIn, bIn, yOut;
        M8ClmulSlots c;

        static __aicore__ __attribute__((always_inline)) inline M8StreamMulSlots Make(M8Ptr u0)
        {
            M8StreamMulSlots s;
            s.m1249 = u0.V(0);
            s.m4924 = u0.V(2);
            s.m2492 = u0.V(4);
            s.aIn = u0.V(6);
            s.bIn = u0.V(6).B(TILE_ROWS_MUL);
            s.yOut = u0.V(47);
            s.c = M8ClmulSlots::Make<41, 88>(u0);
            s.m49 = u0.V(718);
            s.m92 = u0.V(720);
            s.m24 = u0.V(722);
            return s;
        }
    };

    struct M8RedSlots {
        M8Ptr modLocal, yOut;
        M8Ptr a0, a1, a2;
        M8Ptr b0, b1, b2, b3;
        M8Ptr c0, c1;
        M8Ptr tIn0, tIn1;

        static __aicore__ __attribute__((always_inline)) inline M8RedSlots Make(M8Ptr u0)
        {
            M8RedSlots s;
            s.modLocal = u0.V(4);
            s.yOut = u0.V(6);
            s.a0 = u0.V(32);
            s.a2 = u0.V(84);
            s.a1 = u0.V(137);
            s.b0 = u0.V(256);
            s.b2 = u0.V(308);
            s.b1 = u0.V(361);
            s.b3 = u0.V(413);
            s.c0 = u0.V(512);
            s.tIn0 = u0.V(564);
            s.tIn1 = u0.V(616);
            s.c1 = u0.V(669);
            return s;
        }
    };

    struct M8RedTileStep {
        int32_t cur;
        int64_t processed;
        uint32_t curRows;
        uint8_t curReps;
        M8Ptr tIn;
    };

    // ---------------- Software-Pipelined 5,248-Row MUL ----------------
    static __aicore__ __attribute__((always_inline)) inline void RunMulPrologue(
        const M8StreamMulSlots& s, __gm__ uint8_t* aGm, __gm__ uint8_t* bGm, int64_t alignedRows, int32_t numTiles)
    {
        const uint32_t rows0 = static_cast<uint32_t>((alignedRows < TILE_ROWS_MUL) ? alignedRows : TILE_ROWS_MUL);
        const uint8_t reps0 = M8CalcRepsMin2(rows0);
        M8FastGmToUb32(s.aIn, aGm, rows0);
        M8FastGmToUb32(s.bIn, bGm, rows0);
        M8SetMte2V<EVENT_ID0>();

        M8PDup16(s.m49, static_cast<int16_t>(0x0049), 2U);
        M8PDup16(s.m92, static_cast<int16_t>(0x0092), 2U);
        M8PDup16(s.m24, static_cast<int16_t>(0x0024), 2U);
        M8PDup16(s.m1249, static_cast<int16_t>(0x1249), 2U);
        M8PDup16(s.m4924, static_cast<int16_t>(0x4924), 2U);
        M8PDup16(s.m2492, static_cast<int16_t>(0x2492), 2U);
        PipeBarrier<PIPE_V>();

        M8WaitMte2V<EVENT_ID0>();
        M8PCastU8ToF16(s.c.b4, s.aIn, reps0);
        M8PCastU8ToF16(s.c.b5, s.bIn, reps0);
        PipeBarrier<PIPE_V>();

        if (numTiles > 1) {
            const int64_t rem1 = alignedRows - TILE_ROWS_MUL;
            const uint32_t rows1 = static_cast<uint32_t>((rem1 < TILE_ROWS_MUL) ? rem1 : TILE_ROWS_MUL);
            M8SyncVMte2<EVENT_ID0>();
            M8FastGmToUb32(s.aIn, aGm + TILE_ROWS_MUL, rows1);
            M8FastGmToUb32(s.bIn, bGm + TILE_ROWS_MUL, rows1);
            M8SetMte2V<EVENT_ID0>();
        }

        M8PCastF16ToS16R(s.c.c1, s.c.b4, reps0);
        M8PCastF16ToS16R(s.c.c2, s.c.b5, reps0);
        PipeBarrier<PIPE_V>();
    }

    static __aicore__ __attribute__((always_inline)) inline void RunMulTileWavesAToD(
        const M8StreamMulSlots& s, __gm__ uint8_t* yGm, int32_t i, int64_t processed, uint8_t curReps)
    {
        constexpr uint8_t fullReps = 41U;
        const BinaryRepeatParams binCont{1, 1, 1, 8, 8, 8};

        M8PAndRp16Gen<true>(s.c.b0, s.c.c1, s.m49, curReps);
        M8PAndRp16Gen<false>(s.c.b1, s.c.c2, s.m49, curReps);
        M8PAndRp16Gen<true>(s.c.b2, s.c.c1, s.m92, curReps);
        M8PAndRp16Gen<false>(s.c.b3, s.c.c2, s.m92, curReps);
        M8PAndRp16Gen<true>(s.c.b4, s.c.c1, s.m24, curReps);
        M8PAndRp16Gen<false>(s.c.b5, s.c.c2, s.m24, curReps);
        if (i > 0) {
            if (i > 1) {
                M8WaitMte3V<EVENT_ID0>();
            }
            M8PVor(s.yOut, s.c.c0, s.c.c3, fullReps, binCont);
        }
        PipeBarrier<PIPE_V>();

        if (i > 0) {
            M8SyncVMte3<EVENT_ID0>();
            M8FastUbToGm32(yGm + (processed - TILE_ROWS_MUL) * 2, s.yOut, static_cast<uint32_t>(TILE_ROWS_MUL) * 2U);
            M8SetMte3V<EVENT_ID0>();
        }

        M8Clmul9ProductsWave(s.c, curReps);

        M8PVadd16(s.c.b0, s.c.c1, s.c.c2, curReps);
        M8PVadd16(s.c.b1, s.c.c3, s.c.c4, curReps);
        M8PVadd16(s.c.b2, s.c.a1, s.c.a2, curReps);
        M8PAndRp16Gen<false>(s.c.b3, s.c.c0, s.m2492, curReps);
        PipeBarrier<PIPE_V>();

        M8PVadd16(s.c.c0, s.c.a3, s.c.b0, curReps);
        M8PVadd16(s.c.c1, s.c.a0, s.c.b1, curReps);
        M8PVadd16(s.c.a1, s.c.b2, s.c.b3, curReps);
        PipeBarrier<PIPE_V>();
    }

    static __aicore__ __attribute__((always_inline)) inline void RunMulTileWavesEToF(
        const M8StreamMulSlots& s, __gm__ uint8_t* aGm, __gm__ uint8_t* bGm, int32_t i, int32_t numTiles,
        int64_t processed, int64_t alignedRows, uint8_t curReps)
    {
        constexpr uint8_t fullReps = 41U;
        const BinaryRepeatParams binCont{1, 1, 1, 8, 8, 8};
        const bool hasNext = (i + 1 < numTiles);
        uint8_t nextReps = fullReps;
        if (hasNext) {
            const int64_t nextOff = processed + TILE_ROWS_MUL;
            const int64_t remNext = alignedRows - nextOff;
            const uint32_t nextRows = static_cast<uint32_t>((remNext < TILE_ROWS_MUL) ? remNext : TILE_ROWS_MUL);
            nextReps = M8CalcRepsMin2(nextRows);
            M8WaitMte2V<EVENT_ID0>();
        }
        M8PAndRp16Gen<false>(s.c.b0, s.c.c0, s.m1249, curReps);
        M8PAndRp16Gen<true>(s.c.b1, s.c.c1, s.m4924, curReps);
        if (hasNext) {
            M8PCastU8ToF16(s.c.b4, s.aIn, nextReps);
            M8PCastU8ToF16(s.c.b5, s.bIn, nextReps);
        }
        M8PAndRp16Gen<true>(s.c.c3, s.c.a1, s.m2492, curReps);
        PipeBarrier<PIPE_V>();

        if (i + 2 < numTiles) {
            const int64_t next2Off = processed + static_cast<int64_t>(TILE_ROWS_MUL) * 2;
            const int64_t rem2 = alignedRows - next2Off;
            const uint32_t next2Rows = static_cast<uint32_t>((rem2 < TILE_ROWS_MUL) ? rem2 : TILE_ROWS_MUL);
            M8SyncVMte2<EVENT_ID0>();
            M8FastGmToUb32(s.aIn, aGm + next2Off, next2Rows);
            M8FastGmToUb32(s.bIn, bGm + next2Off, next2Rows);
            M8SetMte2V<EVENT_ID0>();
        }

        M8PVor(s.c.c0, s.c.b0, s.c.b1, curReps, binCont);
        if (hasNext) {
            M8PCastF16ToS16R(s.c.c1, s.c.b4, nextReps);
            M8PCastF16ToS16R(s.c.c2, s.c.b5, nextReps);
        }
        PipeBarrier<PIPE_V>();
    }

    static __aicore__ __attribute__((always_inline)) inline void RunMulAligned(
        M8Ptr u0, __gm__ uint8_t* aGm, __gm__ uint8_t* bGm, __gm__ uint8_t* yGm, int64_t alignedRows)
    {
        const int32_t numTiles = static_cast<int32_t>((alignedRows + TILE_ROWS_MUL - 1) / TILE_ROWS_MUL);
        const BinaryRepeatParams binCont{1, 1, 1, 8, 8, 8};
        const M8StreamMulSlots s = M8StreamMulSlots::Make(u0);

        RunMulPrologue(s, aGm, bGm, alignedRows, numTiles);

#pragma unroll 1
        for (int32_t i = 0; i < numTiles; ++i) {
            const int64_t processed = static_cast<int64_t>(i) * TILE_ROWS_MUL;
            const int64_t rem = alignedRows - processed;
            const uint32_t curRows = static_cast<uint32_t>((rem < TILE_ROWS_MUL) ? rem : TILE_ROWS_MUL);
            const uint8_t curReps = M8CalcRepsMin2(curRows);
            RunMulTileWavesAToD(s, yGm, i, processed, curReps);
            RunMulTileWavesEToF(s, aGm, bGm, i, numTiles, processed, alignedRows, curReps);
        }

        const int64_t lastOff = static_cast<int64_t>(numTiles - 1) * TILE_ROWS_MUL;
        const uint32_t lastRows = static_cast<uint32_t>(alignedRows - lastOff);
        const uint8_t lastReps = M8CalcRepsMin2(lastRows);
        if (numTiles > 1) {
            M8WaitMte3V<EVENT_ID0>();
        }
        M8PVor(s.yOut, s.c.c0, s.c.c3, lastReps, binCont);
        PipeBarrier<PIPE_V>();
        M8SyncVMte3<EVENT_ID0>();
        M8FastUbToGm32(yGm + lastOff * 2, s.yOut, lastRows * 2U);
    }

    static __aicore__ __attribute__((always_inline)) inline void RunMul(
        M8Ptr u0, __gm__ uint8_t* aGm, __gm__ uint8_t* bGm, __gm__ uint8_t* yGm, int64_t coreRows)
    {
        const bool ptrsOk =
            (((reinterpret_cast<uint64_t>(aGm) | reinterpret_cast<uint64_t>(bGm) | reinterpret_cast<uint64_t>(yGm)) &
              31ULL) == 0ULL);
        const int64_t alignedRows = ptrsOk ? (coreRows & ~31LL) : 0LL;
        if (alignedRows > 0) {
            RunMulAligned(u0, aGm, bGm, yGm, alignedRows);
        }
        if (alignedRows < coreRows) {
            PipeBarrier<PIPE_ALL>();
            M8ScalarTail<OP_MODE_MUL>(u0.V(256), aGm, bGm, nullptr, nullptr, yGm, alignedRows, coreRows);
        }
    }

    // ---------------- Double-Buffered 6,656-Row REDUCE ----------------
    static __aicore__ __attribute__((always_inline)) inline M8RedTileStep AcquireRedTile(
        const M8RedSlots& s, int32_t i, int64_t alignedRows)
    {
        M8RedTileStep st;
        st.cur = i & 1;
        st.processed = static_cast<int64_t>(i) * TILE_ROWS_RED;
        const int64_t rem = alignedRows - st.processed;
        st.curRows = static_cast<uint32_t>((rem < TILE_ROWS_RED) ? rem : TILE_ROWS_RED);
        st.curReps = M8CalcRepsMin2(st.curRows);
        if (st.cur == 0) {
            st.tIn = s.tIn0;
            M8WaitMte2V<EVENT_ID0>();
        } else {
            st.tIn = s.tIn1;
            M8WaitMte2V<EVENT_ID1>();
        }
        return st;
    }

    static __aicore__ __attribute__((always_inline)) inline void PrefetchRedNext2(
        const M8RedTileStep& st, __gm__ uint8_t* tGm, int32_t i, int32_t numTiles, int64_t alignedRows)
    {
        if (i + 2 >= numTiles) {
            return;
        }
        const int64_t next2Off = st.processed + static_cast<int64_t>(TILE_ROWS_RED) * 2;
        const int64_t rem2 = alignedRows - next2Off;
        const uint32_t next2Rows = static_cast<uint32_t>((rem2 < TILE_ROWS_RED) ? rem2 : TILE_ROWS_RED);
        if (st.cur == 0) {
            M8SyncVMte2<EVENT_ID0>();
            M8FastGmToUb32(st.tIn, tGm + next2Off * 2, next2Rows * 2U);
            M8SetMte2V<EVENT_ID0>();
        } else {
            M8SyncVMte2<EVENT_ID1>();
            M8FastGmToUb32(st.tIn, tGm + next2Off * 2, next2Rows * 2U);
            M8SetMte2V<EVENT_ID1>();
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void RunReduceFactoredTile(
        const M8RedSlots& s, __gm__ uint8_t* tGm, __gm__ uint8_t* yGm, const M8SfMulCtx& lctx,
        const M8FactoredParams& fp, int32_t i, int32_t numTiles, int64_t alignedRows)
    {
        constexpr uint8_t fullReps = 52U;
        const BinaryRepeatParams binCont{1, 1, 1, 8, 8, 8};
        const M8RedTileStep st = AcquireRedTile(s, i, alignedRows);

        M8FactoredWaves1To2<false>(s.a0, s.a1, s.b0, s.b1, s.b2, s.b3, s.c0, s.c1, st.tIn, fp, st.curReps);

        M8PVsub16(s.b0, s.a0, s.a1, st.curReps);
        M8PVsub16(s.b1, s.c0, s.c1, st.curReps);
        if (i > 0) {
            M8PAndRp16Gen<false>(s.b2, s.a2, lctx.m00FF, fullReps);
        }
        PipeBarrier<PIPE_V>();

        M8PVor(s.a0, s.b0, s.b1, st.curReps, binCont);
        M8PVand(s.a1, s.b0, s.b1, st.curReps, binCont);
        if (i > 0) {
            M8PCastS16ToF16(s.c0, s.b2, fullReps);
        }
        PipeBarrier<PIPE_V>();

        M8PVsub16(s.c1, s.a0, s.a1, st.curReps);
        PipeBarrier<PIPE_V>();

        M8PVshl16(s.b0, s.c1, fp.a, st.curReps);
        if (i > 0) {
            if (i > 1) {
                M8WaitMte3V<EVENT_ID0>();
            }
            M8PCastF16ToU8Z(s.yOut, s.c0, fullReps);
        }
        PipeBarrier<PIPE_V>();

        if (i > 0) {
            M8SyncVMte3<EVENT_ID0>();
            M8FastUbToGm32(yGm + (st.processed - TILE_ROWS_RED), s.yOut, static_cast<uint32_t>(TILE_ROWS_RED));
            M8SetMte3V<EVENT_ID0>();
        }

        M8FactoredWaves7To9(s.a0, s.a1, s.a2, s.b0, s.b1, s.c1, st.tIn, fp.b, st.curReps);
        PrefetchRedNext2(st, tGm, i, numTiles, alignedRows);
        M8FactoredWaves10To12(s.a2, s.a0, s.a1, s.a2, s.b1, s.c0, s.c1, st.curReps);
    }

    static __aicore__ __attribute__((always_inline)) inline void RunReduceFactoredPath(
        const M8RedSlots& s, __gm__ uint8_t* tGm, __gm__ uint8_t* yGm, const M8SfMulCtx& lctx,
        const M8FactoredParams& fp, int32_t numTiles, int64_t alignedRows)
    {
        PipeBarrier<PIPE_V>();
#pragma unroll 1
        for (int32_t i = 0; i < numTiles; ++i) {
            RunReduceFactoredTile(s, tGm, yGm, lctx, fp, i, numTiles, alignedRows);
        }

        const int64_t lastOff = static_cast<int64_t>(numTiles - 1) * TILE_ROWS_RED;
        const uint32_t lastRows = static_cast<uint32_t>(alignedRows - lastOff);
        const uint8_t lastReps = M8CalcRepsMin2(lastRows);
        M8PAndRp16Gen<false>(s.b2, s.a2, lctx.m00FF, lastReps);
        PipeBarrier<PIPE_V>();
        M8PCastS16ToF16(s.c0, s.b2, lastReps);
        PipeBarrier<PIPE_V>();
        if (numTiles > 1) {
            M8WaitMte3V<EVENT_ID0>();
        }
        M8PCastF16ToU8Z(s.yOut, s.c0, lastReps);
        PipeBarrier<PIPE_V>();
        M8SyncVMte3<EVENT_ID0>();
        M8FastUbToGm32(yGm + lastOff, s.yOut, lastRows);
    }

    static __aicore__ __attribute__((always_inline)) inline void RunReduceColdLutPath(
        const M8RedSlots& s, M8Ptr u0, __gm__ uint8_t* tGm, __gm__ uint8_t* yGm, M8SfMulCtx& lctx, uint32_t pLo,
        int32_t numTiles, int64_t alignedRows)
    {
        FinishM8LutZp(lctx, u0.V(256), u0.V(512), pLo);
#pragma unroll 1
        for (int32_t i = 0; i < numTiles; ++i) {
            const M8RedTileStep st = AcquireRedTile(s, i, alignedRows);
            M8PAndRp16Gen<false>(s.b0, st.tIn, lctx.m00FF, st.curReps);
            M8PVshr16(s.b1, st.tIn, 7U, st.curReps);
            PipeBarrier<PIPE_V>();

            PrefetchRedNext2(st, tGm, i, numTiles, alignedRows);
            M8Reduce8LutCoreGen(s.a0, s.a1, s.b0, s.b1, s.b2, s.c0, s.c1, lctx, st.curReps);

            if (i > 0) {
                M8WaitMte3V<EVENT_ID0>();
            }
            M8PCastF16ToU8Z(s.yOut, s.c0, st.curReps);
            PipeBarrier<PIPE_V>();
            M8SyncVMte3<EVENT_ID0>();
            M8FastUbToGm32(yGm + st.processed, s.yOut, st.curRows);
            if (i + 1 < numTiles) {
                M8SetMte3V<EVENT_ID0>();
            }
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void RunReduceAligned(
        M8Ptr u0, __gm__ uint8_t* tGm, __gm__ uint8_t* modGm, __gm__ uint8_t* yGm, int64_t alignedRows)
    {
        const int32_t numTiles = static_cast<int32_t>((alignedRows + TILE_ROWS_RED - 1) / TILE_ROWS_RED);
        const M8RedSlots s = M8RedSlots::Make(u0);

        M8RawGmToUbAlign8(s.modLocal, modGm, 2U);
        M8SetMte2S<EVENT_ID0>();

        const uint32_t rows0 = static_cast<uint32_t>((alignedRows < TILE_ROWS_RED) ? alignedRows : TILE_ROWS_RED);
        M8FastGmToUb32(s.tIn0, tGm, rows0 * 2U);
        M8SetMte2V<EVENT_ID0>();
        if (numTiles > 1) {
            const int64_t rem1 = alignedRows - TILE_ROWS_RED;
            const uint32_t rows1 = static_cast<uint32_t>((rem1 < TILE_ROWS_RED) ? rem1 : TILE_ROWS_RED);
            M8FastGmToUb32(s.tIn1, tGm + TILE_ROWS_RED * 2, rows1 * 2U);
            M8SetMte2V<EVENT_ID1>();
        }

        M8SfMulCtx lctx;
        PreInitM8LutMasksZp<false>(lctx, u0, 0, 2);
        M8WaitMte2S<EVENT_ID0>();
        const uint32_t pLo = static_cast<uint32_t>(M8LoadU8(s.modLocal, 0U));

        M8FactoredParams fp;
        DecodeM8Factored(pLo, fp);

        if (__builtin_expect(fp.isFactored, 1)) {
            RunReduceFactoredPath(s, tGm, yGm, lctx, fp, numTiles, alignedRows);
        } else {
            RunReduceColdLutPath(s, u0, tGm, yGm, lctx, pLo, numTiles, alignedRows);
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void RunReduce(
        M8Ptr u0, __gm__ uint8_t* tGm, __gm__ uint8_t* modGm, __gm__ uint8_t* yGm, int64_t coreRows)
    {
        const bool ptrsOk = (((reinterpret_cast<uint64_t>(tGm) | reinterpret_cast<uint64_t>(yGm)) & 31ULL) == 0ULL);
        const int64_t alignedRows = ptrsOk ? (coreRows & ~31LL) : 0LL;
        if (alignedRows > 0) {
            RunReduceAligned(u0, tGm, modGm, yGm, alignedRows);
        }
        if (alignedRows < coreRows) {
            PipeBarrier<PIPE_ALL>();
            M8ScalarTail<OP_MODE_REDUCE>(u0.V(256), nullptr, nullptr, tGm, modGm, yGm, alignedRows, coreRows);
        }
    }

    // ---------------- Streaming MUL_REDUCE ----------------
    static __aicore__ __attribute__((always_inline)) inline void RunMulReduce(
        M8Ptr u0, __gm__ uint8_t* aGm, __gm__ uint8_t* bGm, __gm__ uint8_t* modGm, __gm__ uint8_t* yGm,
        int64_t coreRows, int32_t reqTile)
    {
        const int32_t tileSpan = (reqTile > TILE_ROWS_MR) ? TILE_ROWS_MR : reqTile;
        M8RunTiledMulReduce(u0, aGm, bGm, modGm, yGm, coreRows, tileSpan);
    }
};

} // namespace NsGf2Poly

#endif
