/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_GF2_POLY_M8_SINGLE_HPP
#define CANN_CRYPTO_GF2_POLY_M8_SINGLE_HPP

#include "gf2_poly_m8_core.hpp"
#include "gf2_poly_m8_tiny.hpp"

namespace NsGf2Poly {

// Direct-UB 32-byte aligned single-tile kernel for m=8 batches fitting in one UB pass per core.
template <int32_t MODE>
class Gf2PolyM8SingleTile {
public:
    __aicore__ inline Gf2PolyM8SingleTile() {}

    __aicore__ __attribute__((always_inline)) inline void Init(
        GM_ADDR a, GM_ADDR b, GM_ADDR t, GM_ADDR modPoly, GM_ADDR y, const Gf2PolyTilingData* td)
    {
        M8CoreSession sess;
        if (!sess.Init(td)) {
            return;
        }
        if constexpr (MODE == OP_MODE_REDUCE) {
            RunSingleReduce(
                sess.u0, (__gm__ uint8_t*)t + sess.startRow * 2, (__gm__ uint8_t*)modPoly,
                (__gm__ uint8_t*)y + sess.startRow, sess.coreRows);
        } else {
            constexpr uint32_t outW = (MODE == OP_MODE_MUL) ? 2U : 1U;
            RunSingleMulOrMr(
                sess.u0, (__gm__ uint8_t*)a + sess.startRow, (__gm__ uint8_t*)b + sess.startRow,
                (__gm__ uint8_t*)modPoly, (__gm__ uint8_t*)y + sess.startRow * outW, sess.coreRows);
        }
    }

    __aicore__ inline void Process() {}

private:
    static __aicore__ __attribute__((always_inline)) inline void RunSingleReduceColdLut(
        M8Ptr outY0, M8Ptr inT0, M8Ptr u0, M8SfMulCtx& lctx, uint32_t pLo, uint8_t creps)
    {
        FinishM8LutZp(lctx, u0.V(256), u0.V(512), pLo);
        M8WaitMte2V<EVENT_ID0>();
        const M8Ptr a0 = u0.V(38);
        const M8Ptr a1 = u0.V(167);
        const M8Ptr b0 = u0.V(256);
        const M8Ptr b2 = u0.V(320);
        const M8Ptr b1 = u0.V(385);
        const M8Ptr c0 = u0.V(512);
        const M8Ptr c1 = u0.V(641);

        M8PAndRp16Gen<false>(b0, inT0, lctx.m00FF, creps);
        M8PVshr16(b1, inT0, 7U, creps);
        PipeBarrier<PIPE_V>();
        M8Reduce8LutCoreGen(a0, a1, b0, b1, b2, c0, c1, lctx, creps);
        M8PCastF16ToU8Z(outY0, c0, creps);
        PipeBarrier<PIPE_V>();
    }

    static __aicore__ __attribute__((always_inline)) inline void RunSingleReduceAligned(
        M8Ptr u0, __gm__ uint8_t* tPtr, __gm__ uint8_t* modGm, __gm__ uint8_t* yPtr, uint32_t alignedCur)
    {
        const M8Ptr modLocal = u0.V(4);
        const M8Ptr outY0 = u0.V(6);
        const M8Ptr inT0 = u0.V(576);

        M8RawGmToUbAlign8(modLocal, modGm, 2U);
        M8SetMte2S<EVENT_ID0>();
        M8FastGmToUb32(inT0, tPtr, alignedCur * 2U);
        M8SetMte2V<EVENT_ID0>();

        M8SfMulCtx lctx;
        PreInitM8LutMasksZp<false>(lctx, u0, 0, 2);
        M8WaitMte2S<EVENT_ID0>();
        const uint32_t pLo = static_cast<uint32_t>(M8LoadU8(modLocal, 0U));

        M8FactoredParams fp;
        DecodeM8Factored(pLo, fp);
        const uint8_t creps = M8CalcRepsMin2(alignedCur);

        if (__builtin_expect(fp.isFactored, 1)) {
            PipeBarrier<PIPE_V>();
            M8WaitMte2V<EVENT_ID0>();
            Reduce8FactoredSingle8K(outY0, inT0, lctx.m00FF, u0, fp, creps);
        } else {
            RunSingleReduceColdLut(outY0, inT0, u0, lctx, pLo, creps);
        }

        M8SyncVMte3<EVENT_ID0>();
        M8FastUbToGm32(yPtr, outY0, alignedCur);
    }

    static __aicore__ __attribute__((always_inline)) inline void RunSingleReduce(
        M8Ptr u0, __gm__ uint8_t* tPtr, __gm__ uint8_t* modGm, __gm__ uint8_t* yPtr, int64_t coreRows)
    {
        const bool ptrsOk = (((reinterpret_cast<uint64_t>(tPtr) | reinterpret_cast<uint64_t>(yPtr)) & 31ULL) == 0ULL);
        const uint32_t alignedCur = ptrsOk ? (static_cast<uint32_t>(coreRows) & ~31U) : 0U;
        if (alignedCur > 0U) {
            RunSingleReduceAligned(u0, tPtr, modGm, yPtr, alignedCur);
        }
        if (static_cast<int64_t>(alignedCur) < coreRows) {
            PipeBarrier<PIPE_ALL>();
            M8ScalarTail<OP_MODE_REDUCE>(
                u0.V(256), nullptr, nullptr, tPtr, modGm, yPtr, static_cast<int64_t>(alignedCur), coreRows);
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void RunSingleMulOrMrAligned(
        M8Ptr u0, __gm__ uint8_t* aPtr, __gm__ uint8_t* bPtr, __gm__ uint8_t* modGm, __gm__ uint8_t* yPtr,
        uint32_t alignedCur)
    {
        constexpr uint32_t outW = (MODE == OP_MODE_MUL) ? 2U : 1U;
        const uint8_t repsEven = static_cast<uint8_t>(((alignedCur + 255U) >> 8) << 1);
        const M8Ptr modLocal = u0.V(16);
        const M8Ptr inA0 = u0.V(18);
        const M8Ptr inB0 = u0.V(34);
        const M8Ptr outY0 = u0.V(50);

        if constexpr (MODE != OP_MODE_MUL) {
            M8RawGmToUbAlign8(modLocal, modGm, 2U);
            M8SetMte2S<EVENT_ID0>();
        }
        M8FastGmToUb32(inA0, aPtr, alignedCur);
        M8FastGmToUb32(inB0, bPtr, alignedCur);
        M8SetMte2V<EVENT_ID0>();

        M8SfMulCtx ctx;
        SetupM8SfMulMasksZp(ctx, u0);
        if constexpr (MODE != OP_MODE_MUL) {
            M8FinishSfMulLutSetup(ctx, u0, modLocal);
        } else {
            PipeBarrier<PIPE_V>();
        }
        M8WaitMte2V<EVENT_ID0>();
        M8CastPairU8ToS16<false>(u0, inA0, inB0, repsEven);

        if constexpr (MODE == OP_MODE_MUL) {
            Clmul8Sf7Zp<true, M8_S_VECS, 108, true>(outY0, u0, ctx, repsEven);
        } else {
            M8Clmul8AndLutReduceZp(outY0, u0, ctx, repsEven);
        }

        M8SyncVMte3<EVENT_ID0>();
        M8FastUbToGm32(yPtr, outY0, alignedCur * outW);
    }

    static __aicore__ __attribute__((always_inline)) inline void RunSingleMulOrMr(
        M8Ptr u0, __gm__ uint8_t* aPtr, __gm__ uint8_t* bPtr, __gm__ uint8_t* modGm, __gm__ uint8_t* yPtr,
        int64_t coreRows)
    {
        const bool ptrsOk =
            (((reinterpret_cast<uint64_t>(aPtr) | reinterpret_cast<uint64_t>(bPtr) | reinterpret_cast<uint64_t>(yPtr)) &
              31ULL) == 0ULL);
        const uint32_t alignedCur = ptrsOk ? (static_cast<uint32_t>(coreRows) & ~31U) : 0U;
        if (alignedCur > 0U) {
            RunSingleMulOrMrAligned(u0, aPtr, bPtr, modGm, yPtr, alignedCur);
        }
        if (static_cast<int64_t>(alignedCur) < coreRows) {
            PipeBarrier<PIPE_ALL>();
            M8ScalarTail<MODE>(u0.V(256), aPtr, bPtr, nullptr, modGm, yPtr, static_cast<int64_t>(alignedCur), coreRows);
        }
    }
};

// Shared tiled m=8 fused multiply-reduce driver with byte-aligned DMA and 256-entry uint16 LUT reduction.
static __aicore__ __attribute__((always_inline)) inline void M8RunTiledMulReduce(
    M8Ptr u0, __gm__ uint8_t* aGm, __gm__ uint8_t* bGm, __gm__ uint8_t* modGm, __gm__ uint8_t* yGm, int64_t coreRows,
    int32_t tileSpan)
{
    const M8Ptr modLocal = u0.V(16);
    const M8Ptr aIn = u0.V(18);
    const M8Ptr bIn = u0.V(34);
    const M8Ptr yOut = u0.V(50);

    M8RawGmToUbAlign8(modLocal, modGm, 2U);
    M8SetMte2S<EVENT_ID0>();

    M8SfMulCtx ctx;
    SetupM8SfMulMasksZp(ctx, u0);
    M8FinishSfMulLutSetup(ctx, u0, modLocal);

    int64_t done = 0;
#pragma unroll 1
    while (done < coreRows) {
        const uint32_t curRows = static_cast<uint32_t>((coreRows - done < tileSpan) ? (coreRows - done) : tileSpan);
        const uint8_t repsEven = static_cast<uint8_t>(((curRows + 255U) >> 8) << 1);
        M8RawGmToUbAlign8(aIn, aGm + done, curRows);
        M8RawGmToUbAlign8(bIn, bGm + done, curRows);
        M8SetMte2V<EVENT_ID0>();
        M8WaitMte2V<EVENT_ID0>();

        M8CastPairU8ToS16<true>(u0, aIn, bIn, repsEven);
        M8Clmul8AndLutReduceZp(yOut, u0, ctx, repsEven);

        M8SyncVMte3<EVENT_ID0>();
        M8RawUbToGmAlign8(yGm + done, yOut, curRows);
        M8SetMte3V<EVENT_ID0>();
        M8WaitMte3V<EVENT_ID0>();
        done += curRows;
    }
}

} // namespace NsGf2Poly

#endif
