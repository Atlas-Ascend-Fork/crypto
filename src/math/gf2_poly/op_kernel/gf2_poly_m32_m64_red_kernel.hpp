/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_GF2_POLY_M32_M64_RED_KERNEL_HPP
#define CANN_CRYPTO_GF2_POLY_M32_M64_RED_KERNEL_HPP

#include "gf2_poly_m32_m64_clmul32.hpp"
#include "gf2_poly_m32_m64_lut.hpp"
#include "gf2_poly_m32_m64_reduce.hpp"
#include "gf2_poly_m32_m64_mul_mr.hpp"

namespace NsGf2Poly {

// Partial specialization: m=32 (NW == 1) and m=64 (NW == 2) standalone double-width modular reduction engine.
template <int32_t NW>
class Gf2PolyM32_64<NW, OP_MODE_REDUCE> {
public:
    static constexpr int32_t W_BYTES = NW * 4;
    static constexpr int32_t T_BYTES = 2 * W_BYTES;

    static constexpr int32_t RED_TILE = (NW == 1) ? 1408 : 1024;
    static constexpr int32_t S_RED = (NW == 1) ? 1472 : 1088;

    static constexpr int32_t VA_TBL_VEC = 248;
    static constexpr int32_t T0_VEC = 512;
    static constexpr int32_t T1_VEC = 576;
    static constexpr int32_t Y0_VEC = (NW == 1) ? 620 : 640;
    static constexpr int32_t Y1_VEC = (NW == 1) ? 652 : 672;
    static constexpr int32_t CONST_VEC = (NW == 1) ? 674 : 704;
    static constexpr int32_t LUT_VEC = (NW == 1) ? 718 : 722;
    static constexpr int32_t MOD_VEC = (NW == 1) ? 734 : 724;
    static constexpr uint32_t TOTAL_UB_BYTES = static_cast<uint32_t>((MOD_VEC + 1) * 256);

    static_assert((CONST_VEC & 1) == 0, "CONST_VEC must be even");
    static_assert(TOTAL_UB_BYTES <= 188416U, "m=32/m=64 reduce UB budget <= 184.0 KiB");

    __aicore__ inline Gf2PolyM32_64() {}

    __aicore__ inline void Init(
        GM_ADDR /*a*/, GM_ADDR /*b*/, GM_ADDR t, GM_ADDR modPoly, GM_ADDR y, const Gf2PolyTilingData* td)
    {
        RunReduce(t, modPoly, y, td);
    }

    __aicore__ inline void Process() {}

private:
    static __aicore__ __attribute__((always_inline)) inline void InitReduce64VaTable(
        DetailM32M64::SwBuf ub0, DetailM32M64::SwBuf bVa)
    {
        DetailM32M64::SwStoreVaDeint4xDst(bVa, 0 * 32, reinterpret_cast<uint64_t>(ub0.p), S_RED);
        DetailM32M64::SwStoreVaInt2xSrcFromDeint4x(
            bVa, 3 * 32, reinterpret_cast<uint64_t>(ub0.p + 0 * S_RED), reinterpret_cast<uint64_t>(ub0.p + 1 * S_RED));
#pragma unroll 1
        for (int32_t s = 0; s < 2; ++s) {
            DetailM32M64::SwStoreVaDeint4xSrc(
                bVa, (1 + s) * 32, reinterpret_cast<uint64_t>(ub0.p + (T0_VEC + s * 64) * 64));
            DetailM32M64::SwStoreVaInt2xDst(
                bVa, (4 + s) * 32, reinterpret_cast<uint64_t>(ub0.p + (Y0_VEC + s * 32) * 64));
        }
        SetFlag<HardEvent::S_V>(EVENT_ID1);
    }

    static __aicore__ __attribute__((always_inline)) inline int32_t ClassifyReduceModulus(
        DetailM32M64::SwBuf ub0, uint32_t (&p32)[NW], uint64_t& p64)
    {
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        if constexpr (NW == 1) {
            p32[0] = DetailM32M64::SwLoadU32(ub0, MOD_VEC * 64, 0U);
        } else {
            p64 = DetailM32M64::SwLoadU64(ub0, MOD_VEC * 64, 0U);
            p32[0] = static_cast<uint32_t>(p64);
            p32[1] = static_cast<uint32_t>(p64 >> 32);
        }
        bool anyNonZero = false;
        bool allOnes = true;
        for (int32_t wIdx = 0; wIdx < NW; ++wIdx) {
            if (p32[wIdx] != 0U) {
                anyNonZero = true;
            }
            if (p32[wIdx] != 0xFFFFFFFFU) {
                allOnes = false;
            }
        }
        return (!anyNonZero) ? 0 : (allOnes ? 3 : 2);
    }

    static __aicore__ __attribute__((always_inline)) inline void SetupReduceLutOrMasks(
        DetailM32M64::SwBuf ub0, const uint32_t (&p32)[NW], uint64_t p64, int32_t redKind)
    {
        if (redKind == 2) {
            if constexpr (NW == 1) {
                PipeBarrier<PIPE_V>();
                DetailM32M64::SwDup32(ub0.At(CONST_VEC * 64), 0, static_cast<int32_t>(0x000003FC), 24U);
                PipeBarrier<PIPE_V>();
                DetailM32M64::SwInitFullLutCompact<1>(ub0, LUT_VEC * 64, ub0, ub0.At(256 * 64), p32, EVENT_ID0);
            } else {
                PipeBarrier<PIPE_V>();
                DetailM32M64::SwInitNibbleLut64(ub0, LUT_VEC * 64, p64, EVENT_ID0);
            }
        } else {
            PipeBarrier<PIPE_V>();
        }
        if constexpr (NW == 2) {
            WaitFlag<HardEvent::S_V>(EVENT_ID1);
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void ReduceCyclo64AllOnes(
        DetailM32M64::SwBuf bSb0, DetailM32M64::SwBuf bSb1, DetailM32M64::SwBuf bConst, uint8_t reps)
    {
        constexpr int32_t S = S_RED;
        SetMaskNorm();
        SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
        DetailM32M64::SwAndRep0(bSb1, 0 * S, bSb0, 2 * S, bConst, 64, reps);
        DetailM32M64::SwShr32(bSb1, 1 * S, bSb0, 2 * S, 1U, reps);
        DetailM32M64::SwShl32(bSb1, 2 * S, bSb0, 3 * S, 31U, reps);
        DetailM32M64::SwShr32(bSb1, 4 * S, bSb0, 3 * S, 1U, reps);
        PipeBarrier<PIPE_V>();
        DetailM32M64::SwMuls32(bSb0, 4 * S, bSb1, 0 * S, -1, reps);
        DetailM32M64::SwOr(bSb0, 3 * S, bSb1, 1 * S, bSb1, 2 * S, reps);
        DetailM32M64::SwOr(bSb0, 2 * S, bSb1, 4 * S, bSb1, 4 * S, reps);
        PipeBarrier<PIPE_V>();
        DetailM32M64::SwOr(bSb1, 0 * S, bSb0, 0 * S, bSb0, 3 * S, reps);
        DetailM32M64::SwAnd(bSb1, 1 * S, bSb0, 0 * S, bSb0, 3 * S, reps);
        DetailM32M64::SwOr(bSb1, 2 * S, bSb0, 1 * S, bSb0, 2 * S, reps);
        DetailM32M64::SwAnd(bSb1, 3 * S, bSb0, 1 * S, bSb0, 2 * S, reps);
        PipeBarrier<PIPE_V>();
        DetailM32M64::SwSub16(bSb0, 1 * S, bSb1, 0 * S, bSb1, 1 * S, reps);
        DetailM32M64::SwSub16(bSb0, 3 * S, bSb1, 2 * S, bSb1, 3 * S, reps);
        PipeBarrier<PIPE_V>();
        DetailM32M64::SwOr(bSb1, 0 * S, bSb0, 1 * S, bSb0, 4 * S, reps);
        DetailM32M64::SwAnd(bSb1, 1 * S, bSb0, 1 * S, bSb0, 4 * S, reps);
        DetailM32M64::SwOr(bSb1, 2 * S, bSb0, 3 * S, bSb0, 4 * S, reps);
        DetailM32M64::SwAnd(bSb1, 3 * S, bSb0, 3 * S, bSb0, 4 * S, reps);
        PipeBarrier<PIPE_V>();
        DetailM32M64::SwSub16(bSb0, 0 * S, bSb1, 0 * S, bSb1, 1 * S, reps);
        DetailM32M64::SwSub16(bSb0, 1 * S, bSb1, 2 * S, bSb1, 3 * S, reps);
        PipeBarrier<PIPE_V>();
    }

    static __aicore__ __attribute__((always_inline)) inline void RunReduce64Tile(
        DetailM32M64::SwBuf ub0, int32_t redKind, int32_t tileIdx, const DetailM32M64::SwTileStep& st)
    {
        const DetailM32M64::SwBuf bSb1 = ub0.At(256 * 64);
        const DetailM32M64::SwBuf bConst = ub0.At(CONST_VEC * 64);
        const DetailM32M64::SwBuf bVa = ub0.At(VA_TBL_VEC * 64);
        const uint8_t reps32 = static_cast<uint8_t>(st.calcRows >> 5);

        DetailM32M64::SwLoadVa01(bVa, 0 * 32);
        DetailM32M64::SwLoadVa23(bVa, (1 + st.cur) * 32);
        scatter_vnchwconv_b32(VA0, VA2, reps32, (reps32 > 1U) ? 4U : 0U, (reps32 > 1U) ? 16U : 0U);
        PipeBarrier<PIPE_V>();
        if (st.hasNext2) {
            SetFlag<HardEvent::V_MTE2>(st.evCur);
        }

        if (__builtin_expect(redKind == 3, 1)) {
            ReduceCyclo64AllOnes(ub0, bSb1, bConst, st.reps);
        } else if (redKind == 2) {
            DetailM32M64::SwReduceNibble64<S_RED>(ub0, bSb1, ub0, LUT_VEC * 64, st.reps);
        }

        if (tileIdx >= 2) {
            WaitFlag<HardEvent::MTE3_V>(st.evCur);
        }
        DetailM32M64::SwLoadVa01(bVa, (4 + st.cur) * 32);
        DetailM32M64::SwLoadVa23(bVa, 3 * 32);
        scatter_vnchwconv_b32(VA0, VA2, st.reps, (st.reps > 1U) ? 16U : 0U, (st.reps > 1U) ? 8U : 0U);
        PipeBarrier<PIPE_V>();
    }

    static __aicore__ __attribute__((always_inline)) inline void RunReduce32NonZeroTile(
        DetailM32M64::SwBuf ub0, int32_t tCurVec, int32_t yCurVec, int32_t redKind, int32_t tileIdx,
        const DetailM32M64::SwTileStep& st)
    {
        const DetailM32M64::SwBuf bSb1 = ub0.At(256 * 64);
        const DetailM32M64::SwBuf bConst = ub0.At(CONST_VEC * 64);
        const int32_t paddedCalc = (st.calcRows < 128) ? 128 : st.calcRows;
        const uint8_t reps = static_cast<uint8_t>(paddedCalc >> 6);
        const uint8_t outReps = st.reps;

        DetailM32M64::M32EnterGatherCount32();
        DetailM32M64::SwGatherMaskU32(ub0, 0 * S_RED, ub0, tCurVec * 64, 1U, static_cast<uint8_t>(2U * reps));
        DetailM32M64::SwGatherMaskU32(ub0, 1 * S_RED, ub0, tCurVec * 64, 2U, static_cast<uint8_t>(2U * reps));
        DetailM32M64::M32ExitGatherToNorm16();
        PipeBarrier<PIPE_V>();
        if (st.hasNext2) {
            SetFlag<HardEvent::V_MTE2>(st.evCur);
        }
        if (redKind == 3) {
            DetailM32M64::SwReduceCyclo32AllOnesPreOut<true>(ub0, bSb1, bConst, S_RED, reps);
            if (tileIdx >= 2) {
                WaitFlag<HardEvent::MTE3_V>(st.evCur);
            }
            DetailM32M64::SwSub16(ub0, yCurVec * 64, bSb1, 0 * S_RED, bSb1, 1 * S_RED, outReps);
            PipeBarrier<PIPE_V>();
        } else {
            DetailM32M64::SwReduceFullLutCompactSb01<1, S_RED>(
                ub0, 0 * S_RED, 0 * S_RED, 1 * S_RED, 2 * S_RED, bSb1, ub0, LUT_VEC * 64, bConst, 0, reps);
            if (tileIdx >= 2) {
                WaitFlag<HardEvent::MTE3_V>(st.evCur);
            }
            DetailM32M64::SwOr(ub0, yCurVec * 64, ub0, 0, ub0, 0, outReps);
            PipeBarrier<PIPE_V>();
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void RunReduce32Tile(
        DetailM32M64::SwBuf ub0, int32_t redKind, int32_t tileIdx, const DetailM32M64::SwTileStep& st)
    {
        const int32_t tCurVec = (st.cur == 0) ? T0_VEC : T1_VEC;
        const int32_t yCurVec = (st.cur == 0) ? Y0_VEC : Y1_VEC;
        if (redKind == 0) {
            if (tileIdx >= 2) {
                WaitFlag<HardEvent::MTE3_V>(st.evCur);
            }
            DetailM32M64::M32EnterGatherCount32();
            DetailM32M64::SwGatherMaskU32(ub0, yCurVec * 64, ub0, tCurVec * 64, 1U, static_cast<uint8_t>(2U * st.reps));
            DetailM32M64::M32ExitGatherToNorm16();
            PipeBarrier<PIPE_V>();
            if (st.hasNext2) {
                SetFlag<HardEvent::V_MTE2>(st.evCur);
            }
        } else {
            RunReduce32NonZeroTile(ub0, tCurVec, yCurVec, redKind, tileIdx, st);
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void RunSingleBurstReduce32(
        DetailM32M64::SwBuf ub0, __gm__ uint8_t* yGm, int32_t rows, int32_t redKind)
    {
        const DetailM32M64::SwBuf bSb1 = ub0.At(256 * 64);
        const DetailM32M64::SwBuf bConst = ub0.At(CONST_VEC * 64);
        const int32_t calcRows = ((rows + 63) / 64) * 64;
        const uint8_t reps = static_cast<uint8_t>(calcRows >> 6);
        if (redKind == 0) {
            DetailM32M64::M32EnterGatherCount32();
            DetailM32M64::SwGatherMaskU32(ub0, Y0_VEC * 64, ub0, T0_VEC * 64, 1U, static_cast<uint8_t>(2U * reps));
            DetailM32M64::M32ExitGatherToNorm16();
            PipeBarrier<PIPE_V>();
        } else {
            const int32_t s = ((calcRows & 64) != 0) ? calcRows : (calcRows + 64);
            DetailM32M64::M32EnterGatherCount32();
            DetailM32M64::SwGatherMaskU32(ub0, 0 * s, ub0, T0_VEC * 64, 1U, static_cast<uint8_t>(2U * reps));
            DetailM32M64::SwGatherMaskU32(ub0, 1 * s, ub0, T0_VEC * 64, 2U, static_cast<uint8_t>(2U * reps));
            DetailM32M64::M32ExitGatherToNorm16();
            PipeBarrier<PIPE_V>();
            DetailM32M64::SwReduceCyclo32AllOnesPreOut<false>(ub0, bSb1, bConst, s, reps);
            DetailM32M64::SwSub16(ub0, Y0_VEC * 64, bSb1, 0 * s, bSb1, 1 * s, reps);
            PipeBarrier<PIPE_V>();
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DetailM32M64::M32RawUbToGm(yGm, ub0, Y0_VEC * 64, static_cast<uint32_t>(rows * W_BYTES));
    }

    static __aicore__ __attribute__((always_inline)) inline void CopyInReduceBytes(
        DetailM32M64::SwBuf ub0, int32_t dstVec, __gm__ uint8_t* srcGm, int32_t rows, bool inOk32)
    {
        if constexpr (NW == 2) {
            DetailM32M64::M32FastGmToUb(ub0, dstVec * 64, srcGm, static_cast<uint32_t>(rows * T_BYTES), inOk32);
        } else {
            DetailM32M64::M32RawGmToUb(ub0, dstVec * 64, srcGm, static_cast<uint32_t>(rows * T_BYTES));
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void PrefetchNextReduceAndWaitCur(
        DetailM32M64::SwBuf ub0, __gm__ uint8_t* tGm, bool inOk32, int64_t coreRows, int32_t tileIdx,
        const DetailM32M64::SwTileStep& st)
    {
        if (st.hasNext) {
            if (tileIdx >= 1) {
                WaitFlag<HardEvent::V_MTE2>(st.evNxt);
            }
            const int32_t tNxtVec = (st.nxt == 0) ? T0_VEC : T1_VEC;
            const int32_t nextRows =
                static_cast<int32_t>((coreRows - st.nextOff < RED_TILE) ? (coreRows - st.nextOff) : RED_TILE);
            CopyInReduceBytes(ub0, tNxtVec, tGm + st.nextOff * T_BYTES, nextRows, inOk32);
            SetFlag<HardEvent::MTE2_V>(st.evNxt);
        }
        WaitFlag<HardEvent::MTE2_V>(st.evCur);
    }

    static __aicore__ __attribute__((always_inline)) inline void FlushReduceTile(
        __gm__ uint8_t* yGm, DetailM32M64::SwBuf ub0, bool outOk32, int64_t processed,
        const DetailM32M64::SwTileStep& st)
    {
        const int32_t yCurVec = (st.cur == 0) ? Y0_VEC : Y1_VEC;
        SetFlag<HardEvent::V_MTE3>(st.evCur);
        WaitFlag<HardEvent::V_MTE3>(st.evCur);
        if constexpr (NW == 2) {
            DetailM32M64::M32FastUbToGm(
                yGm + processed * W_BYTES, ub0, yCurVec * 64, static_cast<uint32_t>(st.curRows * W_BYTES), outOk32);
        } else {
            DetailM32M64::M32RawUbToGm(
                yGm + processed * W_BYTES, ub0, yCurVec * 64, static_cast<uint32_t>(st.curRows * W_BYTES));
        }
        if (st.hasNext2) {
            SetFlag<HardEvent::MTE3_V>(st.evCur);
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void PrefetchAndInitReduceConsts(
        DetailM32M64::SwBuf ub0, const DetailM32M64::SwUnaryGmSlice& io, GM_ADDR modPoly, bool inOk32)
    {
        DetailM32M64::M32RawGmToUb(ub0, MOD_VEC * 64, (__gm__ uint8_t*)modPoly, static_cast<uint32_t>(W_BYTES + 1));
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);

        const int32_t prefetch0 = (NW == 1) ? ((io.coreRows <= 2048) ? static_cast<int32_t>(io.coreRows) : RED_TILE) :
                                              static_cast<int32_t>((io.coreRows < RED_TILE) ? io.coreRows : RED_TILE);
        CopyInReduceBytes(ub0, T0_VEC, io.tGm, prefetch0, inOk32);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        SetMaskNorm();
        SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
        if constexpr (NW == 1) {
            DetailM32M64::SwDup32(ub0.At(CONST_VEC * 64), 0, static_cast<int32_t>(1), 34U);
        } else {
            DetailM32M64::SwDup32(ub0.At(CONST_VEC * 64), 0, static_cast<int32_t>(1), 2U);
            InitReduce64VaTable(ub0, ub0.At(VA_TBL_VEC * 64));
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void RunReduce(
        GM_ADDR t, GM_ADDR modPoly, GM_ADDR y, const Gf2PolyTilingData* td)
    {
        DetailM32M64::SwUnaryGmSlice io{};
        if (!DetailM32M64::SwResolveUnaryGm<T_BYTES, W_BYTES>(t, y, td, io)) {
            return;
        }
        DetailM32M64::SwUbArena<TOTAL_UB_BYTES> arena;
        const DetailM32M64::SwBuf ub0 = arena.ub0;
        const bool inOk32 = (NW == 2) ? DetailM32M64::M32IsPtr32Aligned(io.tGm) : false;
        const bool outOk32 = (NW == 2) ? DetailM32M64::M32IsPtr32Aligned(io.yGm) : false;

        PrefetchAndInitReduceConsts(ub0, io, modPoly, inOk32);

        uint32_t p32[NW];
        uint64_t p64 = 0ULL;
        const int32_t redKind = ClassifyReduceModulus(ub0, p32, p64);
        if constexpr (NW == 1) {
            if (io.coreRows <= 2048 && redKind != 2) {
                PipeBarrier<PIPE_V>();
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                RunSingleBurstReduce32(ub0, io.yGm, static_cast<int32_t>(io.coreRows), redKind);
                return;
            }
        }
        SetupReduceLutOrMasks(ub0, p32, p64, redKind);

        int64_t processed = 0;
        int32_t tileIdx = 0;
#pragma unroll 1
        while (processed < io.coreRows) {
            const DetailM32M64::SwTileStep st = DetailM32M64::SwMakeTileStep<RED_TILE>(io.coreRows, processed, tileIdx);
            PrefetchNextReduceAndWaitCur(ub0, io.tGm, inOk32, io.coreRows, tileIdx, st);
            if constexpr (NW == 2) {
                RunReduce64Tile(ub0, redKind, tileIdx, st);
            } else {
                RunReduce32Tile(ub0, redKind, tileIdx, st);
            }
            FlushReduceTile(io.yGm, ub0, outOk32, processed, st);
            processed = st.nextOff;
            ++tileIdx;
        }
    }
};

} // namespace NsGf2Poly

#endif
