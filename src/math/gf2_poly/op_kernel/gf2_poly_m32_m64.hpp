/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_GF2_POLY_M32_M64_HPP
#define CANN_CRYPTO_GF2_POLY_M32_M64_HPP

#include "gf2_poly_common.hpp"
#include "gf2_poly_m32_m64_ops.hpp"
#include "gf2_poly_m32_m64_clmul32.hpp"
#include "gf2_poly_m32_m64_clmul64.hpp"
#include "gf2_poly_m32_m64_lut.hpp"
#include "gf2_poly_m32_m64_reduce.hpp"
#include "gf2_poly_m32_m64_mul_mr.hpp"
#include "gf2_poly_m32_m64_red_kernel.hpp"

namespace NsGf2Poly {

// Compact m=64 single-wave carry-less multiply-and-reduce engine with fused 12-wave pentanomial64 reduction.
template <int32_t NW, int32_t MODE>
class Gf2PolyM64SingleWave {
public:
    static constexpr int32_t W_BYTES = 8;
    static constexpr int32_t CHUNK = 256;
    static constexpr int32_t S_RED = 320;
    static constexpr int32_t S3 = 832;
    static constexpr int32_t MASK_ELEMS = 896;
    static constexpr uint8_t R1 = 4U;

    static constexpr int32_t APACK_VEC = 512;
    static constexpr int32_t BPACK_VEC = 525;
    static constexpr int32_t CONST_VEC = 538;
    static constexpr int32_t PMASK0_ODD_VEC = 623;
    static constexpr int32_t PMASK1_ODD_VEC = 627;
    static constexpr int32_t MOD_VEC = 631;
    static constexpr int32_t RAWA_VEC = 632;
    static constexpr int32_t RAWB_VEC = 664;
    static constexpr int32_t YOUT_VEC = 696;
    static constexpr uint32_t TOTAL_UB_BYTES = 728U * 256U;

    __aicore__ inline Gf2PolyM64SingleWave() {}

    __aicore__ inline void Init(
        GM_ADDR a, GM_ADDR b, GM_ADDR /*t*/, GM_ADDR modPoly, GM_ADDR y, const Gf2PolyTilingData* td)
    {
        RunSingleWave64(a, b, modPoly, y, td);
    }

    __aicore__ inline void Process() {}

private:
    static __aicore__ __attribute__((always_inline)) inline void ReduceBitByBit64(
        DetailM32M64::SwBuf bSb0, DetailM32M64::SwBuf bSb1, DetailM32M64::SwBuf bMaskP0O, DetailM32M64::SwBuf bMaskP1O)
    {
        SetMaskNorm();
        SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
#pragma unroll 1
        for (int32_t step = 0; step < 64; ++step) {
            DetailM32M64::SwShr32(bSb1, 0 * S_RED, bSb0, 3 * S_RED, 31U, R1);
            DetailM32M64::SwShl32(bSb1, 1 * S_RED, bSb0, 3 * S_RED, 1U, R1);
            DetailM32M64::SwShr32(bSb1, 2 * S_RED, bSb0, 2 * S_RED, 31U, R1);
            DetailM32M64::SwShl32(bSb1, 3 * S_RED, bSb0, 2 * S_RED, 1U, R1);
            PipeBarrier<PIPE_V>();

            DetailM32M64::SwMuls32(bSb0, 4 * S_RED, bSb1, 0 * S_RED, -1, R1);
            DetailM32M64::SwOr(bSb0, 5 * S_RED, bSb1, 1 * S_RED, bSb1, 2 * S_RED, R1);
            DetailM32M64::SwOr(bSb0, 6 * S_RED, bSb1, 3 * S_RED, bSb1, 3 * S_RED, R1);
            PipeBarrier<PIPE_V>();

            DetailM32M64::SwAnd(bSb1, 0 * S_RED, bSb0, 4 * S_RED, bMaskP0O, 0, R1);
            DetailM32M64::SwOr(bSb1, 1 * S_RED, bSb0, 6 * S_RED, bSb0, 6 * S_RED, R1);
            DetailM32M64::SwAnd(bSb1, 2 * S_RED, bSb0, 4 * S_RED, bMaskP1O, 0, R1);
            DetailM32M64::SwOr(bSb1, 3 * S_RED, bSb0, 5 * S_RED, bSb0, 5 * S_RED, R1);
            PipeBarrier<PIPE_V>();

            DetailM32M64::SwXorPairToSb0Slots<S_RED, 2>(bSb0, bSb1, R1);
        }
        DetailM32M64::SwFinishHighLowXor64<S_RED>(bSb0, bSb1, R1);
    }

    static __aicore__ __attribute__((always_inline)) inline int32_t PrefetchAndSetupSingleWave(
        DetailM32M64::SwBuf ub0, const DetailM32M64::SwBinaryGmSlice& io, GM_ADDR modPoly, uint32_t (&pentaExps)[3])
    {
        DetailM32M64::M32RawGmToUb(ub0, MOD_VEC * 64, (__gm__ uint8_t*)modPoly, static_cast<uint32_t>(W_BYTES + 1));
        SetFlag<HardEvent::MTE2_S>(EVENT_ID1);

        const uint32_t ioBytes = static_cast<uint32_t>(io.coreRows * W_BYTES);
        const bool inOk32 = DetailM32M64::M32IsPtr32Aligned(io.aGm) && DetailM32M64::M32IsPtr32Aligned(io.bGm);
        if (__builtin_expect(inOk32 && ((ioBytes & 31U) == 0U), 1)) {
            DetailM32M64::M32RawGmToUb32(ub0, RAWA_VEC * 64, io.aGm, ioBytes);
            DetailM32M64::M32RawGmToUb32(ub0, RAWB_VEC * 64, io.bGm, ioBytes);
        } else {
            DetailM32M64::M32RawGmToUb(ub0, RAWA_VEC * 64, io.aGm, ioBytes);
            DetailM32M64::M32RawGmToUb(ub0, RAWB_VEC * 64, io.bGm, ioBytes);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        DetailM32M64::SwInitClmulMasksUnrolled<MASK_ELEMS>(ub0.At(CONST_VEC * 64));
        DetailM32M64::SwSetVaB32Interleave2(ub0, 4 * S_RED, ub0.At(256 * 64));
        SetFlag<HardEvent::S_V>(EVENT_ID2);

        WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
        const uint64_t p64 = DetailM32M64::SwLoadU64(ub0, MOD_VEC * 64, 0U);
        uint32_t p32[2] = {static_cast<uint32_t>(p64), static_cast<uint32_t>(p64 >> 32)};
        const int32_t redKind = DetailM32M64::ClassifyMrModPoly<2>(p32, pentaExps);
        if (redKind == 2) {
            DetailM32M64::SwDup32(ub0.At(PMASK0_ODD_VEC * 64), 0, static_cast<int32_t>(p32[0]), 4U);
            DetailM32M64::SwDup32(ub0.At(PMASK1_ODD_VEC * 64), 0, static_cast<int32_t>(p32[1]), 4U);
        }

        WaitFlag<HardEvent::S_V>(EVENT_ID2);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        PipeBarrier<PIPE_V>();
        return redKind;
    }

    static __aicore__ __attribute__((always_inline)) inline void ProcessSingleWaveChunk(
        DetailM32M64::SwBuf ub0, int32_t i32Off, int32_t redKind, const uint32_t (&pentaExps)[3], int64_t coreRows)
    {
        const DetailM32M64::SwBuf bSb1 = ub0.At(256 * 64);
        const DetailM32M64::SwBuf bAPack = ub0.At(APACK_VEC * 64);
        const DetailM32M64::SwBuf bBPack = ub0.At(BPACK_VEC * 64);
        const DetailM32M64::SwBuf bConst = ub0.At(CONST_VEC * 64);

        DetailM32M64::SwDeinterleaveAb64Gather<S_RED>(
            ub0, bAPack, bBPack, ub0, RAWA_VEC * 64 + i32Off, RAWB_VEC * 64 + i32Off, R1);
        DetailM32M64::SwKaratsubaEval64DirectSb01<S_RED>(ub0, bSb1, bAPack, bBPack, CHUNK);
        DetailM32M64::SwClmul32NaturalSb01<S3, MASK_ELEMS>(
            bAPack, 0, bBPack, 0, bAPack, bBPack, ub0, bSb1, bConst, static_cast<uint8_t>(3U * R1));

        if (__builtin_expect(redKind == 1, 1)) {
            DetailM32M64::SwCombineReducePentanomial64Fast12<S_RED, R1>(
                ub0, bSb1, bAPack, bBPack, CHUNK, pentaExps[0], pentaExps[1], pentaExps[2]);
        } else {
            DetailM32M64::SwKaratsubaCombine64Sb01<S_RED>(ub0, bSb1, bAPack, bBPack, CHUNK);
            if (redKind == 2) {
                ReduceBitByBit64(ub0, bSb1, ub0.At(PMASK0_ODD_VEC * 64), ub0.At(PMASK1_ODD_VEC * 64));
            }
            DetailM32M64::SwPack2xU32ToStride16Sb01(ub0, 4 * S_RED, 0 * S_RED, 1 * S_RED, bSb1, R1);
        }

        DetailM32M64::Interleave2xU32B32InPlaceSb01(R1);
        if (coreRows > CHUNK) {
            SetMaskNorm();
            SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
            DetailM32M64::SwOr(
                ub0, YOUT_VEC * 64 + i32Off, ub0, 4 * S_RED, ub0, 4 * S_RED, static_cast<uint8_t>(2U * R1));
            PipeBarrier<PIPE_V>();
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void RunSingleWave64(
        GM_ADDR a, GM_ADDR b, GM_ADDR modPoly, GM_ADDR y, const Gf2PolyTilingData* td)
    {
        DetailM32M64::SwBinaryGmSlice io{};
        if (!DetailM32M64::SwResolveBinaryGm<W_BYTES, W_BYTES>(a, b, y, td, io)) {
            return;
        }
        DetailM32M64::SwUbArena<TOTAL_UB_BYTES> arena;
        const DetailM32M64::SwBuf ub0 = arena.ub0;
        const uint32_t ioBytes = static_cast<uint32_t>(io.coreRows * W_BYTES);
        const bool outOk32 = DetailM32M64::M32IsPtr32Aligned(io.yGm);

        uint32_t pentaExps[3] = {1U, 1U, 1U};
        const int32_t redKind = PrefetchAndSetupSingleWave(ub0, io, modPoly, pentaExps);

#pragma unroll 1
        for (int64_t off = 0; off < io.coreRows; off += CHUNK) {
            ProcessSingleWaveChunk(ub0, static_cast<int32_t>(off * 2), redKind, pentaExps, io.coreRows);
        }

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        const int32_t srcOff = (io.coreRows <= CHUNK) ? (4 * S_RED) : (YOUT_VEC * 64);
        DetailM32M64::M32FastUbToGm(io.yGm, ub0, srcOff, ioBytes, outOk32);
    }
};

} // namespace NsGf2Poly

#endif
