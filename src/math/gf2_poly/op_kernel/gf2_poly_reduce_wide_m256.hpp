/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_GF2_POLY_REDUCE_WIDE_M256_HPP
#define CANN_CRYPTO_GF2_POLY_REDUCE_WIDE_M256_HPP

#include "gf2_poly_reduce_wide_m128.hpp"

namespace NsGf2Poly {

// GF(2)[x] m=256 standalone double-width modular reduction (SB0/SB1 ping-pong upfront and 5HD 16-bit tiled engine).
template <>
class Gf2PolyM32Plus<16, OP_MODE_REDUCE> {
public:
    static constexpr int32_t L16 = 16;
    static constexpr int32_t W_BYTES = 32;
    static constexpr int32_t SUB_CAP = 256;
    static constexpr int32_t TILE_CAP = 512;
    static constexpr int32_t SOA256_S = 272; // 17 DataBlocks (17 mod 16 == 1)

    __aicore__ inline Gf2PolyM32Plus() {}

    __aicore__ inline void Init(
        GM_ADDR /*a*/, GM_ADDR /*b*/, GM_ADDR t, GM_ADDR modPoly, GM_ADDR y, const Gf2PolyTilingData* td)
    {
        int64_t startRow = 0;
        int64_t coreRows = 0;
        ResolveCoreRange256(td, startRow, coreRows);
        if (coreRows <= 0) {
            return;
        }

        __gm__ uint8_t* const tGm = (__gm__ uint8_t*)t + startRow * 64;
        __gm__ uint8_t* const modGm = (__gm__ uint8_t*)modPoly;
        __gm__ uint8_t* const yGm = (__gm__ uint8_t*)y + startRow * 32;
        const bool aligned32 = ((reinterpret_cast<uint64_t>(tGm) | reinterpret_cast<uint64_t>(yGm)) & 31ULL) == 0ULL;

        RedUbArena<> arena;
        const RedPtr ub0 = arena.Base();
        UbGmToUbAlign8(ub0.V(7), modGm, 32U);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);

        const bool fastUpfront = aligned32 && (coreRows <= 2 * TILE_CAP);
        int32_t chunkRows[4] = {0, 0, 0, 0};
        if (__builtin_expect(fastUpfront, 1)) {
            IssueUpfrontChunks256(ub0, tGm, static_cast<int32_t>(coreRows), chunkRows);
        }

        RedEnterNorm16();
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        const uint64_t qs[4] = {
            UbLoadU64(ub0.V(7), 0), UbLoadU64(ub0.V(7), 1), UbLoadU64(ub0.V(7), 2), UbLoadU64(ub0.V(7), 3)};
        const bool isZero = ((qs[0] | qs[1] | qs[2] | qs[3]) == 0ULL);

        if (__builtin_expect(fastUpfront, 1)) {
            if (__builtin_expect(isZero, 1)) {
                RunFastZeroUpfront256(ub0, yGm, chunkRows);
                return;
            }
            DrainUpfrontDma256(chunkRows);
        }

        RunTiledReduce256(ub0, tGm, yGm, coreRows, isZero, qs);
    }

    __aicore__ inline void Process() {}

private:
    static __aicore__ __attribute__((always_inline)) inline void ResolveCoreRange256(
        const Gf2PolyTilingData* td, int64_t& startRow, int64_t& coreRows)
    {
        const int64_t blk = GetBlockIdx();
        if (__builtin_expect(td->totalRows <= static_cast<int64_t>(td->usedCores) * td->coreAlign, 1)) {
            startRow = blk * td->coreAlign;
            const int64_t rem = td->totalRows - startRow;
            coreRows = (blk < td->usedCores && rem > 0) ? ((rem < td->coreAlign) ? rem : td->coreAlign) : 0;
        } else {
            ComputeCoreRange(td, blk, startRow, coreRows);
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void IssueUpfrontChunks256(
        RedPtr ub0, __gm__ uint8_t* tGm, int32_t totalR, int32_t (&c)[4])
    {
        c[0] = (totalR < 256) ? totalR : 256;
        UbGmToUb32B(ub0.V(8), tGm, static_cast<uint32_t>(c[0] * 64));
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (totalR > 256) {
            const int32_t r1 = totalR - 256;
            c[1] = (r1 < 256) ? r1 : 256;
            UbGmToUb32B(ub0.V(256), tGm + 16384, static_cast<uint32_t>(c[1] * 64));
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        }
        if (totalR > 512) {
            const int32_t r2 = totalR - 512;
            c[2] = (r2 < 256) ? r2 : 256;
            UbGmToUb32B(ub0.V(72), tGm + 32768, static_cast<uint32_t>(c[2] * 64));
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
        }
        if (totalR > 768) {
            c[3] = totalR - 768;
            UbGmToUb32B(ub0.V(320), tGm + 49152, static_cast<uint32_t>(c[3] * 64));
            SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
        }
    }

    template <event_t EV>
    static __aicore__ __attribute__((always_inline)) inline void CopyZeroChunk256(
        __gm__ uint8_t* yDst, RedPtr outSlot, RedPtr inSlot, int32_t rows)
    {
        WaitFlag<HardEvent::MTE2_V>(EV);
        RedPVshl0Copy16(outSlot, inSlot, static_cast<uint8_t>((rows + 7) >> 3), 1U, 2U, 8U, 16U);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(EV);
        WaitFlag<HardEvent::V_MTE3>(EV);
        UbToGm32B(yDst, outSlot, static_cast<uint32_t>(rows * 32));
    }

    static __aicore__ __attribute__((always_inline)) inline void RunFastZeroUpfront256(
        RedPtr ub0, __gm__ uint8_t* yGm, const int32_t (&c)[4])
    {
        const RedPtr outFast = ub0.V(512);
        CopyZeroChunk256<EVENT_ID0>(yGm, outFast, ub0.V(8), c[0]);
        if (c[1] > 0) {
            CopyZeroChunk256<EVENT_ID1>(yGm + 8192, outFast.B(8192), ub0.V(256), c[1]);
        }
        if (c[2] > 0) {
            CopyZeroChunk256<EVENT_ID2>(yGm + 16384, outFast.B(16384), ub0.V(72), c[2]);
        }
        if (c[3] > 0) {
            CopyZeroChunk256<EVENT_ID3>(yGm + 24576, outFast.B(24576), ub0.V(320), c[3]);
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void DrainUpfrontDma256(const int32_t (&c)[4])
    {
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (c[1] > 0) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        }
        if (c[2] > 0) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
        }
        if (c[3] > 0) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
        }
        PipeBarrier<PIPE_ALL>();
    }

    static __aicore__ __attribute__((always_inline)) inline void RunTiledReduce256(
        RedPtr ub0, __gm__ uint8_t* tGm, __gm__ uint8_t* yGm, int64_t coreRows, bool isZero, const uint64_t (&qs)[4])
    {
        const RedPtr stgAos = ub0.V(8);
        const RedPtr in8 = ub0.V(72);
        const RedPtr ub16 = ub0.V(328);
        const RedPtr out8 = ub0.V(608);

        RedEnterNorm16();
        uint16_t p16[16];
        if (!isZero) {
#pragma unroll 1
            for (int32_t i = 0; i < 4; ++i) {
                p16[4 * i + 0] = static_cast<uint16_t>(qs[i]);
                p16[4 * i + 1] = static_cast<uint16_t>(qs[i] >> 16);
                p16[4 * i + 2] = static_cast<uint16_t>(qs[i] >> 32);
                p16[4 * i + 3] = static_cast<uint16_t>(qs[i] >> 48);
            }
            RedPDup16(ub0, static_cast<int16_t>(0x0001), 2U);
            RawSetVa16Linear(
                reinterpret_cast<uint64_t>(ub16.I16(212 * 128).p), static_cast<uint64_t>(SOA256_S * 2),
                reinterpret_cast<uint64_t>(stgAos.p), 32ULL);
            PipeBarrier<PIPE_V>();
        }

        const int32_t numTiles = static_cast<int32_t>((coreRows + TILE_CAP - 1) / TILE_CAP);
#pragma unroll 1
        for (int32_t tIdx = 0; tIdx < numTiles; ++tIdx) {
            const int64_t remT = coreRows - static_cast<int64_t>(tIdx) * TILE_CAP;
            const int32_t curRows = static_cast<int32_t>((remT < TILE_CAP) ? remT : TILE_CAP);
            if (tIdx > 0) {
                PipeBarrier<PIPE_ALL>();
            }
            UbGmToUbAlign8(
                in8, tGm + static_cast<int64_t>(tIdx) * (TILE_CAP * 64), static_cast<uint32_t>(curRows * 64));
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if (isZero) {
                RedEnterNorm16();
                RedPVshl0Copy16(out8, in8, static_cast<uint8_t>((curRows + 7) >> 3), 1U, 2U, 8U, 16U);
                PipeBarrier<PIPE_V>();
            } else {
                RunCompact5HDTile512(out8, in8, ub0, stgAos, ub16, p16, curRows);
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            UbToGmAlign8(yGm + static_cast<int64_t>(tIdx) * (TILE_CAP * 32), out8, static_cast<uint32_t>(curRows * 32));
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void StepPolyMod16(
        uint16_t (&cur)[16], const uint16_t (&p16)[16])
    {
        const uint16_t msb = static_cast<uint16_t>(cur[15] >> 15);
#pragma unroll 1
        for (int32_t w = 15; w > 0; --w) {
            cur[w] = static_cast<uint16_t>((cur[w] << 1) | (cur[w - 1] >> 15));
        }
        cur[0] = static_cast<uint16_t>(cur[0] << 1);
        if (msb != 0U) {
#pragma unroll 1
            for (int32_t w = 0; w < 16; ++w) {
                cur[w] ^= p16[w];
            }
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void TransposeSubIn256(
        RedPtr soaLo, RedPtr soaHi, RedPtr stgAos, RedPtr soaBase, RedPtr tSub16)
    {
        const BinaryRepeatParams binCont{1, 1, 1, 8, 8, 8};
        const BinaryRepeatParams rpEvOdd{1, 2, 2, 8, 16, 16};
        RedEnterNorm16();
        UbVor(stgAos, tSub16, tSub16, 32U, rpEvOdd);
        PipeBarrier<PIPE_V>();
        RawVnchwconvB16(16U, 1U, 16U);
        PipeBarrier<PIPE_V>();
        UbVor(stgAos, tSub16.I16(16), tSub16.I16(16), 32U, rpEvOdd);
#pragma unroll 1
        for (int32_t w = 0; w < 16; ++w) {
            UbVor(soaLo.I16(w * SUB_CAP), soaBase.I16(w * SOA256_S), soaBase.I16(w * SOA256_S), 2U, binCont);
        }
        PipeBarrier<PIPE_V>();
        RawVnchwconvB16(16U, 1U, 16U);
        PipeBarrier<PIPE_V>();
#pragma unroll 1
        for (int32_t w = 0; w < 16; ++w) {
            UbVor(soaHi.I16(w * SUB_CAP), soaBase.I16(w * SOA256_S), soaBase.I16(w * SOA256_S), 2U, binCont);
        }
        PipeBarrier<PIPE_V>();
    }

    static __aicore__ __attribute__((always_inline)) inline void Reduce5HDBitStep256(
        RedPtr soaLo, RedPtr ySub16, RedPtr hiLimb, RedPtr c16, RedPtr carO, RedPtr lsbO, RedPtr bufS2O,
        const uint16_t (&cur)[16], int32_t sh)
    {
        const BinaryRepeatParams binCont{1, 1, 1, 8, 8, 8};
        const BinaryRepeatParams rpBcast16{1, 1, 1, 8, 8, 0};
        if (sh == 0) {
            UbVand(lsbO, hiLimb, c16, 2U, rpBcast16);
        } else {
            UbVshr16(bufS2O, hiLimb, static_cast<uint32_t>(sh), 2U);
            PipeBarrier<PIPE_V>();
            UbVand(lsbO, bufS2O, c16, 2U, rpBcast16);
        }
        PipeBarrier<PIPE_V>();
#pragma unroll 1
        for (int32_t w = 0; w < 16; ++w) {
            RedPVmuls16(bufS2O.I16(w * SUB_CAP), lsbO, static_cast<int16_t>(cur[w]), 2U);
        }
        PipeBarrier<PIPE_V>();
        UbVor(carO, soaLo, bufS2O, 32U, binCont);
        UbVand(ySub16, soaLo, bufS2O, 32U, binCont);
        PipeBarrier<PIPE_V>();
        UbVsub16(soaLo, carO, ySub16, 32U, binCont);
        PipeBarrier<PIPE_V>();
    }

    static __aicore__ __attribute__((always_inline)) inline void RunCompact5HDTile512(
        RedPtr yOut, RedPtr tIn, RedPtr c16, RedPtr stgAos, RedPtr ub16, const uint16_t (&p16)[16], int32_t curRows)
    {
        const BinaryRepeatParams binCont{1, 1, 1, 8, 8, 8};
        const RedPtr soaLo = stgAos.I16(32 * 128);
        const RedPtr soaHi = ub16.I16(0 * 128);
        const RedPtr carO = ub16.I16(65 * 128);
        const RedPtr lsbO = ub16.I16(129 * 128);
        const RedPtr bufS2O = ub16.I16(175 * 128);
        const RedPtr soaBase = ub16.I16(212 * 128);
        const int32_t numSubs = (curRows + 255) >> 8;
#pragma unroll 1
        for (int32_t sub = 0; sub < numSubs; ++sub) {
            const RedPtr tSub16 = tIn.I16(sub * 64 * 128);
            const RedPtr ySub16 = yOut.I16(sub * 32 * 128);
            TransposeSubIn256(soaLo, soaHi, stgAos, soaBase, tSub16);
            uint16_t cur[16];
#pragma unroll 1
            for (int32_t w = 0; w < 16; ++w) {
                cur[w] = p16[w];
            }
#pragma unroll 1
            for (int32_t u = 0; u < 16; ++u) {
                const RedPtr hiLimb = soaHi.I16(u * SUB_CAP);
#pragma unroll 1
                for (int32_t sh = 0; sh < 16; ++sh) {
                    Reduce5HDBitStep256(soaLo, ySub16, hiLimb, c16, carO, lsbO, bufS2O, cur, sh);
                    StepPolyMod16(cur, p16);
                }
            }
#pragma unroll 1
            for (int32_t w = 0; w < 16; ++w) {
                UbVor(soaBase.I16(w * SOA256_S), soaLo.I16(w * SUB_CAP), soaLo.I16(w * SUB_CAP), 2U, binCont);
            }
            PipeBarrier<PIPE_V>();
            RedVnchwconvB16Va2Dst(16U, 16U, 1U);
            PipeBarrier<PIPE_V>();
            UbVor(ySub16, stgAos, stgAos, 32U, binCont);
            PipeBarrier<PIPE_V>();
        }
    }
};

} // namespace NsGf2Poly

#endif
