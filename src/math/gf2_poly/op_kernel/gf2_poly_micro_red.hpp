/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_GF2_POLY_MICRO_RED_HPP
#define CANN_CRYPTO_GF2_POLY_MICRO_RED_HPP

#include "gf2_poly_micro_ops.hpp"

namespace NsGf2Poly {

// Small-batch single-core GF(2)[x] modular reduction for m=128 (NW=4) and m=256 (NW=8).
template <int32_t NW>
class Gf2PolyTinyReduce {
public:
    static constexpr int32_t W_BYTES = NW * 4;
    static constexpr int32_t NP1 = NW + 1;
    static constexpr int32_t NW64 = NW / 2;
    static constexpr uint32_t UB_ALLOC_BYTES = (NW == 8 ? 512U : 736U) * 256U;

    __aicore__ inline Gf2PolyTinyReduce() {}

    __aicore__ inline void Init(GM_ADDR t, GM_ADDR modPoly, GM_ADDR y, const Gf2PolyTilingData* td)
    {
        if (GetBlockIdx() != 0 || td->totalRows <= 0) {
            return;
        }
        const uint32_t curRows = static_cast<uint32_t>(td->totalRows);

        MicroUbArena<UB_ALLOC_BYTES> arena;
        const MicroPtr u0 = arena.AllocBase();
        const MicroPtr tPtr = u0;
        const MicroPtr yPtr = u0.B(((NW == 8) ? 256 : 16) * 256);
        const MicroPtr modPtr = u0.B(((NW == 8) ? 384 : 24) * 256);
        const MicroPtr loPtr = u0.B(((NW == 8) ? 388 : 32) * 256);
        const MicroPtr hiPtr = u0.B(((NW == 8) ? 397 : 41) * 256);
        const MicroPtr wsPtr = u0.B(((NW == 8) ? 406 : 50) * 256);

        IssueTinyReduceDma(tPtr, modPtr, (__gm__ uint8_t*)t, (__gm__ uint8_t*)modPoly, curRows);
        PreloadTinyReduceShadow(u0, tPtr, yPtr, loPtr, wsPtr);

        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        uint64_t p64[NW64];
        uint64_t orOther = 0ULL;
#pragma unroll
        for (int32_t q = 0; q < NW64; ++q) {
            p64[q] = UbLoadU64(modPtr, static_cast<uint32_t>(q));
            if (q > 0) {
                orOther |= p64[q];
            }
        }
        const bool isZero = ((p64[0] | orOther) == 0ULL);
        const bool isDegLt16 = (!isZero) && (orOther == 0ULL) && ((p64[0] >> 16) == 0ULL);
        const uint32_t p0 = static_cast<uint32_t>(p64[0] & 0xFFFFULL);

        if constexpr (NW == 4) {
            DispatchTinyReduce128(u0, tPtr, yPtr, (__gm__ uint8_t*)y, curRows, p64, isZero, isDegLt16, p0);
        } else {
            DispatchTinyReduceWide(
                tPtr, yPtr, loPtr, hiPtr, wsPtr, (__gm__ uint8_t*)y, curRows, p64, isZero, isDegLt16, p0);
        }
    }

    __aicore__ inline void Process() {}

private:
    static __aicore__ __attribute__((always_inline)) inline void IssueTinyReduceDma(
        MicroPtr tPtr, MicroPtr modPtr, __gm__ uint8_t* tGm, __gm__ uint8_t* modGm, uint32_t curRows)
    {
        UbGmToUbAlign8(modPtr, modGm, static_cast<uint32_t>(W_BYTES));
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        if constexpr (NW == 4) {
            const bool tAligned32 = (reinterpret_cast<uint64_t>(tGm) & 31ULL) == 0ULL;
            UbGmToUbFast(tPtr, tGm, curRows * 32U, tAligned32);
        } else {
            UbGmToUbAlign8(tPtr, tGm, curRows * static_cast<uint32_t>(2 * W_BYTES));
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }

    static __aicore__ __attribute__((always_inline)) inline void PreloadTinyReduceShadow(
        MicroPtr u0, MicroPtr tPtr, MicroPtr yPtr, MicroPtr loPtr, MicroPtr wsPtr)
    {
        if constexpr (NW == 4) {
            const uint64_t tAddr = reinterpret_cast<uint64_t>(tPtr.p);
            const uint64_t loAddr = reinterpret_cast<uint64_t>(u0.B(32 * 256).p);
            const uint64_t hiAddr = reinterpret_cast<uint64_t>(u0.B(257 * 256).p);
            uint64_t va0[8];
            uint64_t va1[8];
            uint64_t va2[8];
            uint64_t va3[8];
#pragma unroll
            for (int32_t c = 0; c < 4; ++c) {
                va0[2 * c] = loAddr + static_cast<uint64_t>(c) * 256ULL;
                va0[2 * c + 1] = loAddr + static_cast<uint64_t>(c) * 256ULL + 32ULL;
                va1[2 * c] = hiAddr + static_cast<uint64_t>(c) * 256ULL;
                va1[2 * c + 1] = hiAddr + static_cast<uint64_t>(c) * 256ULL + 32ULL;
            }
#pragma unroll
            for (int32_t k = 0; k < 8; ++k) {
                va2[k] = tAddr + static_cast<uint64_t>(2 * k) * 32ULL;
                va3[k] = tAddr + static_cast<uint64_t>(2 * k + 1) * 32ULL;
            }
            set_va_reg_sb(VA0, va0);
            set_va_reg_sb(VA1, va1);
            set_va_reg_sb(VA2, va2);
            set_va_reg_sb(VA3, va3);
            SetMaskNorm();
            SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
        } else {
            RawSetVa16Linear(reinterpret_cast<uint64_t>(yPtr.p), 32ULL, reinterpret_cast<uint64_t>(wsPtr.p), 160ULL);
            SetMaskNorm();
            SetVectorMask<int32_t>(0ULL, FULL_MASK);
            UbDup32(loPtr.I32(NW * 64), 0, 1U);
            UbDup32(wsPtr.I32(32 * 64), 0, static_cast<uint8_t>(2 * NP1));
            SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
            PipeBarrier<PIPE_V>();
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void DispatchTinyReduce128(
        MicroPtr u0, MicroPtr tPtr, MicroPtr yPtr, __gm__ uint8_t* yGm, uint32_t curRows, const uint64_t (&p64)[NW64],
        bool isZero, bool isDegLt16, uint32_t p0)
    {
        const uint32_t m0 = p0 & 0xFFFEU;
        const uint32_t m1 = m0 & (m0 - 1U);
        const uint32_t m2 = m1 & (m1 - 1U);
        const uint32_t m3 = m2 & (m2 - 1U);
        const bool isPentaOrTri = isDegLt16 && ((p0 & 1U) != 0U) && ((m0 != 0U && m1 == 0U) || (m2 != 0U && m3 == 0U));
        if (__builtin_expect(isPentaOrTri, 1)) {
            const uint32_t e1 = static_cast<uint32_t>(__builtin_ctz(m0));
            const uint32_t e2 = (m1 != 0U) ? static_cast<uint32_t>(__builtin_ctz(m1)) : e1;
            const uint32_t e3 = (m2 != 0U) ? static_cast<uint32_t>(__builtin_ctz(m2)) : e1;
            UbDup32(u0.B(27 * 256), static_cast<int32_t>((0xFFFFFFFFU >> e1) & (0xFFFFFFFFU << (32U - e2))), 1U);
            UbDup32(u0.B(29 * 256), static_cast<int32_t>((0xFFFFFFFFU >> e1) & (0xFFFFFFFFU << (32U - e3))), 1U);
            UbDup32(u0.B(31 * 256), static_cast<int32_t>((0xFFFFFFFFU >> e2) & (0xFFFFFFFFU << (32U - e3))), 1U);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            MicroProcessPenta128B32(u0, yPtr, curRows, e1, e2, e3);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            UbToGmAlign8(yGm, yPtr, curRows * 16U);
            return;
        }
        MicroProcessColdScalar128(tPtr, yPtr, curRows, p64[0], p64[1], isZero);
        UbToGmAlign8(yGm, yPtr, curRows * 16U);
    }

    static __aicore__ __attribute__((always_inline)) inline void StepScalarRem64Word(
        uint64_t (&rem64)[NW64], const uint64_t (&p64)[NW64], uint64_t hw)
    {
#pragma unroll 1
        for (int32_t b = 63; b >= 0; --b) {
            const uint64_t topBit = ((rem64[NW64 - 1] >> 63) ^ (hw >> b)) & 1ULL;
#pragma unroll 1
            for (int32_t k = NW64 - 1; k > 0; --k) {
                rem64[k] = (rem64[k] << 1) | (rem64[k - 1] >> 63);
            }
            rem64[0] <<= 1;
            if (topBit != 0ULL) {
#pragma unroll 1
                for (int32_t k = 0; k < NW64; ++k) {
                    rem64[k] ^= p64[k];
                }
            }
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void ProcessGeneralScalarWide(
        MicroPtr tPtr, MicroPtr yPtr, uint32_t curRows, const uint64_t (&p64)[NW64])
    {
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
#pragma unroll 1
        for (uint32_t r = 0; r < curRows; ++r) {
            const uint32_t inBase64 = r * static_cast<uint32_t>(2 * NW64);
            const uint32_t outBase64 = r * static_cast<uint32_t>(NW64);
            uint64_t rem64[NW64];
#pragma unroll 1
            for (int32_t q = 0; q < NW64; ++q) {
                rem64[q] = 0ULL;
            }
#pragma unroll 1
            for (int32_t q = NW64 - 1; q >= 0; --q) {
                StepScalarRem64Word(rem64, p64, UbLoadU64(tPtr, inBase64 + static_cast<uint32_t>(NW64 + q)));
            }
#pragma unroll 1
            for (int32_t q = 0; q < NW64; ++q) {
                UbStoreU64(
                    yPtr, outBase64 + static_cast<uint32_t>(q),
                    UbLoadU64(tPtr, inBase64 + static_cast<uint32_t>(q)) ^ rem64[q]);
            }
        }
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    }

    static __aicore__ __attribute__((always_inline)) inline void DispatchTinyReduceWide(
        MicroPtr tPtr, MicroPtr yPtr, MicroPtr loPtr, MicroPtr hiPtr, MicroPtr wsPtr, __gm__ uint8_t* yGm,
        uint32_t curRows, const uint64_t (&p64)[NW64], bool isZero, bool isDegLt16, uint32_t p0)
    {
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (isDegLt16) {
            ProcessDegLt16Chunk64(tPtr, yPtr, loPtr, hiPtr, wsPtr, p0);
        } else if (isZero) {
            const uint8_t rt = static_cast<uint8_t>((curRows + 7U) / 8U);
            SetMaskNorm();
            SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
            UbVor(yPtr, tPtr, tPtr, rt, BinaryRepeatParams{1, 2, 2, 8, 16, 16});
            PipeBarrier<PIPE_V>();
        } else {
            ProcessGeneralScalarWide(tPtr, yPtr, curRows, p64);
            UbToGmAlign8(yGm, yPtr, curRows * static_cast<uint32_t>(W_BYTES));
            return;
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        UbToGmAlign8(yGm, yPtr, curRows * static_cast<uint32_t>(W_BYTES));
    }

    static __aicore__ __attribute__((always_inline)) inline void DeinterleaveDegLt16Chunk64(
        MicroPtr tIn, MicroPtr lo, MicroPtr hi, MicroPtr ws)
    {
        if constexpr (NW == 4) {
            MicroEnterGatherCount32();
            UbGatherMask32(ws.I32(0 * 64), tIn, 3U, 8U, 1U, 8U);
            UbGatherMask32(ws.I32(2 * 64), tIn, 4U, 8U, 1U, 8U);
            UbGatherMask32(ws.I32(4 * 64), tIn, 5U, 8U, 1U, 8U);
            UbGatherMask32(ws.I32(6 * 64), tIn, 6U, 8U, 1U, 8U);
            PipeBarrier<PIPE_V>();
#pragma unroll 1
            for (int32_t k = 0; k < 4; ++k) {
                UbGatherMask32(lo.I32(k * 64), ws.I32((2 * k) * 64), 1U, 2U, 1U, 8U);
                UbGatherMask32(hi.I32(k * 64), ws.I32((2 * k) * 64), 2U, 2U, 1U, 8U);
            }
        } else {
            SetMaskNorm();
            SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
            const MicroPtr loAos = ws;
            const MicroPtr hiAos = ws.I32(8 * 64);
            const MicroPtr stg = ws.I32(16 * 64);
            UbVor(loAos, tIn, tIn, 8U, BinaryRepeatParams{1, 2, 2, 8, 16, 16});
            UbVor(hiAos, tIn.B(32), tIn.B(32), 8U, BinaryRepeatParams{1, 2, 2, 8, 16, 16});
            PipeBarrier<PIPE_V>();
            MicroEnterGatherCount32();
#pragma unroll 1
            for (int32_t p = 0; p < 4; ++p) {
                UbGatherMask32(stg.I32((2 * p) * 64), loAos, static_cast<uint8_t>(3 + p), 8U, 1U, 8U);
                UbGatherMask32(stg.I32((8 + 2 * p) * 64), hiAos, static_cast<uint8_t>(3 + p), 8U, 1U, 8U);
            }
            PipeBarrier<PIPE_V>();
#pragma unroll 1
            for (int32_t p = 0; p < 4; ++p) {
                UbGatherMask32(lo.I32(p * 64), stg.I32((2 * p) * 64), 1U, 2U, 1U, 8U);
                UbGatherMask32(lo.I32((4 + p) * 64), stg.I32((2 * p) * 64), 2U, 2U, 1U, 8U);
                UbGatherMask32(hi.I32(p * 64), stg.I32((8 + 2 * p) * 64), 1U, 2U, 1U, 8U);
                UbGatherMask32(hi.I32((4 + p) * 64), stg.I32((8 + 2 * p) * 64), 2U, 2U, 1U, 8U);
            }
        }
        SetMaskNorm();
        SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
        PipeBarrier<PIPE_V>();
    }

    static __aicore__ __attribute__((always_inline)) inline void FoldHiByLow16Poly(
        MicroPtr lo, MicroPtr hi, MicroPtr ws, uint32_t p0)
    {
        const BinaryRepeatParams binCont{1, 1, 1, 8, 8, 8};
        const MicroPtr aBase = ws.I32(32 * 64);
        const MicroPtr bBase = ws.I32((32 + NP1) * 64);
        const MicroPtr sBase = ws.I32((32 + 2 * NP1) * 64);
        const MicroPtr tOr = ws.I32((32 + 3 * NP1) * 64);
        const MicroPtr tAnd = ws.I32((32 + 4 * NP1) * 64);
        if ((p0 & 1U) != 0U) {
            UbVor(tOr, lo, hi, static_cast<uint8_t>(NW), binCont);
            UbVand(tAnd, lo, hi, static_cast<uint8_t>(NW), binCont);
            PipeBarrier<PIPE_V>();
            UbVsub16(lo, tOr, tAnd, static_cast<uint8_t>(NW), binCont);
            PipeBarrier<PIPE_V>();
        }
#pragma unroll 1
        for (int32_t e = 1; e < 16; ++e) {
            if ((p0 & (1U << e)) != 0U) {
                UbVshl32(aBase, hi, static_cast<uint32_t>(e), static_cast<uint8_t>(NW));
                UbVshr32(bBase.I32(64), hi, static_cast<uint32_t>(32U - e), static_cast<uint8_t>(NW));
                PipeBarrier<PIPE_V>();
                UbVor(sBase, aBase, bBase, static_cast<uint8_t>(NP1), binCont);
                PipeBarrier<PIPE_V>();
                UbVor(tOr, lo, sBase, static_cast<uint8_t>(NP1), binCont);
                UbVand(tAnd, lo, sBase, static_cast<uint8_t>(NP1), binCont);
                PipeBarrier<PIPE_V>();
                UbVsub16(lo, tOr, tAnd, static_cast<uint8_t>(NP1), binCont);
                PipeBarrier<PIPE_V>();
            }
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void FoldTopByLow16Poly(
        MicroPtr lo, MicroPtr top, MicroPtr ws, uint32_t p0)
    {
        const BinaryRepeatParams binCont{1, 1, 1, 8, 8, 8};
        const MicroPtr sBase = ws.I32((32 + 2 * NP1) * 64);
        const MicroPtr tOr = ws.I32((32 + 3 * NP1) * 64);
        const MicroPtr tAnd = ws.I32((32 + 4 * NP1) * 64);
        if ((p0 & 1U) != 0U) {
            UbVor(tOr, lo, top, 1U, binCont);
            UbVand(tAnd, lo, top, 1U, binCont);
            PipeBarrier<PIPE_V>();
            UbVsub16(lo, tOr, tAnd, 1U, binCont);
            PipeBarrier<PIPE_V>();
        }
#pragma unroll 1
        for (int32_t e = 1; e < 16; ++e) {
            if ((p0 & (1U << e)) != 0U) {
                UbVshl32(sBase, top, static_cast<uint32_t>(e), 1U);
                PipeBarrier<PIPE_V>();
                UbVor(tOr, lo, sBase, 1U, binCont);
                UbVand(tAnd, lo, sBase, 1U, binCont);
                PipeBarrier<PIPE_V>();
                UbVsub16(lo, tOr, tAnd, 1U, binCont);
                PipeBarrier<PIPE_V>();
            }
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void InterleaveDegLt16Out(
        MicroPtr yOut, MicroPtr lo, MicroPtr ws)
    {
        MicroEnterGatherCount16();
#pragma unroll 1
        for (int32_t w = 0; w < NW; ++w) {
            UbGatherMask16(ws.I16((2 * w) * 80), lo.I32(w * 64), 1U, 1U, 1U, 8U);
            UbGatherMask16(ws.I16((2 * w + 1) * 80), lo.I32(w * 64), 2U, 1U, 1U, 8U);
        }
        SetMaskNorm();
        PipeBarrier<PIPE_V>();
        RawVnchwconvB16(4U, 16U, 1U);
        PipeBarrier<PIPE_V>();
        if constexpr (NW == 4) {
            MicroEnterGatherCount16();
            UbGatherMask16(yOut, ws.I32(16 * 64), 1U, 8U, 1U, 8U);
            SetMaskNorm();
            PipeBarrier<PIPE_V>();
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void ProcessDegLt16Chunk64(
        MicroPtr tIn, MicroPtr yOut, MicroPtr lo, MicroPtr hi, MicroPtr ws, uint32_t p0)
    {
        DeinterleaveDegLt16Chunk64(tIn, lo, hi, ws);
        FoldHiByLow16Poly(lo, hi, ws, p0);
        FoldTopByLow16Poly(lo, lo.I32(NW * 64), ws, p0);
        InterleaveDegLt16Out(yOut, lo, ws);
    }
};

} // namespace NsGf2Poly

#endif
