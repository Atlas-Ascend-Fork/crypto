/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_GF2_POLY_M32_M64_LUT_HPP
#define CANN_CRYPTO_GF2_POLY_M32_M64_LUT_HPP

#include "gf2_poly_m32_m64_ops.hpp"

namespace NsGf2Poly {
namespace DetailM32M64 {

// VA-register UB table builders, LUT reduction table builders, LUT modular reducer, and modulus classifier.

static __aicore__ inline void SwStoreVaEntry(SwBuf tbl, int32_t i32Off, int32_t lane16, uint64_t byteAddr)
{
#if defined(__CCE_AICORE__)
    reinterpret_cast<__ubuf__ volatile uint16_t*>(tbl.p + i32Off)[lane16] = static_cast<uint16_t>(byteAddr >> 5);
#else
    LocalTensor<uint64_t>((uint8_t*)(tbl.p + i32Off)).SetValue(static_cast<uint32_t>(lane16), byteAddr);
#endif
}

static __aicore__ inline void SwLoadVa01(SwBuf tbl, int32_t i32Off)
{
    __ubuf__ uint64_t* p = reinterpret_cast<__ubuf__ uint64_t*>(tbl.p + i32Off);
    vld_va_reg(VA0, p, L128);
    vld_va_reg(VA1, p, H128);
}

static __aicore__ inline void SwLoadVa23(SwBuf tbl, int32_t i32Off)
{
    __ubuf__ uint64_t* p = reinterpret_cast<__ubuf__ uint64_t*>(tbl.p + i32Off);
    vld_va_reg(VA2, p, L128);
    vld_va_reg(VA3, p, H128);
}

static __aicore__ inline void SwStoreVaLinear(SwBuf tbl, int32_t i32Off, uint64_t baseAddr, uint64_t byteStep)
{
#pragma unroll 1
    for (int32_t i = 0; i < 16; ++i) {
        SwStoreVaEntry(tbl, i32Off, i, baseAddr + static_cast<uint64_t>(i) * byteStep);
    }
}

static __aicore__ inline void SwStoreVaDeint2xDst(SwBuf tbl, int32_t i32Off, uint64_t b0, uint64_t b1)
{
#pragma unroll 1
    for (int32_t i = 0; i < 16; ++i) {
        SwStoreVaEntry(tbl, i32Off, i, ((i & 2) ? b1 : b0) + static_cast<uint64_t>(((i >> 1) & 6) + (i & 1)) * 32ULL);
    }
}

static __aicore__ inline void SwStoreVaInt2xDst(SwBuf tbl, int32_t i32Off, uint64_t bd)
{
#pragma unroll 1
    for (int32_t i = 0; i < 16; ++i) {
        SwStoreVaEntry(tbl, i32Off, i, bd + static_cast<uint64_t>((i >> 1) + ((i & 1) << 3)) * 32ULL);
    }
}

static __aicore__ inline void SwStoreVaInt2xSrcFromDeint2x(SwBuf tbl, int32_t i32Off, uint64_t b0, uint64_t b1)
{
#pragma unroll 1
    for (int32_t i = 0; i < 16; ++i) {
        SwStoreVaEntry(tbl, i32Off, i, ((i & 1) ? b1 : b0) + static_cast<uint64_t>((i & 6) + (i >> 3)) * 32ULL);
    }
}

static __aicore__ inline void SwStoreVaInt2xSrcFromDeint4x(SwBuf tbl, int32_t i32Off, uint64_t b0, uint64_t b1)
{
#pragma unroll 1
    for (int32_t k = 0; k < 4; ++k) {
        SwStoreVaEntry(tbl, i32Off, 2 * k, b0 + static_cast<uint64_t>(k) * 32ULL);
        SwStoreVaEntry(tbl, i32Off, 2 * k + 1, b1 + static_cast<uint64_t>(k) * 32ULL);
        SwStoreVaEntry(tbl, i32Off, 8 + 2 * k, b0 + static_cast<uint64_t>(4 + k) * 32ULL);
        SwStoreVaEntry(tbl, i32Off, 8 + 2 * k + 1, b1 + static_cast<uint64_t>(4 + k) * 32ULL);
    }
}

static __aicore__ inline void SwStoreVaDeint4xDst(SwBuf tbl, int32_t i32Off, uint64_t baseAddr, int32_t s)
{
#pragma unroll 1
    for (int32_t c = 0; c < 4; ++c) {
        const uint64_t bc = baseAddr + static_cast<uint64_t>(c * s) * 4ULL;
        SwStoreVaEntry(tbl, i32Off, 2 * c, bc + 0 * 32ULL);
        SwStoreVaEntry(tbl, i32Off, 2 * c + 1, bc + 2 * 32ULL);
        SwStoreVaEntry(tbl, i32Off, 8 + 2 * c, bc + 1 * 32ULL);
        SwStoreVaEntry(tbl, i32Off, 8 + 2 * c + 1, bc + 3 * 32ULL);
    }
}

static __aicore__ inline void SwStoreVaDeint4xSrc(SwBuf tbl, int32_t i32Off, uint64_t bs)
{
#pragma unroll 1
    for (int32_t k = 0; k < 8; ++k) {
        SwStoreVaEntry(tbl, i32Off, k, bs + static_cast<uint64_t>(2 * k) * 32ULL);
        SwStoreVaEntry(tbl, i32Off, 8 + k, bs + static_cast<uint64_t>(2 * k + 1) * 32ULL);
    }
}

static __aicore__ inline void SwStoreVaInt4xDstPass(SwBuf tbl, int32_t i32Off, uint64_t bd, uint64_t dPar)
{
#pragma unroll 1
    for (int32_t k = 0; k < 8; ++k) {
        SwStoreVaEntry(tbl, i32Off, 2 * k, bd + static_cast<uint64_t>(2 * k) * 32ULL + dPar);
        SwStoreVaEntry(tbl, i32Off, 2 * k + 1, bd + static_cast<uint64_t>(16 + 2 * k) * 32ULL + dPar);
    }
}

static __aicore__ inline void SwStoreVaInt4xSrcPass(
    SwBuf tbl, int32_t i32Off, uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3, uint64_t bOff)
{
    SwStoreVaEntry(tbl, i32Off, 0, p0 + bOff + 0 * 32ULL);
    SwStoreVaEntry(tbl, i32Off, 1, p1 + bOff + 0 * 32ULL);
    SwStoreVaEntry(tbl, i32Off, 2, p2 + bOff + 0 * 32ULL);
    SwStoreVaEntry(tbl, i32Off, 3, p3 + bOff + 0 * 32ULL);
    SwStoreVaEntry(tbl, i32Off, 4, p0 + bOff + 2 * 32ULL);
    SwStoreVaEntry(tbl, i32Off, 5, p1 + bOff + 2 * 32ULL);
    SwStoreVaEntry(tbl, i32Off, 6, p2 + bOff + 2 * 32ULL);
    SwStoreVaEntry(tbl, i32Off, 7, p3 + bOff + 2 * 32ULL);
    SwStoreVaEntry(tbl, i32Off, 8, p0 + bOff + 1 * 32ULL);
    SwStoreVaEntry(tbl, i32Off, 9, p1 + bOff + 1 * 32ULL);
    SwStoreVaEntry(tbl, i32Off, 10, p2 + bOff + 1 * 32ULL);
    SwStoreVaEntry(tbl, i32Off, 11, p3 + bOff + 1 * 32ULL);
    SwStoreVaEntry(tbl, i32Off, 12, p0 + bOff + 3 * 32ULL);
    SwStoreVaEntry(tbl, i32Off, 13, p1 + bOff + 3 * 32ULL);
    SwStoreVaEntry(tbl, i32Off, 14, p2 + bOff + 3 * 32ULL);
    SwStoreVaEntry(tbl, i32Off, 15, p3 + bOff + 3 * 32ULL);
}

static __aicore__ inline void SwBrcbU32(SwBuf dst, int32_t dOff, SwBuf src, int32_t sOff, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vbrcb((__ubuf__ uint32_t*)(dst.p + dOff), (__ubuf__ uint32_t*)(src.p + sOff), 1, 8, reps);
#else
    Brcb<uint32_t>(
        LocalTensor<uint32_t>((uint8_t*)(dst.p + dOff)), LocalTensor<uint32_t>((uint8_t*)(src.p + sOff)), reps,
        BrcbRepeatParams(1, 8));
#endif
}

static __aicore__ inline void SwOrLutComb(
    SwBuf dst, int32_t dOff, SwBuf s0, int32_t s0Off, SwBuf s1, int32_t s1Off, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vor((__ubuf__ int16_t*)(dst.p + dOff), (__ubuf__ int16_t*)(s0.p + s0Off), (__ubuf__ int16_t*)(s1.p + s1Off), reps,
        1, 1, 0, 8, 8, 1);
#else
    RawVor(
        LocalTensor<int32_t>((uint8_t*)(dst.p + dOff)), LocalTensor<int32_t>((uint8_t*)(s0.p + s0Off)),
        LocalTensor<int32_t>((uint8_t*)(s1.p + s1Off)), reps, BinaryRepeatParams{1, 1, 0, 8, 8, 1});
#endif
}

static __aicore__ inline void SwAndLutComb(
    SwBuf dst, int32_t dOff, SwBuf s0, int32_t s0Off, SwBuf s1, int32_t s1Off, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vand(
        (__ubuf__ int16_t*)(dst.p + dOff), (__ubuf__ int16_t*)(s0.p + s0Off), (__ubuf__ int16_t*)(s1.p + s1Off), reps,
        1, 1, 0, 8, 8, 1);
#else
    RawVand(
        LocalTensor<int32_t>((uint8_t*)(dst.p + dOff)), LocalTensor<int32_t>((uint8_t*)(s0.p + s0Off)),
        LocalTensor<int32_t>((uint8_t*)(s1.p + s1Off)), reps, BinaryRepeatParams{1, 1, 0, 8, 8, 1});
#endif
}

static __aicore__ inline void SwGatherLutU32(
    SwBuf dst, int32_t dOff, SwBuf lut, int32_t lOff, SwBuf offB, int32_t oOff, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    SetMaskNorm();
    SetVectorMask<uint32_t>(0ULL, FULL_MASK);
    const uint32_t baseAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(lut.p + lOff));
    vgather((__ubuf__ uint32_t*)(dst.p + dOff), (__ubuf__ uint32_t*)(offB.p + oOff), baseAddr, 8U, reps);
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
#else
    Gather<uint32_t>(
        LocalTensor<uint32_t>((uint8_t*)(dst.p + dOff)), LocalTensor<uint32_t>((uint8_t*)(lut.p + lOff)),
        LocalTensor<uint32_t>((uint8_t*)(offB.p + oOff)), 0U, static_cast<uint64_t>(reps) * 64ULL);
#endif
}

static __aicore__ inline void SwInitNibbleLut64(SwBuf lut, int32_t lutOff, uint64_t p64, event_t evtSV)
{
    uint64_t b4[4];
    uint64_t cur = p64;
#pragma unroll 1
    for (int32_t bit = 0; bit < 4; ++bit) {
        b4[bit] = cur;
        const uint64_t msb = cur >> 63;
        cur = (cur << 1) ^ (msb ? p64 : 0ULL);
    }
#pragma unroll 1
    for (int32_t q = 0; q < 16; ++q) {
        uint64_t v = ((q & 1) != 0) ? b4[0] : 0ULL;
        v ^= ((q & 2) != 0) ? b4[1] : 0ULL;
        v ^= ((q & 4) != 0) ? b4[2] : 0ULL;
        v ^= ((q & 8) != 0) ? b4[3] : 0ULL;
        SwStoreU32(lut, lutOff + 0, static_cast<uint32_t>(q), static_cast<uint32_t>(v));
        SwStoreU32(lut, lutOff + 16, static_cast<uint32_t>(q), static_cast<uint32_t>(v >> 32));
    }
    SetFlag<HardEvent::S_V>(evtSV);
    WaitFlag<HardEvent::S_V>(evtSV);
}

template <int32_t NW, int32_t T_CNT>
static __aicore__ __attribute__((always_inline)) inline void SwStoreLutByteBasisWord(
    SwBuf sb0, const uint32_t (&b8)[8][NW], int32_t hb, int32_t outW)
{
    uint32_t lo8[8];
    uint32_t hi32[32];
    const int32_t tIdx = hb * NW + outW;
    lo8[0] = 0U;
#pragma unroll 1
    for (int32_t bit = 0; bit < 3; ++bit) {
        const uint32_t rvLo = b8[bit][outW];
        const int32_t step = 1 << bit;
#pragma unroll 1
        for (int32_t p = 0; p < step; ++p) {
            lo8[step + p] = lo8[p] ^ rvLo;
        }
    }
    hi32[0] = 0U;
#pragma unroll 1
    for (int32_t bit = 0; bit < 5; ++bit) {
        const uint32_t rvHi = b8[3 + bit][outW];
        const int32_t step = 1 << bit;
#pragma unroll 1
        for (int32_t p = 0; p < step; ++p) {
            hi32[step + p] = hi32[p] ^ rvHi;
        }
    }
#pragma unroll 1
    for (int32_t h2 = 0; h2 < 16; ++h2) {
        const uint64_t pairHi = static_cast<uint64_t>(hi32[2 * h2]) | (static_cast<uint64_t>(hi32[2 * h2 + 1]) << 32);
        SwStoreU64(sb0, 0, static_cast<uint32_t>(tIdx * 16 + h2), pairHi);
    }
#pragma unroll 1
    for (int32_t rl = 0; rl < 16; ++rl) {
        const int32_t l2 = rl & 3;
        const uint64_t pairLo = static_cast<uint64_t>(lo8[2 * l2]) | (static_cast<uint64_t>(lo8[2 * l2 + 1]) << 32);
        SwStoreU64(sb0, T_CNT * 64, static_cast<uint32_t>(tIdx * 16 + rl), pairLo);
    }
}

template <uint8_t BRCB_REPS, int32_t T_CNT>
static __aicore__ __attribute__((always_inline)) inline void SwExpandFullLutVec(
    SwBuf lut, int32_t lutOff, SwBuf sb0, SwBuf sb1)
{
    SwBrcbU32(sb1, 0, sb0, 0, BRCB_REPS);
    PipeBarrier<PIPE_V>();
    SetMaskNorm();
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
    SwOrLutComb(sb0, T_CNT * 128, sb1, 0, sb0, T_CNT * 64, BRCB_REPS);
    SwAndLutComb(sb0, T_CNT * 384, sb1, 0, sb0, T_CNT * 64, BRCB_REPS);
    PipeBarrier<PIPE_V>();
    SwSub16(lut, lutOff, sb0, T_CNT * 128, sb0, T_CNT * 384, BRCB_REPS);
    PipeBarrier<PIPE_V>();
}

template <int32_t NW>
static __aicore__ __attribute__((always_inline)) inline void SwInitFullLutCompact(
    SwBuf lut, int32_t lutOff, SwBuf sb0, SwBuf sb1, const uint32_t (&p32)[NW], event_t evtSV)
{
    constexpr int32_t T_CNT = 4 * NW * NW;
    constexpr uint8_t BRCB_REPS = static_cast<uint8_t>(4 * T_CNT);

    uint32_t cur[NW];
#pragma unroll 1
    for (int32_t w = 0; w < NW; ++w) {
        cur[w] = p32[w];
    }

    uint32_t b8[8][NW];
#pragma unroll 1
    for (int32_t hb = 0; hb < 4 * NW; ++hb) {
#pragma unroll 1
        for (int32_t bit = 0; bit < 8; ++bit) {
#pragma unroll 1
            for (int32_t w = 0; w < NW; ++w) {
                b8[bit][w] = cur[w];
            }
            StepPolyMod32<NW>(cur, p32, 1);
        }
#pragma unroll 1
        for (int32_t outW = 0; outW < NW; ++outW) {
            SwStoreLutByteBasisWord<NW, T_CNT>(sb0, b8, hb, outW);
        }
    }

    SetFlag<HardEvent::S_V>(evtSV);
    WaitFlag<HardEvent::S_V>(evtSV);
    SwExpandFullLutVec<BRCB_REPS, T_CNT>(lut, lutOff, sb0, sb1);
}

template <int32_t NW, int32_t S>
static __aicore__ inline void SwReduceFullLutCompactSb01(
    SwBuf sb0, int32_t dstLoOff, int32_t srcLoOff, int32_t srcHiOff, int32_t scrOff, SwBuf sb1, SwBuf lut,
    int32_t lutOff, SwBuf cBase, int32_t m03fcEvenOff, uint8_t reps)
{
    SetMaskNorm();
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);

#pragma unroll 1
    for (int32_t outW = 0; outW < NW; ++outW) {
        SwOr(sb1, 2 * S, sb0, srcLoOff + outW * S, sb0, srcLoOff + outW * S, reps);
        PipeBarrier<PIPE_V>();

#pragma unroll 1
        for (int32_t hb = 0; hb < 4 * NW; ++hb) {
            const int32_t hw = hb >> 2;
            const int32_t bIdx = hb & 3;
            if (bIdx == 0) {
                SwShl32(sb1, 0 * S, sb0, srcHiOff + hw * S, 2U, reps);
            } else {
                SwShr32(sb1, 0 * S, sb0, srcHiOff + hw * S, static_cast<uint32_t>(8 * bIdx - 2), reps);
            }
            PipeBarrier<PIPE_V>();

            SwAndKnownParity<false>(sb0, scrOff + 0 * S, sb1, 0 * S, cBase, m03fcEvenOff, reps);
            PipeBarrier<PIPE_V>();

            const int32_t tIdx = hb * NW + outW;
            SwGatherLutU32(sb1, 1 * S, lut, lutOff + tIdx * 256, sb0, scrOff + 0 * S, reps);
            PipeBarrier<PIPE_V>();

            SetMaskNorm();
            SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
            SwOr(sb0, scrOff + 1 * S, sb1, 2 * S, sb1, 1 * S, reps);
            SwAnd(sb0, scrOff + 2 * S, sb1, 2 * S, sb1, 1 * S, reps);
            PipeBarrier<PIPE_V>();
            SwSub16(sb1, 2 * S, sb0, scrOff + 1 * S, sb0, scrOff + 2 * S, reps);
            PipeBarrier<PIPE_V>();
        }
        SwOr(sb0, dstLoOff + outW * S, sb1, 2 * S, sb1, 2 * S, reps);
        PipeBarrier<PIPE_V>();
    }
}

template <int32_t MAX_EXP>
static __aicore__ __attribute__((always_inline)) inline bool SwExtractLowSubwordExps(uint32_t p0, uint32_t (&exps)[3])
{
    uint32_t found[3] = {1U, 1U, 1U};
    int32_t cnt = 0;
#pragma unroll 1
    for (int32_t e = 1; e < MAX_EXP; ++e) {
        if ((p0 & (1U << e)) != 0U) {
            if (cnt < 3) {
                found[cnt] = static_cast<uint32_t>(e);
            }
            ++cnt;
        }
    }
    if (cnt == 3) {
        exps[0] = found[0];
        exps[1] = found[1];
        exps[2] = found[2];
        return true;
    }
    if (cnt == 1) {
        exps[0] = found[0];
        exps[1] = found[0];
        exps[2] = found[0];
        return true;
    }
    return false;
}

template <int32_t NW>
static __aicore__ inline int32_t ClassifyMrModPoly(const uint32_t (&p32)[NW], uint32_t (&exps)[3])
{
    bool anyNonZero = false;
    for (int32_t w = 0; w < NW; ++w) {
        if (p32[w] != 0U) {
            anyNonZero = true;
        }
    }
    if (!anyNonZero) {
        return 0;
    }
    bool degBoundOk = false;
    if constexpr (NW == 1) {
        degBoundOk = (p32[0] <= 0xFFFFU);
    } else {
        degBoundOk = (p32[1] == 0U);
    }
    if (degBoundOk && (p32[0] & 1U) != 0U) {
        constexpr int32_t MAX_EXP = (NW == 1) ? 16 : 32;
        if (SwExtractLowSubwordExps<MAX_EXP>(p32[0], exps)) {
            return 1;
        }
    }
    return 2;
}

} // namespace DetailM32M64
} // namespace NsGf2Poly

#endif
