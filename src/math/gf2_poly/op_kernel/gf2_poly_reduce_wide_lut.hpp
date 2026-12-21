/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_GF2_POLY_REDUCE_WIDE_LUT_HPP
#define CANN_CRYPTO_GF2_POLY_REDUCE_WIDE_LUT_HPP

#include "gf2_poly_common.hpp"

namespace NsGf2Poly {

using RedPtr = UbPtr;

template <uint32_t BYTES = 736U * 256U>
struct RedUbArena {
#if !defined(__CCE_AICORE__)
    TPipe redPipe;
    TBuf<TPosition::VECCALC> redBuf;
#endif
    __aicore__ __attribute__((always_inline)) inline RedPtr Base()
    {
#if defined(__CCE_AICORE__)
        return RedPtr(reinterpret_cast<__ubuf__ uint8_t*>(0));
#else
        redPipe.InitBuffer(redBuf, BYTES);
        return RedPtr(redBuf.Get<uint8_t>().GetPhyAddr());
#endif
    }
};

static __aicore__ __attribute__((always_inline)) inline void RedEnterNorm16()
{
    SetMaskNorm();
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
}

static __aicore__ __attribute__((always_inline)) inline void RedVnchwconvB16Va2Dst(
    uint8_t repeatTimes, uint16_t dstRepStride, uint16_t srcRepStride)
{
    scatter_vnchwconv_b16(VA2, VA0, repeatTimes, dstRepStride, srcRepStride);
}

static __aicore__ __attribute__((always_inline)) inline void RedPVshl0Copy16(
    RedPtr dst, RedPtr src, uint8_t reps, uint16_t dBS, uint16_t sBS, uint8_t dRS, uint8_t sRS)
{
    UbVshl16Strided(dst, src, 0U, reps, dBS, sBS, dRS, sRS);
}

static __aicore__ __attribute__((always_inline)) inline void RedPVmuls16(
    RedPtr dst, RedPtr src, int16_t scalarVal, uint8_t repeatCnt)
{
#if defined(__CCE_AICORE__)
    vmuls((__ubuf__ int16_t*)dst.p, (__ubuf__ int16_t*)src.p, scalarVal, repeatCnt, 1, 1, 8, 8);
#else
    Muls<int16_t, false>(
        LocalTensor<int16_t>(dst.p), LocalTensor<int16_t>(src.p), scalarVal, MASK_PLACEHOLDER, repeatCnt,
        UnaryRepeatParams{1, 1, 8, 8});
#endif
}

static __aicore__ __attribute__((always_inline)) inline void RedPDup16(RedPtr dst, int16_t fillVal, uint8_t repeatCnt)
{
#if defined(__CCE_AICORE__)
    vector_dup((__ubuf__ int16_t*)dst.p, fillVal, repeatCnt, 1, 1, 8, 8);
#else
    Duplicate<int16_t>(LocalTensor<int16_t>(dst.p), fillVal, static_cast<int32_t>(repeatCnt) * 128);
#endif
}

template <bool USE_FAST_DMA>
static __aicore__ __attribute__((always_inline)) inline void RedDeinterleaveAndPrefetch128(
    RedPtr vaTbl, int32_t buf, int32_t curRows, int32_t tIdx, int32_t numTiles, int64_t coreRows, __gm__ uint8_t* tGm,
    RedPtr inSlot, event_t ev, bool aligned32)
{
    constexpr int32_t TILE_ROWS = 512;
    const uint8_t inReps = static_cast<uint8_t>((curRows + 15) >> 4);
    const uint16_t inDstRS = (inReps == 1U) ? 0U : 2U;
    const uint16_t inSrcRS = (inReps == 1U) ? 0U : 16U;

    UbLoadVa32FromUb(vaTbl.V(buf));
    scatter_vnchwconv_b32(VA0, VA2, inReps, inDstRS, inSrcRS);
    PipeBarrier<PIPE_V>();

    if (tIdx + 2 < numTiles) {
        const int64_t remN = coreRows - static_cast<int64_t>(tIdx + 2) * TILE_ROWS;
        const int32_t nxtRows = static_cast<int32_t>((remN < TILE_ROWS) ? remN : TILE_ROWS);
        __gm__ uint8_t* const nxtGm = tGm + static_cast<int64_t>(tIdx + 2) * (TILE_ROWS * 32);
        SetFlag<HardEvent::V_MTE2>(ev);
        WaitFlag<HardEvent::V_MTE2>(ev);
        if constexpr (USE_FAST_DMA) {
            UbGmToUbFast(inSlot, nxtGm, static_cast<uint32_t>(nxtRows * 32), aligned32);
        } else {
            (void)aligned32;
            UbGmToUbAlign8(inSlot, nxtGm, static_cast<uint32_t>(nxtRows * 32));
        }
        SetFlag<HardEvent::MTE2_V>(ev);
    }
}

static __aicore__ __attribute__((always_inline)) inline void RedInterleaveOut128(
    RedPtr vaTbl, int32_t buf, int32_t curRows, int32_t tIdx, event_t ev)
{
    const uint8_t outReps = static_cast<uint8_t>((curRows + 31) >> 5);
    const uint16_t outDstRS = (outReps == 1U) ? 0U : 16U;
    const uint16_t outSrcRS = (outReps == 1U) ? 0U : 4U;

    UbLoadVa32FromUb(vaTbl.V(2 + buf));
    PipeBarrier<PIPE_V>();
    if (tIdx >= 2) {
        WaitFlag<HardEvent::MTE3_V>(ev);
    }
    scatter_vnchwconv_b32(VA0, VA2, outReps, outDstRS, outSrcRS);
    PipeBarrier<PIPE_V>();
}

static __aicore__ __attribute__((always_inline)) inline void RedStoreLutRowSeeds128(
    RedPtr loSeeds4, RedPtr hiSeeds, int32_t tGlobal, const uint32_t (&lo8)[8], const uint32_t (&hi32)[32])
{
#pragma unroll 1
    for (int32_t h = 0; h < 32; ++h) {
        UbStoreU32(hiSeeds, static_cast<uint32_t>(tGlobal * 32 + h), hi32[h]);
    }
#pragma unroll 1
    for (int32_t rep = 0; rep < 4; ++rep) {
#pragma unroll 1
        for (int32_t l = 0; l < 8; ++l) {
            UbStoreU32(loSeeds4, static_cast<uint32_t>((4 * tGlobal + rep) * 8 + l), lo8[l]);
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void RedPopulateLutSeeds128(
    RedPtr loSeeds4, RedPtr hiSeeds, const uint32_t (&p32)[4])
{
    constexpr int32_t NW = 4;
    uint32_t basis32[32][NW];
    uint32_t cur[NW];
#pragma unroll 1
    for (int32_t w = 0; w < NW; ++w) {
        cur[w] = p32[w];
    }
#pragma unroll 1
    for (int32_t j = 0; j < 32; ++j) {
#pragma unroll 1
        for (int32_t w = 0; w < NW; ++w) {
            basis32[j][w] = cur[w];
        }
        StepPolyMod32<NW>(cur, p32, 1);
    }

    uint32_t lo8[8];
    uint32_t hi32[32];
#pragma unroll 1
    for (int32_t tGlobal = 0; tGlobal < 16; ++tGlobal) {
        const int32_t b = tGlobal >> 2;
        const int32_t w = tGlobal & 3;
        lo8[0] = 0U;
#pragma unroll 1
        for (int32_t bit = 0; bit < 3; ++bit) {
            const uint32_t rv = basis32[8 * b + bit][w];
            const int32_t st = 1 << bit;
#pragma unroll 1
            for (int32_t p = 0; p < st; ++p) {
                lo8[st + p] = lo8[p] ^ rv;
            }
        }
        hi32[0] = 0U;
#pragma unroll 1
        for (int32_t bit = 0; bit < 5; ++bit) {
            const uint32_t rv = basis32[8 * b + 3 + bit][w];
            const int32_t st = 1 << bit;
#pragma unroll 1
            for (int32_t p = 0; p < st; ++p) {
                hi32[st + p] = hi32[p] ^ rv;
            }
        }
        RedStoreLutRowSeeds128(loSeeds4, hiSeeds, tGlobal, lo8, hi32);
    }
}

static __aicore__ __attribute__((always_inline)) inline void RedInitStepLut32(RedPtr u, const uint32_t (&p32)[4])
{
    constexpr uint8_t V_LIMB = 8U;
    const RedPtr mask3FC = u.V(200);
    const RedPtr lut32 = u.V(354);
    const RedPtr loSeeds4 = u.V(418);
    const RedPtr hiSeeds = u.V(426);
    const RedPtr tCopy = u.V(434);
    const RedPtr hiExp = u.V(576);
    const RedPtr tOdd = u.V(641);

    RedEnterNorm16();
    UbDup32(mask3FC, static_cast<int32_t>(0x000003FC), V_LIMB);
    PipeBarrier<PIPE_V>();

    RedPopulateLutSeeds128(loSeeds4, hiSeeds, p32);
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);

    const BinaryRepeatParams lutComb{1, 1, 0, 8, 8, 1};
    const BinaryRepeatParams binCont{1, 1, 1, 8, 8, 8};
#pragma unroll 1
    for (int32_t q = 0; q < 2; ++q) {
        const int32_t byteOff = q * 1024;
        UbBrcb32(hiExp, hiSeeds.B(byteOff), 32U);
        PipeBarrier<PIPE_V>();
        RedEnterNorm16();
        UbVor(tCopy, hiExp, loSeeds4.B(byteOff), 32U, lutComb);
        UbVand(tOdd, hiExp, loSeeds4.B(byteOff), 32U, lutComb);
        PipeBarrier<PIPE_V>();
        UbVsub16(lut32.V(q * 32), tCopy, tOdd, 32U, binCont);
        PipeBarrier<PIPE_V>();
    }
}

static __aicore__ __attribute__((always_inline)) inline void RedApplyStepLutByte128(
    RedPtr u, RedPtr dstSpan, RedPtr hiW, int32_t b)
{
    constexpr int32_t V_LIMB = 8;
    const BinaryRepeatParams binCont{1, 1, 1, 8, 8, 8};
    const RedPtr offO = u.V(192);
    const RedPtr mask3FC = u.V(200);
    const RedPtr tAnd = u.V(209);
    const RedPtr tOr = u.V(289);
    const RedPtr lut32 = u.V(354);
    const RedPtr shE = u.V(576);
    const RedPtr gE = u.V(608);

    RedEnterNorm16();
    if (b == 0) {
        UbVshl32(shE, hiW, 2U, static_cast<uint8_t>(V_LIMB));
    } else {
        UbVshr32(shE, hiW, static_cast<uint32_t>(8 * b - 2), static_cast<uint8_t>(V_LIMB));
    }
    PipeBarrier<PIPE_V>();
    UbVand(offO, shE, mask3FC, static_cast<uint8_t>(V_LIMB), binCont);
    PipeBarrier<PIPE_V>();
#pragma unroll 1
    for (int32_t w = 0; w < 4; ++w) {
        UbGatherU32(gE.V(w * V_LIMB), lut32.B((b * 4 + w) * 1024), offO, static_cast<uint8_t>(V_LIMB));
    }
    RedEnterNorm16();
    PipeBarrier<PIPE_V>();
    UbVor(tOr, dstSpan, gE, 32U, binCont);
    UbVand(tAnd, dstSpan, gE, 32U, binCont);
    PipeBarrier<PIPE_V>();
    UbVsub16(dstSpan, tOr, tAnd, 32U, binCont);
    PipeBarrier<PIPE_V>();
}

static __aicore__ __attribute__((always_inline)) inline void RedReduceStepLut32Tile(
    RedPtr u, RedPtr vaTbl, int32_t buf, int32_t curRows, int32_t tIdx, int32_t numTiles, int64_t coreRows,
    __gm__ uint8_t* tGm, RedPtr inSlot, event_t ev)
{
    constexpr int32_t V_LIMB = 8;
    const RedPtr soaContig = u.V(128);
    const RedPtr hiTmp = u.V(257);
    const RedPtr ySoa = u.V(608);

    RedDeinterleaveAndPrefetch128<false>(vaTbl, buf, curRows, tIdx, numTiles, coreRows, tGm, inSlot, ev, false);

    RedEnterNorm16();
    RedPVshl0Copy16(soaContig.V(32), hiTmp, 32U, 1U, 1U, 8U, 8U);
    PipeBarrier<PIPE_V>();

#pragma unroll 1
    for (int32_t idx = 7; idx >= 4; --idx) {
        const RedPtr hiW = soaContig.V(idx * V_LIMB);
        const RedPtr dstSpan = soaContig.V((idx - 4) * V_LIMB);
#pragma unroll 1
        for (int32_t b = 0; b < 4; ++b) {
            RedApplyStepLutByte128(u, dstSpan, hiW, b);
        }
    }

    RedPVshl0Copy16(ySoa, soaContig, 32U, 1U, 1U, 8U, 8U);
    RedInterleaveOut128(vaTbl, buf, curRows, tIdx, ev);
}

} // namespace NsGf2Poly

#endif
