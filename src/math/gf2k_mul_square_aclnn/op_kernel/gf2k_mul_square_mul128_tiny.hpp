/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GF2K_MUL_SQUARE_MUL128_TINY_HPP
#define GF2K_MUL_SQUARE_MUL128_TINY_HPP

#include "gf2k_mul_square_mul128_tiny_core.hpp"

namespace Gf2kKernel {

#if !defined(__DAV_C220_CUBE__)

__aicore__ inline __attribute__((always_inline)) void TinyInitMasks(uint32_t initRepZ)
{
    using L = LayoutKaraTiny;
    InitClMul16MaskPair(L::kMasks1, L::kMasks2);
    Duplicate<uint16_t, false>(
        BindUb<uint16_t>(L::kZeroBuf, initRepZ * 128U), static_cast<uint16_t>(0U), 128ULL,
        static_cast<uint8_t>(initRepZ), 1U, 8U);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void TinyUnpackIn(
    uint64_t ubBase, uint32_t nRepTD, uint32_t halfB, uint16_t repDstIn, uint16_t repSrcIn)
{
    using L = LayoutKaraTiny;
    uint64_t lSrc[16];
    uint64_t lDst[16];
    const uint64_t zeroB = ubBase + L::kZeroBuf;
    const TransDataTo5HDParams tdIn{false, false, static_cast<uint8_t>(nRepTD), repDstIn, repSrcIn};

    for (uint32_t op = 0U; op < 2U; ++op) {
        const uint64_t rawB = ubBase + ((op == 0U) ? L::kRawA : L::kRawB);
        const uint64_t dstB = ubBase + ((op == 0U) ? L::kMB2 : L::kMB1);
        for (uint32_t i = 0U; i < 8U; ++i) {
            lSrc[2U * i] = rawB + i * 32U;
            lSrc[2U * i + 1U] = zeroB;
            const uint32_t lOff = (((i & 1U) ? 9U : 0U) + ((i & 2U) ? 3U : 0U) + ((i & 4U) ? 1U : 0U)) * 256U;
            lDst[i] = dstB + lOff;
            lDst[8U + i] = dstB + lOff + halfB;
        }
        TransDataTo5HD<uint16_t>(lDst, lSrc, tdIn);
    }
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void TinyPackOut(
    uint64_t ubBase, uint32_t nRepTD, uint32_t halfB, uint16_t repDstOut, uint16_t repSrcOut)
{
    using L = LayoutKaraTiny;
    uint64_t lSrc[16];
    uint64_t lDst[16];
    const uint64_t cLo = ubBase + L::kMB2;
    const uint64_t cHi = ubBase + L::kMB0 + 3072U;
    const uint64_t outB = ubBase + L::kOutC;
    const uint64_t dumB = ubBase + L::kMB1;
    for (uint32_t w = 0U; w < 4U; ++w) {
        const uint32_t wOff = w * 256U;
        lSrc[2U * w] = cLo + wOff;
        lSrc[2U * w + 1U] = cHi + wOff;
        lSrc[8U + 2U * w] = cLo + wOff + halfB;
        lSrc[8U + 2U * w + 1U] = cHi + wOff + halfB;
    }
    for (uint32_t i = 0U; i < 8U; ++i) {
        lDst[2U * i] = outB + i * 32U;
        lDst[2U * i + 1U] = dumB + i * 32U;
    }
    TransDataTo5HD<uint16_t>(
        lDst, lSrc, TransDataTo5HDParams{false, false, static_cast<uint8_t>(nRepTD), repDstOut, repSrcOut});
}

struct TinyTileParams {
    uint32_t nRepTD;
    uint32_t halfB;
    uint16_t blkLen;
    uint16_t srcGap;
    uint8_t clmR8;
    uint16_t repS1;
    uint16_t repS8;
};

__aicore__ inline __attribute__((always_inline)) TinyTileParams MakeTinyTileParams(uint32_t rows)
{
    const uint32_t nRepTD = (rows + 15U) >> 4U;
    const uint32_t oddBlks = (rows + 14U) >> 4U;
    const uint16_t blkLen = static_cast<uint16_t>(nRepTD + oddBlks);
    return TinyTileParams{
        nRepTD,
        nRepTD * 32U,
        blkLen,
        static_cast<uint16_t>(8U - blkLen),
        static_cast<uint8_t>((27U * static_cast<uint32_t>(blkLen) + 7U) >> 3U),
        static_cast<uint16_t>((nRepTD > 1U) ? 1U : 0U),
        static_cast<uint16_t>((nRepTD > 1U) ? 8U : 0U)};
}

__aicore__ inline __attribute__((always_inline)) void TinyExecAndStore(
    uint64_t ubBase, const TinyTileParams& tp, GM_ADDR c, uint64_t gByte, uint32_t curBytes)
{
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    TinyUnpackIn(ubBase, tp.nRepTD, tp.halfB, tp.repS1, tp.repS8);
    Kara128TinyComputeCore(tp.blkLen, tp.srcGap, tp.clmR8);
    TinyPackOut(ubBase, tp.nRepTD, tp.halfB, tp.repS8, tp.repS1);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    CopyUbToGmSafe(c, gByte, LayoutKaraTiny::kOutC, 1024U, curBytes);
}

static __aicore__ __attribute__((noinline, cold, unused)) void Mul128TinySlowPath(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, uint32_t rowBegin, uint32_t myRows)
{
    using L = LayoutKaraTiny;
    SetFullMaskNorm();
    const uint32_t initRepZ = (myRows >= L::kTile) ? 4U : ((myRows + 15U) >> 4U);
    TinyInitMasks(initRepZ);

    const uint64_t ubBase = reinterpret_cast<uint64_t>(BindUb<uint8_t>(0U, 1U).GetPhyAddr());
    for (uint32_t rOff = 0U; rOff < myRows; rOff += L::kTile) {
        const uint32_t curRows = ((myRows - rOff) < L::kTile) ? (myRows - rOff) : L::kTile;
        const uint64_t gByte = static_cast<uint64_t>(rowBegin + rOff) * 16ULL;
        const uint32_t curBytes = curRows * 16U;
        if (rOff > 0U) {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }
        CopyGmToUbSafe(L::kRawA, 1024U, a, gByte, curBytes);
        CopyGmToUbSafe(L::kRawB, 1024U, b, gByte, curBytes);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        const TinyTileParams tp = MakeTinyTileParams(curRows);
        TinyExecAndStore(ubBase, tp, c, gByte, curBytes);
        if (rOff + L::kTile < myRows) {
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        }
    }
}

__aicore__ inline __attribute__((always_inline)) void RunMul128Tiny(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, uint32_t rowBegin, uint32_t myRows, uint32_t totalN)
{
    if (myRows == 0U || rowBegin >= totalN) {
        return;
    }
    using L = LayoutKaraTiny;
    const uint64_t gm0 = static_cast<uint64_t>(rowBegin) * 16ULL;
    const uint32_t bytes = myRows * 16U;
    GlobalTensor<uint8_t> aGm;
    GlobalTensor<uint8_t> bGm;
    aGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(a));
    bGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(b));
    const DataCopyParams inP{1U, static_cast<uint16_t>((bytes + 31U) >> 5U), 0U, 0U};
    DataCopy(BindUb<uint8_t>(L::kRawA, 1024U), aGm[gm0], inP);
    DataCopy(BindUb<uint8_t>(L::kRawB, 1024U), bGm[gm0], inP);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    ICachePreLoad(4);

    SetFullMaskNorm();
    const TinyTileParams tp = MakeTinyTileParams(myRows);
    TinyInitMasks(tp.nRepTD);
    const uint64_t ubBase = reinterpret_cast<uint64_t>(BindUb<uint8_t>(0U, 1U).GetPhyAddr());
    TinyExecAndStore(ubBase, tp, c, gm0, bytes);
}

#endif // !defined(__DAV_C220_CUBE__)

} // namespace Gf2kKernel

#endif
