/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GF2K_MUL_SQUARE_MUL128_SB8_DRIVER_HPP
#define GF2K_MUL_SQUARE_MUL128_SB8_DRIVER_HPP

#include "gf2k_mul_square_mul128_sb8_rec.hpp"
#include "gf2k_mul_square_scalar.h"

namespace Gf2kKernel {

#if !defined(__DAV_C220_CUBE__)

__aicore__ inline __attribute__((always_inline)) void Kara128CoreStage1(GM_ADDR cGm, uint64_t tileCByteOff)
{
    constexpr uint32_t kMB0 = Layout2048::kMB0;
    constexpr uint32_t kMB1 = Layout2048::kMB1;
    constexpr uint32_t kMB2 = Layout2048::kMB2;

    Kara32Sb8(Layout2048::kA0, Layout2048::kA0 + 4096U, Layout2048::kB0, Layout2048::kB0 + 4096U, 0U, 0U);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    Sb8CopyUbToGm(cGm, tileCByteOff, kMB1, 16384U);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);

    Kara32Sb8(Layout2048::kA1, Layout2048::kA1 + 4096U, Layout2048::kB1, Layout2048::kB1 + 4096U, 0U, 5U);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    Sb8CopyUbToGm(cGm, tileCByteOff + 16384ULL, kMB1, 16384U);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);

    OaVec(kMB0, kMB0 + 8448U, Layout2048::kA0, Layout2048::kA1, 32U);
    OaVec(kMB2, kMB2 + 8448U, Layout2048::kB0, Layout2048::kB1, 32U);
    PipeBarrier<PIPE_V>();
    SubVec(kMB2 + 20480U, kMB0, kMB0 + 8448U, 32U);
    SubVec(kMB0 + 20480U, kMB2, kMB2 + 8448U, 32U);
    PipeBarrier<PIPE_V>();

    Kara32Sb8(kMB2 + 20480U, kMB2 + 24576U, kMB0 + 20480U, kMB0 + 24576U, 2U, 5U);

    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    Sb8CopyGmToUb(kMB0 + 17152U, cGm, tileCByteOff + 0ULL, 8192U);
    Sb8CopyGmToUb(kMB2 + 17152U, cGm, tileCByteOff + 8192ULL, 8192U);
    Sb8CopyGmToUb(kMB0 + 25600U, cGm, tileCByteOff + 16384ULL, 8192U);
    Sb8CopyGmToUb(kMB2 + 25600U, cGm, tileCByteOff + 24576ULL, 8192U);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
}

__aicore__ inline __attribute__((always_inline)) void Kara128CoreStage2(GM_ADDR cGm, uint64_t tileCByteOff)
{
    constexpr uint32_t kMB0 = Layout2048::kMB0;
    constexpr uint32_t kMB1 = Layout2048::kMB1;
    constexpr uint32_t kMB2 = Layout2048::kMB2;

    OaVec(kMB0, kMB0 + 8448U, Layout2048::kA0, Layout2048::kA2, 32U);
    OaVec(kMB2, kMB2 + 8448U, Layout2048::kB0, Layout2048::kB2, 32U);
    PipeBarrier<PIPE_V>();
    SubVec(Layout2048::kA0, kMB0, kMB0 + 8448U, 32U);
    SubVec(Layout2048::kB0, kMB2, kMB2 + 8448U, 32U);
    PipeBarrier<PIPE_V>();

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Rec64(kMB0 + 17152U, kMB2 + 17152U, kMB0 + 25600U, kMB2 + 25600U, 0U);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    Sb8CopyUbToGm(cGm, tileCByteOff, kMB1, 32768U);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);

    OaVec(kMB0 + 25600U, kMB0 + 29952U, Layout2048::kA1 + 4096U, Layout2048::kA3Hi, 16U);
    OaVec(kMB2 + 25600U, kMB2 + 29952U, Layout2048::kB1 + 4096U, Layout2048::kB3Hi, 16U);
    CopyUbBytesVec(kMB0 + 17152U, Layout2048::kA3Lo, 4096U);
    CopyUbBytesVec(kMB2 + 17152U, Layout2048::kB3Lo, 4096U);
    PipeBarrier<PIPE_V>();
    SubVec(Layout2048::kA1 + 4096U, kMB0 + 25600U, kMB0 + 29952U, 16U);
    SubVec(Layout2048::kB1 + 4096U, kMB2 + 25600U, kMB2 + 29952U, 16U);
    OaVec(kMB1 + 32768U, kMB1 + 37120U, Layout2048::kA1, kMB0 + 17152U, 16U);
    OaVec(kMB1 + 41472U, kMB1 + 45824U, Layout2048::kB1, kMB2 + 17152U, 16U);
    PipeBarrier<PIPE_V>();
    SubVec(Layout2048::kA1, kMB1 + 32768U, kMB1 + 37120U, 16U);
    SubVec(Layout2048::kB1, kMB1 + 41472U, kMB1 + 45824U, 16U);
    PipeBarrier<PIPE_V>();
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
}

__aicore__ inline __attribute__((always_inline)) void Kara128RunFinalTriad()
{
    constexpr uint32_t kMB0 = Layout2048::kMB0;
    constexpr uint32_t kMB2 = Layout2048::kMB2;

    Kara32Sb8(Layout2048::kA0, Layout2048::kA0 + 4096U, Layout2048::kB0, Layout2048::kB0 + 4096U, 0U, 0U);
    OaVec(kMB0, kMB0 + 8448U, Layout2048::kA0, Layout2048::kA1, 32U);
    OaVec(kMB2, kMB2 + 8448U, Layout2048::kB0, Layout2048::kB1, 32U);
    PipeBarrier<PIPE_V>();
    SubVec(Layout2048::kA0, kMB0, kMB0 + 8448U, 32U);
    SubVec(Layout2048::kB0, kMB2, kMB2 + 8448U, 32U);
    PipeBarrier<PIPE_V>();

    Kara32Sb8(Layout2048::kA1, Layout2048::kA1 + 4096U, Layout2048::kB1, Layout2048::kB1 + 4096U, 0U, 3U);
    Kara32Sb8(Layout2048::kA0, Layout2048::kA0 + 4096U, Layout2048::kB0, Layout2048::kB0 + 4096U, 3U, 4U);
    Rec64(Layout2048::kB1, Layout2048::kA1, Layout2048::kB0, Layout2048::kA0, 2U);
}

__aicore__ inline __attribute__((always_inline)) void Kara128CoreStage3(
    GM_ADDR cGm, uint64_t tileCByteOff, uint32_t doRed87)
{
    constexpr uint32_t kMB0 = Layout2048::kMB0;
    constexpr uint32_t kMB1 = Layout2048::kMB1;
    constexpr uint32_t kMB2 = Layout2048::kMB2;

    Kara32Sb8(Layout2048::kA2, Layout2048::kA2 + 4096U, Layout2048::kB2, Layout2048::kB2 + 4096U, 1U, 0U);
    OaVec(kMB0, kMB0 + 4352U, Layout2048::kA2 + 4096U, Layout2048::kA3Hi, 16U);
    OaVec(kMB2, kMB2 + 4352U, Layout2048::kB2 + 4096U, Layout2048::kB3Hi, 16U);
    CopyUbBytesVec(kMB1 + 256U, Layout2048::kA3Lo, 4096U);
    CopyUbBytesVec(kMB1 + 4352U, Layout2048::kB3Lo, 4096U);
    PipeBarrier<PIPE_V>();
    SubVec(Layout2048::kA2 + 4096U, kMB0, kMB0 + 4352U, 16U);
    SubVec(Layout2048::kB2 + 4096U, kMB2, kMB2 + 4352U, 16U);
    OaVec(kMB0 + 8704U, kMB0 + 13056U, Layout2048::kA2, kMB1 + 256U, 16U);
    OaVec(kMB2 + 8704U, kMB2 + 13056U, Layout2048::kB2, kMB1 + 4352U, 16U);
    PipeBarrier<PIPE_V>();
    SubVec(Layout2048::kA2, kMB0 + 8704U, kMB0 + 13056U, 16U);
    SubVec(Layout2048::kB2, kMB2 + 8704U, kMB2 + 13056U, 16U);
    PipeBarrier<PIPE_V>();

    Kara32Sb8(Layout2048::kA3Lo, Layout2048::kA3Hi, Layout2048::kB3Lo, Layout2048::kB3Hi, 0U, 1U);
    Kara32Sb8(Layout2048::kA2, Layout2048::kA2 + 4096U, Layout2048::kB2, Layout2048::kB2 + 4096U, 2U, 2U);
    CopyUbBytesVec(kMB0 + 17152U, Layout2048::kB3Hi, 4096U);
    CopyUbBytesVec(kMB0 + 21248U, Layout2048::kA3Lo, 4096U);
    CopyUbBytesVec(kMB2 + 17152U, Layout2048::kA3Hi, 4096U);
    CopyUbBytesVec(kMB2 + 21248U, Layout2048::kB3Lo, 4096U);
    CopyUbBytesVec(kMB0 + 25600U, Layout2048::kA2, 8192U);
    CopyUbBytesVec(kMB2 + 25600U, Layout2048::kB2, 8192U);
    PipeBarrier<PIPE_V>();

    Rec64(kMB0 + 17152U, kMB2 + 17152U, kMB0 + 25600U, kMB2 + 25600U, 1U);
    Kara128RunFinalTriad();
    L0RecAndRed87(cGm, tileCByteOff, doRed87, 0U);
}

static __aicore__ __attribute__((noinline, unused)) void Kara128Core2048(
    GM_ADDR cGm, uint64_t tileCByteOff, uint32_t doRed87)
{
    SetFullMaskNorm();
    Kara128CoreStage1(cGm, tileCByteOff);
    Kara128CoreStage2(cGm, tileCByteOff);
    Kara128CoreStage3(cGm, tileCByteOff, doRed87);
}

__aicore__ inline __attribute__((always_inline)) void Chunk512TransformIn(uint32_t waitPriorMte3)
{
    constexpr uint32_t kMB0 = Layout2048::kMB0;
    constexpr uint32_t kMB1 = Layout2048::kMB1;
    constexpr uint32_t kMB2 = Layout2048::kMB2;

    Stockham15Fwd(
        Layout2048::kRawA, kMB2, kMB1, kMB0 + 256U, Layout2048::kMaskM2, Layout2048::kMaskM1, Layout2048::kMaskM0, 32U);
    if (waitPriorMte3 != 0U) {
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        if (waitPriorMte3 == 2U) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        }
    }
    Td16In32(kMB1, Layout2048::kA0, Layout2048::kA1, kMB1 + 16896U, kMB1 + 25344U);
    Stockham15Fwd(
        Layout2048::kRawB, kMB0, kMB1, kMB2 + 256U, Layout2048::kMaskM0, Layout2048::kMaskM1, Layout2048::kMaskM2, 32U);
    Td16In32(kMB1, Layout2048::kB0, Layout2048::kB1, kMB1 + 33792U, kMB1 + 42240U);
}

__aicore__ inline __attribute__((always_inline)) void Chunk512PackThreeLanes()
{
    constexpr uint32_t kMB0 = Layout2048::kMB0;
    constexpr uint32_t kMB1 = Layout2048::kMB1;
    constexpr uint32_t kMB2 = Layout2048::kMB2;
    constexpr uint32_t kP2A2 = kMB1 + 16896U;
    constexpr uint32_t kP2A3 = kMB1 + 25344U;
    constexpr uint32_t kP2B2 = kMB1 + 33792U;
    constexpr uint32_t kP2B3 = kMB1 + 42240U;
    const CopyRepeatParams cpLane{1U, 1U, 8U, 8U};

    OaVec(kMB0, kMB0 + 8448U, Layout2048::kA0, kP2A2, 32U);
    OaVec(kMB0 + 16896U, kMB0 + 25344U, Layout2048::kA1, kP2A3, 32U);
    OaVec(kMB2, kMB2 + 8448U, Layout2048::kB0, kP2B2, 32U);
    OaVec(kMB2 + 16896U, kMB2 + 25344U, Layout2048::kB1, kP2B3, 32U);
    PipeBarrier<PIPE_V>();

    SubVec(kMB1, kMB0, kMB0 + 8448U, 32U);
    SubVec(kMB1 + 8192U, kMB0 + 16896U, kMB0 + 25344U, 32U);
    Copy<uint16_t, true>(
        BindUb<uint16_t>(Layout2048::kA0 + 64U, 4096U), BindUb<uint16_t>(kP2A2, 4096U), 32ULL, 32U, cpLane);
    Copy<uint16_t, false>(
        BindUb<uint16_t>(Layout2048::kA1 + 64U, 4096U), BindUb<uint16_t>(kP2A3, 4096U), MASK_PLACEHOLDER, 32U, cpLane);
    Copy<uint16_t, false>(
        BindUb<uint16_t>(Layout2048::kB0 + 64U, 4096U), BindUb<uint16_t>(kP2B2, 4096U), MASK_PLACEHOLDER, 32U, cpLane);
    Copy<uint16_t, false>(
        BindUb<uint16_t>(Layout2048::kB1 + 64U, 4096U), BindUb<uint16_t>(kP2B3, 4096U), MASK_PLACEHOLDER, 32U, cpLane);
    ResetMask();
    PipeBarrier<PIPE_V>();

    SubVec(kP2A2, kMB2, kMB2 + 8448U, 32U);
    SubVec(kP2A3, kMB2 + 16896U, kMB2 + 25344U, 32U);
    Copy<uint16_t, true>(
        BindUb<uint16_t>(Layout2048::kA0 + 128U, 4096U), BindUb<uint16_t>(kMB1, 4096U), 32ULL, 32U, cpLane);
    Copy<uint16_t, false>(
        BindUb<uint16_t>(Layout2048::kA1 + 128U, 4096U), BindUb<uint16_t>(kMB1 + 8192U, 4096U), MASK_PLACEHOLDER, 32U,
        cpLane);
    PipeBarrier<PIPE_V>();

    Copy<uint16_t, false>(
        BindUb<uint16_t>(Layout2048::kB0 + 128U, 4096U), BindUb<uint16_t>(kP2A2, 4096U), MASK_PLACEHOLDER, 32U, cpLane);
    Copy<uint16_t, false>(
        BindUb<uint16_t>(Layout2048::kB1 + 128U, 4096U), BindUb<uint16_t>(kP2A3, 4096U), MASK_PLACEHOLDER, 32U, cpLane);
    ResetMask();
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void Chunk512PackLanes(uint32_t waitPriorMte3)
{
    Chunk512TransformIn(waitPriorMte3);
    Chunk512PackThreeLanes();
}

__aicore__ inline __attribute__((always_inline)) void Chunk512CoreAndUnpack(GM_ADDR cGm)
{
    constexpr uint32_t kMB0 = Layout2048::kMB0;
    constexpr uint32_t kMB1 = Layout2048::kMB1;
    constexpr uint32_t kMB2 = Layout2048::kMB2;
    const CopyRepeatParams cpLane{1U, 1U, 8U, 8U};

    Kara128RunFinalTriad();

    Copy<uint16_t, true>(BindUb<uint16_t>(kMB0, 8192U), BindUb<uint16_t>(kMB1, 8192U), 32ULL, 64U, cpLane);
    Copy<uint16_t, false>(
        BindUb<uint16_t>(kMB0 + 16384U, 8192U), BindUb<uint16_t>(kMB1 + 16384U, 8192U), MASK_PLACEHOLDER, 64U, cpLane);
    Copy<uint16_t, false>(
        BindUb<uint16_t>(kMB0 + 32768U, 8192U), BindUb<uint16_t>(kMB1 + 16448U, 8192U), MASK_PLACEHOLDER, 64U, cpLane);
    Copy<uint16_t, false>(
        BindUb<uint16_t>(kMB2 + 256U, 8192U), BindUb<uint16_t>(kMB1 + 128U, 8192U), MASK_PLACEHOLDER, 64U, cpLane);
    Copy<uint16_t, false>(
        BindUb<uint16_t>(kMB2 + 16640U, 8192U), BindUb<uint16_t>(kMB1 + 16512U, 8192U), MASK_PLACEHOLDER, 64U, cpLane);
    Copy<uint16_t, false>(
        BindUb<uint16_t>(kMB2 + 33024U, 8192U), BindUb<uint16_t>(kMB1 + 64U, 8192U), MASK_PLACEHOLDER, 64U, cpLane);
    ResetMask();
    PipeBarrier<PIPE_V>();

    L0RecAndRed87(cGm, 0ULL, 1U, 1U);
}

static __aicore__ __attribute__((noinline, unused)) void RunOneChunk512LanePacked(
    GM_ADDR aGm, GM_ADDR bGm, GM_ADDR cGm, uint64_t gByteOff, uint32_t curRows, uint64_t nxtByteOff, uint32_t nxtRows,
    uint32_t waitPriorMte3, bool signalFinalMte3)
{
    SetFullMaskNorm();
    Chunk512PackLanes(waitPriorMte3);
    Chunk512CoreAndUnpack(cGm);
    Sb8PrefetchNextPair(aGm, bGm, nxtByteOff, nxtRows);

    Td16Out32(Layout2048::kDLo, Layout2048::kMB0);
    Stockham15Inv(
        Layout2048::kMB0, Layout2048::kOutCLo, Layout2048::kMB2 + 256U, Layout2048::kMaskM0, Layout2048::kMaskM1,
        Layout2048::kMaskM2, 32U);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    Sb8CopyUbToGm(cGm, gByteOff, Layout2048::kOutCLo, curRows * 16U);
    if (nxtRows > 0U || signalFinalMte3) {
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }
}

static __aicore__ __attribute__((noinline, cold, unused)) void Mul128ScalarTail(
    GM_ADDR aGm, GM_ADDR bGm, GM_ADDR cGm, uint64_t gByteOff, uint32_t curRows)
{
    constexpr uint32_t kUbA = Layout2048::kMB0;
    constexpr uint32_t kUbB = Layout2048::kMB0 + 256U;
    constexpr uint32_t kUbC = Layout2048::kMB0 + 512U;
    const uint32_t nBytes = curRows * 16U;

    Sb8CopyGmToUb(kUbA, aGm, gByteOff, nBytes);
    Sb8CopyGmToUb(kUbB, bGm, gByteOff, nBytes);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

    __ubuf__ uint64_t* pA = reinterpret_cast<__ubuf__ uint64_t*>(BindUb<uint8_t>(kUbA, 1U).GetPhyAddr());
    __ubuf__ uint64_t* pB = reinterpret_cast<__ubuf__ uint64_t*>(BindUb<uint8_t>(kUbB, 1U).GetPhyAddr());
    __ubuf__ uint64_t* pC = reinterpret_cast<__ubuf__ uint64_t*>(BindUb<uint8_t>(kUbC, 1U).GetPhyAddr());
    for (uint32_t r = 0U; r < curRows; ++r) {
        uint64_t z0 = 0ULL;
        uint64_t z1 = 0ULL;
        Gf2kScalar::Mul128Mod87(pA[r * 2U], pA[r * 2U + 1U], pB[r * 2U], pB[r * 2U + 1U], z0, z1);
        pC[r * 2U] = z0;
        pC[r * 2U + 1U] = z1;
    }

    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    Sb8CopyUbToGm(cGm, gByteOff, kUbC, nBytes);
}

__aicore__ inline __attribute__((always_inline)) void Sb8InitFirstBatch(
    GM_ADDR a, GM_ADDR b, uint64_t g0, uint32_t c0, bool& masksReady)
{
    Sb8CopyGmToUb(Layout2048::kRawA, a, g0, c0 * 16U);
    Sb8CopyGmToUb(Layout2048::kRawB, b, g0, c0 * 16U);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    ICachePreLoad(7);
    InitStockhamMasks();
    masksReady = true;
}

__aicore__ inline __attribute__((always_inline)) void RunMul128FullTiles(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, uint32_t rowBegin, uint32_t firstRows, uint32_t numTiles, uint32_t tailRows,
    uint32_t& rowCursor, uint32_t& priorMte3, bool& masksReady)
{
    const uint32_t c0 = (firstRows > 0U) ? firstRows : Layout2048::kTile;
    Sb8InitFirstBatch(a, b, static_cast<uint64_t>(rowBegin) * 16ULL, c0, masksReady);

    for (uint32_t t = 0U; t < numTiles; ++t) {
        const uint32_t curRows = (t == 0U && firstRows > 0U) ? firstRows : Layout2048::kTile;
        const uint64_t gOff = static_cast<uint64_t>(rowBegin + rowCursor) * 16ULL;
        uint32_t nxtRows = 0U;
        if (t + 1U < numTiles) {
            nxtRows = Layout2048::kTile;
        } else if (tailRows >= 5U) {
            nxtRows = (tailRows > 512U) ? 512U : tailRows;
        }
        const uint64_t nxtOff = static_cast<uint64_t>(rowBegin + rowCursor + curRows) * 16ULL;

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        ConvIn2048((t > 0U) ? 1U : 0U);
        Kara128Core2048(c, gOff, (t == 0U) ? 3U : 1U);
        ConvOut2048(c, gOff, curRows, a, b, nxtOff, nxtRows, false);
        rowCursor += curRows;
    }
    if (tailRows >= 5U) {
        priorMte3 = 2U;
    }
}

__aicore__ inline __attribute__((always_inline)) void RunMul128TailChunks(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, uint32_t rowBegin, uint32_t& left, uint32_t& rowCursor, uint32_t& priorMte3,
    bool& masksReady)
{
    if (!masksReady) {
        const uint32_t c0 = (left > 512U) ? 512U : left;
        Sb8InitFirstBatch(a, b, static_cast<uint64_t>(rowBegin + rowCursor) * 16ULL, c0, masksReady);
    }
    while (left >= 5U) {
        const uint32_t cur = (left > 512U) ? 512U : left;
        const uint32_t remAfter = left - cur;
        const uint32_t nxt = (remAfter >= 5U) ? ((remAfter > 512U) ? 512U : remAfter) : 0U;
        const uint64_t gOff = static_cast<uint64_t>(rowBegin + rowCursor) * 16ULL;
        const uint64_t nxtOff = static_cast<uint64_t>(rowBegin + rowCursor + cur) * 16ULL;
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        RunOneChunk512LanePacked(a, b, c, gOff, cur, nxtOff, nxt, priorMte3, false);
        rowCursor += cur;
        left -= cur;
        priorMte3 = (nxt > 0U) ? 1U : 0U;
    }
}

static __aicore__ __attribute__((noinline, unused, aligned(512))) void RunMul128Large(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, uint32_t rowBegin, uint32_t myRows, uint32_t totalN)
{
    if (myRows == 0U || rowBegin >= totalN) {
        return;
    }
    const uint32_t fullTiles = SafeDivU32(myRows, Layout2048::kTile);
    const uint32_t remRows = myRows - fullTiles * Layout2048::kTile;
    const uint32_t firstRows = (fullTiles > 0U && remRows > 1024U) ? (remRows & ~1U) : 0U;
    const uint32_t numTiles = fullTiles + ((firstRows > 0U) ? 1U : 0U);
    const uint32_t tailRows = myRows - (firstRows + fullTiles * Layout2048::kTile);

    uint32_t rowCursor = 0U;
    uint32_t priorMte3 = 0U;
    bool masksReady = false;
    if (numTiles > 0U) {
        RunMul128FullTiles(a, b, c, rowBegin, firstRows, numTiles, tailRows, rowCursor, priorMte3, masksReady);
    }

    uint32_t left = myRows - rowCursor;
    if (left >= 5U) {
        RunMul128TailChunks(a, b, c, rowBegin, left, rowCursor, priorMte3, masksReady);
    }
    if (left > 0U) {
        if (numTiles > 0U || masksReady) {
            PipeBarrier<PIPE_ALL>();
        }
        Mul128ScalarTail(a, b, c, static_cast<uint64_t>(rowBegin + rowCursor) * 16ULL, left);
    }
}

#endif // !defined(__DAV_C220_CUBE__)

} // namespace Gf2kKernel

#endif
