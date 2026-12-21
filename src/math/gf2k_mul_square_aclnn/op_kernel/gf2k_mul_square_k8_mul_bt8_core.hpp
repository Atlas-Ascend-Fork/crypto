/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GF2K_MUL_SQUARE_K8_MUL_BT8_CORE_HPP
#define GF2K_MUL_SQUARE_K8_MUL_BT8_CORE_HPP

#include "gf2k_mul_square_k8_mul_bt8_xform.hpp"

namespace Gf2kKernel {

#if !defined(__DAV_C220_CUBE__)

__aicore__ inline __attribute__((always_inline)) void Sb4Batch3ExpandAB(uint32_t pReps, uint32_t spB)
{
    using L = Bt8Layout;
    const uint8_t rP = static_cast<uint8_t>(pReps);
    for (uint32_t i = 0U; i < 4U; ++i) {
        const uint32_t aB = L::kABatchBase + i * L::kBatchStride;
        const uint32_t bB = L::kBBatchBase + i * L::kBatchStride;
        OaVec(L::kMB1 + 1536U + i * 2560U, L::kMB1 + 12032U + i * 2560U, aB, aB + spB, rP);
        OaVec(L::kMB1 + 22528U + i * 2560U, L::kMB1 + 33024U + i * 2560U, bB, bB + spB, rP);
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t i = 0U; i < 4U; ++i) {
        const uint32_t aB = L::kABatchBase + i * L::kBatchStride;
        const uint32_t bB = L::kBBatchBase + i * L::kBatchStride;
        SubVec(aB + 2U * spB, L::kMB1 + 1536U + i * 2560U, L::kMB1 + 12032U + i * 2560U, rP);
        SubVec(bB + 2U * spB, L::kMB1 + 22528U + i * 2560U, L::kMB1 + 33024U + i * 2560U, rP);
    }
    PipeBarrier<PIPE_V>();
}

struct Sb4BatchSlots {
    using L = Bt8Layout;
    static constexpr uint32_t kA0 = L::kABatchBase + 0U * L::kBatchStride;
    static constexpr uint32_t kA1 = L::kABatchBase + 1U * L::kBatchStride;
    static constexpr uint32_t kA2 = L::kABatchBase + 2U * L::kBatchStride;
    static constexpr uint32_t kA3 = L::kABatchBase + 3U * L::kBatchStride;
    static constexpr uint32_t kB0 = L::kBBatchBase + 0U * L::kBatchStride;
    static constexpr uint32_t kB1 = L::kBBatchBase + 1U * L::kBatchStride;
    static constexpr uint32_t kB2 = L::kBBatchBase + 2U * L::kBatchStride;
    static constexpr uint32_t kB3 = L::kBBatchBase + 3U * L::kBatchStride;
};

__aicore__ inline __attribute__((always_inline)) void Sb4Batch3Part1(uint8_t rB)
{
    using L = Bt8Layout;
    using S = Sb4BatchSlots;

    AndVecU16(L::kD0, S::kA0, S::kB2, rB);
    AndVecU16(L::kD1 + 256U, S::kA2, S::kB0, rB);
    AndVecU16(L::kD2, S::kA0, S::kB3, rB);
    AndVecU16(L::kD3 + 256U, S::kA3, S::kB0, rB);
    AndVecU16(L::kD6, S::kA1, S::kB3, rB);
    AndVecU16(L::kD4 + 256U, S::kA3, S::kB1, rB);
    PipeBarrier<PIPE_V>();

    OaVec(L::kSbT0_0, L::kSbT2_0, L::kD0, L::kD1 + 256U, rB);
    OaVec(L::kSbT2_1, L::kSbT0_1, L::kD2, L::kD3 + 256U, rB);
    OaVec(L::kSbT0_2, L::kSbT2_2, L::kD6, L::kD4 + 256U, rB);
    PipeBarrier<PIPE_V>();

    SubVec(L::kD2, L::kSbT0_0, L::kSbT2_0, rB);
    SubVec(L::kD3, L::kSbT2_1, L::kSbT0_1, rB);
    SubVec(L::kD4, L::kSbT0_2, L::kSbT2_2, rB);
    AndVecU16(L::kD0 + 256U, S::kA1, S::kB1, rB);
    AndVecU16(L::kD6 + 256U, S::kA2, S::kB2, rB);
    AndVecU16(L::kD1, S::kA1, S::kB2, rB);
    AndVecU16(L::kD5 + 256U, S::kA2, S::kB1, rB);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void Sb4Batch3Part2(uint8_t rB)
{
    using L = Bt8Layout;
    using S = Sb4BatchSlots;

    OaVec(L::kSbT0_0, L::kSbT2_0, L::kD2, L::kD0 + 256U, rB);
    OaVec(L::kSbT2_1, L::kSbT0_1, L::kD4, L::kD6 + 256U, rB);
    OaVec(L::kSbT0_2, L::kSbT2_2, L::kD1, L::kD5 + 256U, rB);
    PipeBarrier<PIPE_V>();

    SubVec(L::kD2, L::kSbT0_0, L::kSbT2_0, rB);
    SubVec(L::kD4, L::kSbT2_1, L::kSbT0_1, rB);
    SubVec(L::kD0 + 256U, L::kSbT0_2, L::kSbT2_2, rB);
    AndVecU16(L::kD1, S::kA0, S::kB1, rB);
    AndVecU16(L::kD6 + 256U, S::kA1, S::kB0, rB);
    AndVecU16(L::kD5, S::kA2, S::kB3, rB);
    PipeBarrier<PIPE_V>();

    OaVec(L::kSbT0_0, L::kSbT2_0, L::kD3, L::kD0 + 256U, rB);
    OaVec(L::kSbT2_1, L::kSbT0_1, L::kD1, L::kD6 + 256U, rB);
    PipeBarrier<PIPE_V>();

    SubVec(L::kD3, L::kSbT0_0, L::kSbT2_0, rB);
    SubVec(L::kD1, L::kSbT2_1, L::kSbT0_1, rB);
    AndVecU16(L::kD0 + 256U, S::kA3, S::kB2, rB);
    AndVecU16(L::kD6, S::kA3, S::kB3, rB);
    PipeBarrier<PIPE_V>();

    OaVec(L::kSbT0_0, L::kSbT2_0, L::kD5, L::kD0 + 256U, rB);
    PipeBarrier<PIPE_V>();

    SubVec(L::kD5, L::kSbT0_0, L::kSbT2_0, rB);
    AndVecU16(L::kD0, S::kA0, S::kB0, rB);
    PipeBarrier<PIPE_V>();
}

static __aicore__ __attribute__((noinline, unused)) void Sb4Batch3(uint32_t pReps)
{
    const uint32_t sP = pReps | 1U;
    const uint32_t spB = sP << 8U;
    const uint8_t rB = static_cast<uint8_t>((sP << 1U) + pReps);
    Sb4Batch3ExpandAB(pReps, spB);
    Sb4Batch3Part1(rB);
    Sb4Batch3Part2(rB);
}

struct Slp21Nodes {
    static constexpr uint32_t kS = Bt8Layout::kSlpSlot;
    static constexpr uint32_t kN22 = Bt8Layout::kM2P0 + 0U * kS;
    static constexpr uint32_t kN24 = Bt8Layout::kM2P0 + 1U * kS;
    static constexpr uint32_t kN30 = Bt8Layout::kM2P0 + 2U * kS;
    static constexpr uint32_t kN31 = Bt8Layout::kM2P0 + 3U * kS;
    static constexpr uint32_t kN37 = Bt8Layout::kM2P0 + 4U * kS;
    static constexpr uint32_t kN40 = Bt8Layout::kM2P0 + 5U * kS;
    static constexpr uint32_t kN21 = Bt8Layout::kM2P1 + 0U * kS;
    static constexpr uint32_t kN23 = Bt8Layout::kM2P1 + 1U * kS;
    static constexpr uint32_t kN27 = Bt8Layout::kM2P1 + 2U * kS;
    static constexpr uint32_t kN32 = Bt8Layout::kM2P1 + 3U * kS;
    static constexpr uint32_t kN33 = Bt8Layout::kM2P1 + 4U * kS;
    static constexpr uint32_t kN41 = Bt8Layout::kM2P1 + 5U * kS;
    static constexpr uint32_t kN25 = Bt8Layout::kM2P0 + 6U * kS;
    static constexpr uint32_t kN36 = Bt8Layout::kM2P0 + 7U * kS;
    static constexpr uint32_t kN38 = Bt8Layout::kM2P0 + 8U * kS;
    static constexpr uint32_t kN39 = Bt8Layout::kM2P0 + 9U * kS;
    static constexpr uint32_t kN26 = Bt8Layout::kM2P1 + 6U * kS;
    static constexpr uint32_t kN28 = Bt8Layout::kM2P1 + 7U * kS;
    static constexpr uint32_t kN34 = Bt8Layout::kM2P1 + 8U * kS;
    static constexpr uint32_t kN35 = kN22;
    static constexpr uint32_t kN47 = kN24;
    static constexpr uint32_t kN43 = kN21;
    static constexpr uint32_t kN49 = kN23;
    static constexpr uint32_t kN51 = kN27;
    static constexpr uint32_t kN53 = kN32;
    static constexpr uint32_t kN45 = Bt8Layout::kM0P1W24 + 6U * kS;
};

__aicore__ inline __attribute__((always_inline)) void Slp21Wave1(uint32_t spB, uint8_t rP)
{
    using L = Bt8Layout;
    using N = Slp21Nodes;
    const uint32_t d[7] = {L::kD0, L::kD1, L::kD2, L::kD3, L::kD4, L::kD5, L::kD6};
    const uint32_t p0[12] = {d[6] + spB, d[5] + spB, d[6], d[5],       d[4], d[5] + spB,
                             d[4] + spB, d[4] + spB, d[2], d[6] + spB, d[3], d[3]};
    const uint32_t p1[12] = {d[5] + 2U * spB, d[4] + 2U * spB, d[2] + spB, d[1] + spB,      d[0] + spB, d[6] + 2U * spB,
                             d[1] + 2U * spB, d[0] + 2U * spB, d[3] + spB, d[3] + 2U * spB, d[3] + spB, d[4] + spB};
    const uint32_t dst[12] = {N::kN21, N::kN22, N::kN23, N::kN24, N::kN27, N::kN30,
                              N::kN31, N::kN32, N::kN33, N::kN37, N::kN40, N::kN41};

    for (uint32_t i = 0U; i < 12U; ++i) {
        OaVec(L::kM0P0 + i * L::kSlpSlot, L::kM0P1W1 + i * L::kSlpSlot, p0[i], p1[i], rP);
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t i = 0U; i < 12U; ++i) {
        SubVec(dst[i], L::kM0P0 + i * L::kSlpSlot, L::kM0P1W1 + i * L::kSlpSlot, rP);
    }
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void Slp21Wave2(uint32_t spB, uint8_t rP)
{
    using L = Bt8Layout;
    using N = Slp21Nodes;
    const uint32_t p0[7] = {L::kD6 + 2U * spB, N::kN21, N::kN22, L::kD1, L::kD2 + 2U * spB, L::kD5 + spB, N::kN22};
    const uint32_t p1[7] = {N::kN23, N::kN24, N::kN27, N::kN21, N::kN33, N::kN31, N::kN32};
    const uint32_t dst[7] = {N::kN25, N::kN26, N::kN28, N::kN34, N::kN36, N::kN38, N::kN39};
    for (uint32_t i = 0U; i < 7U; ++i) {
        OaVec(L::kM0P0 + i * L::kSlpSlot, L::kM0P1W24 + i * L::kSlpSlot, p0[i], p1[i], rP);
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t i = 0U; i < 7U; ++i) {
        SubVec(dst[i], L::kM0P0 + i * L::kSlpSlot, L::kM0P1W24 + i * L::kSlpSlot, rP);
    }
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void Slp21Wave3And4(uint32_t spB, uint32_t plB, uint8_t rP)
{
    using L = Bt8Layout;
    using N = Slp21Nodes;
    const uint32_t m0 = L::kD0 + 2U * spB;
    const uint32_t m1 = L::kD1 + 2U * spB;
    const uint32_t m2 = L::kD2 + 2U * spB;
    const uint32_t h0 = L::kD0 + spB;
    const uint32_t h1 = L::kD1 + spB;
    const uint32_t h2 = L::kD2 + spB;

    OaVec(L::kM0P0 + 0U * L::kSlpSlot, L::kM0P1W24 + 0U * L::kSlpSlot, L::kD0, N::kN28, rP);
    OaVec(L::kM0P0 + 1U * L::kSlpSlot, L::kM0P1W24 + 1U * L::kSlpSlot, L::kD0, N::kN26, rP);
    OaVec(L::kM0P0 + 2U * L::kSlpSlot, L::kM0P1W24 + 2U * L::kSlpSlot, N::kN37, N::kN41, rP);
    OaVec(L::kM0P0 + 3U * L::kSlpSlot, L::kM0P1W24 + 3U * L::kSlpSlot, L::kD3 + spB, N::kN39, rP);
    OaVec(m0, h0, N::kN25, N::kN26, rP);
    OaVec(L::kM0P0 + 4U * L::kSlpSlot, L::kM0P1W24 + 4U * L::kSlpSlot, L::kD1, N::kN26, rP);
    OaVec(m1, h1, N::kN25, N::kN34, rP);
    OaVec(L::kM0P0 + 5U * L::kSlpSlot, L::kM0P1W24 + 5U * L::kSlpSlot, L::kD6 + spB, N::kN36, rP);
    OaVec(m2, h2, N::kN28, N::kN40, rP);
    PipeBarrier<PIPE_V>();

    SubVec(L::kOutPlanes + 0U * plB, L::kM0P0 + 0U * L::kSlpSlot, L::kM0P1W24 + 0U * L::kSlpSlot, rP);
    SubVec(N::kN35, L::kM0P0 + 1U * L::kSlpSlot, L::kM0P1W24 + 1U * L::kSlpSlot, rP);
    SubVec(L::kOutPlanes + 7U * plB, L::kM0P0 + 2U * L::kSlpSlot, L::kM0P1W24 + 2U * L::kSlpSlot, rP);
    SubVec(N::kN43, L::kM0P0 + 3U * L::kSlpSlot, L::kM0P1W24 + 3U * L::kSlpSlot, rP);
    SubVec(N::kN45, m0, h0, rP);
    SubVec(N::kN47, L::kM0P0 + 4U * L::kSlpSlot, L::kM0P1W24 + 4U * L::kSlpSlot, rP);
    SubVec(N::kN49, m1, h1, rP);
    SubVec(N::kN51, L::kM0P0 + 5U * L::kSlpSlot, L::kM0P1W24 + 5U * L::kSlpSlot, rP);
    SubVec(N::kN53, m2, h2, rP);
    PipeBarrier<PIPE_V>();

    OaVec(L::kM0P0 + 0U * L::kSlpSlot, L::kM0P1W24 + 0U * L::kSlpSlot, N::kN35, N::kN43, rP);
    OaVec(N::kN31, N::kN33, L::kD2, N::kN45, rP);
    OaVec(L::kM0P0 + 1U * L::kSlpSlot, L::kM0P1W24 + 1U * L::kSlpSlot, N::kN28, N::kN47, rP);
    OaVec(L::kM0P0 + 2U * L::kSlpSlot, L::kM0P1W24 + 2U * L::kSlpSlot, N::kN38, N::kN49, rP);
    OaVec(L::kM0P0 + 3U * L::kSlpSlot, L::kM0P1W24 + 3U * L::kSlpSlot, N::kN30, N::kN51, rP);
    OaVec(L::kM0P0 + 4U * L::kSlpSlot, L::kM0P1W24 + 4U * L::kSlpSlot, N::kN25, N::kN53, rP);
    PipeBarrier<PIPE_V>();

    SubVec(L::kOutPlanes + 4U * plB, L::kM0P0 + 0U * L::kSlpSlot, L::kM0P1W24 + 0U * L::kSlpSlot, rP);
    SubVec(L::kOutPlanes + 2U * plB, N::kN31, N::kN33, rP);
    SubVec(L::kOutPlanes + 1U * plB, L::kM0P0 + 1U * L::kSlpSlot, L::kM0P1W24 + 1U * L::kSlpSlot, rP);
    SubVec(L::kOutPlanes + 5U * plB, L::kM0P0 + 2U * L::kSlpSlot, L::kM0P1W24 + 2U * L::kSlpSlot, rP);
    SubVec(L::kOutPlanes + 6U * plB, L::kM0P0 + 3U * L::kSlpSlot, L::kM0P1W24 + 3U * L::kSlpSlot, rP);
    SubVec(L::kOutPlanes + 3U * plB, L::kM0P0 + 4U * L::kSlpSlot, L::kM0P1W24 + 4U * L::kSlpSlot, rP);
    PipeBarrier<PIPE_V>();
}

static __aicore__ __attribute__((noinline, unused)) void Slp21FourWave(
    uint32_t pReps, bool preloadNextB, GM_ADDR bAddr, uint64_t nextGmOff, uint32_t nextCur, uint32_t nextPReps)
{
    using L = Bt8Layout;
    const uint32_t spB = (pReps | 1U) << 8U;
    const uint32_t plB = pReps << 8U;
    const uint8_t rP = static_cast<uint8_t>(pReps);

    Slp21Wave1(spB, rP);
    if (preloadNextB) {
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        Bt8CopyIn(L::kInAB + (nextPReps << 11U), L::kTileBytes, bAddr, nextGmOff, nextCur);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    }
    Slp21Wave2(spB, rP);
    Slp21Wave3And4(spB, plB, rP);
}

struct Bt8TileState {
    uint32_t tileOff;
    uint32_t curBytes;
    uint32_t pReps;
    bool hasPendingMte3;
    bool nextBPreloaded;
};

__aicore__ inline __attribute__((always_inline)) void Bt8RunOneTile(
    GM_ADDR aAddr, GM_ADDR bAddr, GM_ADDR cAddr, uint64_t coreBase, uint32_t myBytes, bool hasNext, Bt8TileState& st)
{
    using L = Bt8Layout;
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    if (st.nextBPreloaded) {
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        st.nextBPreloaded = false;
    }
    const uint32_t nextOff = st.tileOff + st.curBytes;
    const uint32_t remNext = hasNext ? (myBytes - nextOff) : 0U;
    const uint32_t nextCur = (remNext > L::kTileBytes) ? L::kTileBytes : remNext;
    const uint32_t rawNextP = hasNext ? ((nextCur + 2047U) >> 11U) : 0U;
    const uint32_t nextPReps = (hasNext && rawNextP == 0U) ? 1U : rawNextP;
    const bool doEarlyB = hasNext && (nextPReps >= 8U);

    Bt8FwdPairS135(st.pReps, st.hasPendingMte3);
    Sb4Batch3(st.pReps);
    Slp21FourWave(st.pReps, doEarlyB, bAddr, coreBase + nextOff, nextCur, nextPReps);

    if (hasNext) {
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        Bt8CopyIn(L::kInAB, L::kTileBytes, aAddr, coreBase + nextOff, nextCur);
        if (!doEarlyB) {
            Bt8CopyIn(L::kInAB + (nextPReps << 11U), L::kTileBytes, bAddr, coreBase + nextOff, nextCur);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        st.nextBPreloaded = doEarlyB;
    }
    Bt8Inv(st.pReps);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    Bt8CopyOut(cAddr, coreBase + st.tileOff, L::kOutC, L::kTileBytes, st.curBytes);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    st.hasPendingMte3 = true;
    st.tileOff = nextOff;
    st.curBytes = nextCur;
    st.pReps = nextPReps;
}

static __aicore__ __attribute__((noinline, unused)) void RunK8MulBt8(
    GM_ADDR aAddr, GM_ADDR bAddr, GM_ADDR cAddr, uint64_t coreBase, uint32_t myBytes)
{
    using L = Bt8Layout;
    if (myBytes == 0U) {
        return;
    }
    const uint32_t nTiles = SafeCeilDivU32(myBytes, L::kTileBytes);
    const uint32_t initBytes = (myBytes > L::kTileBytes) ? L::kTileBytes : myBytes;
    const uint32_t rawP = (initBytes + 2047U) >> 11U;
    Bt8TileState st{0U, initBytes, (rawP == 0U) ? 1U : rawP, false, false};

    Bt8CopyIn(L::kInAB, L::kTileBytes, aAddr, coreBase, st.curBytes);
    Bt8CopyIn(L::kInAB + (st.pReps << 11U), L::kTileBytes, bAddr, coreBase, st.curBytes);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    ICachePreLoad(4);
    InitBt8Masks();

    for (uint32_t t = 0U; t < nTiles; ++t) {
        Bt8RunOneTile(aAddr, bAddr, cAddr, coreBase, myBytes, t + 1U < nTiles, st);
    }
    if (st.hasPendingMte3) {
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }
}

#endif // !defined(__DAV_C220_CUBE__)

} // namespace Gf2kKernel

#endif
