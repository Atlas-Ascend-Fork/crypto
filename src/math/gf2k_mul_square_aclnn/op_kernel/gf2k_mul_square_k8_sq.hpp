/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GF2K_MUL_SQUARE_K8_SQ_HPP
#define GF2K_MUL_SQUARE_K8_SQ_HPP

#include "gf2k_mul_square_common.hpp"
#include "gf2k_mul_square_scalar.h"

namespace Gf2kKernel {

#if !defined(__DAV_C220_CUBE__)

struct SqK8MultiLayout {
    static constexpr uint32_t kCap = 12288U;
    static constexpr uint32_t kIn0 = 0U;
    static constexpr uint32_t kIn1 = 12288U;
    static constexpr uint32_t kM0p0 = 24576U;
    static constexpr uint32_t kM0p1 = 36864U;
    static constexpr uint32_t kM0q0 = 49408U;
    static constexpr uint32_t kM0_01 = 61952U;
    static constexpr uint32_t kM0_02 = 62464U;
    static constexpr uint32_t kM0_22 = 62976U;

    static constexpr uint32_t kOut0 = 65536U;
    static constexpr uint32_t kM1p0 = 77824U;
    static constexpr uint32_t kM1p1 = 90112U;
    static constexpr uint32_t kM1q0 = 102656U;
    static constexpr uint32_t kM1q1 = 114944U;
    static constexpr uint32_t kM1_0C = 127488U;
    static constexpr uint32_t kM1_55 = 128000U;
    static constexpr uint32_t kM1_AA = 128512U;

    static constexpr uint32_t kM2p0 = 131072U;
    static constexpr uint32_t kM2p1 = 143360U;
    static constexpr uint32_t kM2p2 = 155648U;
    static constexpr uint32_t kM2q0 = 168192U;
    static constexpr uint32_t kM2q1 = 180480U;
    static constexpr uint32_t kM2_03 = 193024U;

    static_assert((kM0q0 + kCap) <= kM0_01 && (kM1q1 + kCap) <= kM1_0C && (kM2q1 + kCap) <= kM2_03, "SqMulti fit");
    static_assert(kM2_03 + 512U <= 196608U, "SqMulti peak UB");
};

struct SqK8Single15KLayout {
    static constexpr uint32_t kTileCap = 15360U;
    static constexpr uint32_t kIn0 = 0U;
    static constexpr uint32_t kM0p0 = 0U;
    static constexpr uint32_t kM0p1 = 15360U;
    static constexpr uint32_t kM0q0 = 30976U;
    static constexpr uint32_t kM0q1 = 46336U;
    static constexpr uint32_t kM0_02 = 61952U;

    static constexpr uint32_t kOut0 = 65536U;
    static constexpr uint32_t kM1p0 = 65536U;
    static constexpr uint32_t kM1p1 = 80896U;
    static constexpr uint32_t kM1q0 = 96512U;
    static constexpr uint32_t kM1q1 = 111872U;
    static constexpr uint32_t kM1_0C = 127488U;
    static constexpr uint32_t kM1_22 = 128000U;
    static constexpr uint32_t kM1_55 = 128512U;
    static constexpr uint32_t kM1_AA = 129024U;

    static constexpr uint32_t kM2p0 = 131072U;
    static constexpr uint32_t kM2p1 = 146432U;
    static constexpr uint32_t kM2q0 = 162048U;
    static constexpr uint32_t kM2q1 = 177408U;
    static constexpr uint32_t kM2_01 = 193024U;
    static constexpr uint32_t kM2_03 = 193536U;

    static_assert((kM0q1 + kTileCap) <= kM0_02 && (kM1q1 + kTileCap) <= kM1_0C && (kM2q1 + kTileCap) <= kM2_01, "fit");
    static_assert((kM2_03 + 512U) <= 196608U, "Sq15K peak UB");
};

struct K8VecSpan {
    uint32_t uElems;
    uint32_t evSpan;
    uint32_t odSpan;
    uint8_t rU8;
    uint8_t evU8;
    uint8_t odU8;
};

__aicore__ inline __attribute__((always_inline)) K8VecSpan MakeK8VecSpan(uint32_t reps)
{
    const uint32_t evReps = (reps + 1U) >> 1U;
    const uint32_t odReps = reps >> 1U;
    return K8VecSpan{
        reps << 7U,
        (evReps << 8U) - 128U,
        (odReps << 8U) - 128U,
        static_cast<uint8_t>(reps),
        static_cast<uint8_t>(evReps),
        static_cast<uint8_t>(odReps)};
}

static __aicore__ __attribute__((noinline, cold, unused)) void RunTinyK8Square(GM_ADDR a, GM_ADDR c, uint32_t totalN)
{
    if (GetBlockIdx() != 0U || totalN == 0U) {
        return;
    }
    GlobalTensor<uint8_t> aGm;
    GlobalTensor<uint8_t> cGm;
    aGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(a));
    cGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(c));

    LocalTensor<uint8_t> aUb = BindUb<uint8_t>(0U, 64U);
    LocalTensor<uint8_t> cUb = BindUb<uint8_t>(256U, 64U);
    const uint16_t blkCnt = static_cast<uint16_t>((totalN + 31U) >> 5U);
    DataCopy(aUb, aGm, DataCopyParams{1U, blkCnt, 0U, 0U});
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

    __ubuf__ uint8_t* aPtr = reinterpret_cast<__ubuf__ uint8_t*>(aUb.GetPhyAddr());
    __ubuf__ uint8_t* cPtr = reinterpret_cast<__ubuf__ uint8_t*>(cUb.GetPhyAddr());
    for (uint32_t i = 0U; i < totalN; ++i) {
        cPtr[i] = Gf2kScalar::Square8Mod11B(aPtr[i]);
    }
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    DataCopyPad(cGm, cUb, DataCopyExtParams{1U, totalN, 0U, 0U, 0U});
}

__aicore__ inline __attribute__((always_inline)) void InitSqK8MultiMasks()
{
    using S = SqK8MultiLayout;
    SetFullMaskNorm();
    Duplicate<uint16_t, false>(BindUb<uint16_t>(S::kM0_01, 256U), static_cast<uint16_t>(0x0101U), 128ULL, 2U, 1U, 8U);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(S::kM0_02, 256U), static_cast<uint16_t>(0x0202U), 128ULL, 2U, 1U, 8U);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(S::kM0_22, 256U), static_cast<uint16_t>(0x2222U), 128ULL, 2U, 1U, 8U);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(S::kM1_0C, 256U), static_cast<uint16_t>(0x0C0CU), 128ULL, 2U, 1U, 8U);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(S::kM1_55, 256U), static_cast<uint16_t>(0x5555U), 128ULL, 2U, 1U, 8U);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(S::kM1_AA, 256U), static_cast<uint16_t>(0xAAAAU), 128ULL, 2U, 1U, 8U);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(S::kM2_03, 256U), static_cast<uint16_t>(0x0303U), 128ULL, 2U, 1U, 8U);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void SqK8MultiWaves0To2(
    uint32_t cur, uint32_t inCur, const K8VecSpan& sp)
{
    using S = SqK8MultiLayout;
    const UnaryRepeatParams u1{1U, 1U, 8U, 8U};

    And0rrEven<0U>(S::kM1p0, inCur, S::kM2_03, sp.evSpan, sp.evU8);
    And0rrEven<0U>(S::kM2p0, inCur, S::kM1_0C, sp.evSpan, sp.evU8);
    ShiftRight<uint16_t, false>(
        BindUb<uint16_t>(S::kM1p1, sp.uElems), BindUb<uint16_t>(inCur, sp.uElems), 4U, MASK_PLACEHOLDER, sp.rU8, u1);
    ShiftRight<uint16_t, false>(
        BindUb<uint16_t>(S::kM1q0, sp.uElems), BindUb<uint16_t>(inCur, sp.uElems), 6U, MASK_PLACEHOLDER, sp.rU8, u1);
    ShiftRight<uint16_t, false>(
        BindUb<uint16_t>(S::kM1q1, sp.uElems), BindUb<uint16_t>(inCur, sp.uElems), 7U, MASK_PLACEHOLDER, sp.rU8, u1);
    And0rrOdd<0U>(S::kM1p0, inCur, S::kM2_03, sp.odSpan, sp.odU8);
    And0rrOdd<0U>(S::kM2p0, inCur, S::kM1_0C, sp.odSpan, sp.odU8);
    PipeBarrier<PIPE_V>();
    SetFlagSlot<HardEvent::V_MTE2>(cur);

    And0rrEven<0U>(S::kM0p0, S::kM1p1, S::kM2_03, sp.evSpan, sp.evU8);
    And0rrEven<0U>(S::kM2q0, S::kM1p1, S::kM0_02, sp.evSpan, sp.evU8);
    And0rrEven<256U>(S::kM2p1, S::kM1q0, S::kM0_01, sp.evSpan, sp.evU8);
    And0rrEven<256U>(S::kM2p2, S::kM1q1, S::kM0_01, sp.evSpan, sp.evU8);
    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(S::kM0q0, sp.uElems), BindUb<uint16_t>(S::kM2p0, sp.uElems), 2U, MASK_PLACEHOLDER, sp.rU8, u1);
    And0rrOdd<0U>(S::kM0p0, S::kM1p1, S::kM2_03, sp.odSpan, sp.odU8);
    And0rrOdd<0U>(S::kM2q0, S::kM1p1, S::kM0_02, sp.odSpan, sp.odU8);
    And0rrOdd<256U>(S::kM2p1, S::kM1q0, S::kM0_01, sp.odSpan, sp.odU8);
    And0rrOdd<256U>(S::kM2p2, S::kM1q1, S::kM0_01, sp.odSpan, sp.odU8);
    PipeBarrier<PIPE_V>();

    AddVecI16(S::kM2q1, S::kM1p0, S::kM0q0, sp.rU8);
    AddVecI16(S::kM1p1, S::kM0p0, S::kM2q0, sp.rU8);
    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(S::kM1q0, sp.uElems), BindUb<uint16_t>(S::kM2p2, sp.uElems), 4U, MASK_PLACEHOLDER, sp.rU8, u1);
    Muls<int16_t, false>(
        BindUb<int16_t>(S::kM0p1, sp.uElems), BindUb<int16_t>(S::kM2p1, sp.uElems), 0x55, MASK_PLACEHOLDER, sp.rU8, u1);
    Muls<int16_t, false>(
        BindUb<int16_t>(S::kM1q1, sp.uElems), BindUb<int16_t>(S::kM2p2, sp.uElems), 0x45, MASK_PLACEHOLDER, sp.rU8, u1);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void SqK8MultiWaves3To6(const K8VecSpan& sp)
{
    using S = SqK8MultiLayout;
    const UnaryRepeatParams u1{1U, 1U, 8U, 8U};

    And0rrEven<256U>(S::kM1p0, S::kM2q1, S::kM0_22, sp.evSpan, sp.evU8);
    Muls<int16_t, false>(
        BindUb<int16_t>(S::kM2p0, sp.uElems), BindUb<int16_t>(S::kM1p1, sp.uElems), 0x11, MASK_PLACEHOLDER, sp.rU8, u1);
    Muls<int16_t, false>(
        BindUb<int16_t>(S::kM0p0, sp.uElems), BindUb<int16_t>(S::kM1p1, sp.uElems), 0x0A, MASK_PLACEHOLDER, sp.rU8, u1);
    AddVecI16(S::kM0q0, S::kM2p1, S::kM1q0, sp.rU8);
    AddVecI16(S::kM2p2, S::kM0p1, S::kM1q1, sp.rU8);
    And0rrOdd<256U>(S::kM1p0, S::kM2q1, S::kM0_22, sp.odSpan, sp.odU8);
    PipeBarrier<PIPE_V>();

    And0rrEven<0U>(S::kM2p1, S::kM0p0, S::kM1_AA, sp.evSpan, sp.evU8);
    AddVecI16(S::kM0p1, S::kM2q1, S::kM1p0, sp.rU8);
    AddVecI16(S::kM1q0, S::kM2p0, S::kM0q0, sp.rU8);
    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(S::kM1q1, sp.uElems), BindUb<uint16_t>(S::kM2p2, sp.uElems), 1U, MASK_PLACEHOLDER, sp.rU8, u1);
    And0rrOdd<0U>(S::kM2p1, S::kM0p0, S::kM1_AA, sp.odSpan, sp.odU8);
    PipeBarrier<PIPE_V>();

    AddVecI16(S::kM2p0, S::kM0p1, S::kM1q0, sp.rU8);
    AddVecI16(S::kM0p0, S::kM2p1, S::kM1q1, sp.rU8);
    PipeBarrier<PIPE_V>();

    And0rrEven<0U>(S::kM0p1, S::kM2p0, S::kM1_55, sp.evSpan, sp.evU8);
    And0rrEven<0U>(S::kM2q0, S::kM0p0, S::kM1_AA, sp.evSpan, sp.evU8);
    And0rrOdd<0U>(S::kM0p1, S::kM2p0, S::kM1_55, sp.odSpan, sp.odU8);
    And0rrOdd<0U>(S::kM2q0, S::kM0p0, S::kM1_AA, sp.odSpan, sp.odU8);
    PipeBarrier<PIPE_V>();
}

static __aicore__ __attribute__((noinline, unused)) void ComputeSqK8CoreMulti(uint32_t cur, uint32_t reps)
{
    using S = SqK8MultiLayout;
    const uint32_t inCur = (cur == 0U) ? S::kIn0 : S::kIn1;
    const K8VecSpan sp = MakeK8VecSpan(reps);
    WaitFlagSlot<HardEvent::MTE2_V>(cur);
    SqK8MultiWaves0To2(cur, inCur, sp);
    SqK8MultiWaves3To6(sp);
}

static __aicore__ __attribute__((noinline, unused)) void RunK8SquareMultiCore(
    GM_ADDR a, GM_ADDR c, uint32_t rowBegin, uint32_t myRows)
{
    using S = SqK8MultiLayout;
    const uint32_t minTiles = SafeCeilDivU32(myRows, S::kCap);
    const uint32_t planTiles = (minTiles < 2U) ? 2U : minTiles;
    const uint32_t rawTile = SafeCeilDivU32(myRows, planTiles);
    const uint32_t tileAlign = (rawTile + 255U) & ~255U;
    const uint32_t tileBytes = (tileAlign < 512U) ? 512U : ((tileAlign > S::kCap) ? S::kCap : tileAlign);
    const uint32_t numTiles = SafeCeilDivU32(myRows, tileBytes);
    const uint32_t tile0Rows = (myRows < tileBytes) ? myRows : tileBytes;

    CopyGmToUbFast(S::kIn0, S::kCap, a, static_cast<uint64_t>(rowBegin), tile0Rows);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    ICachePreLoad(1);
    InitSqK8MultiMasks();
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);

    for (uint32_t tIdx = 0U; tIdx < numTiles; ++tIdx) {
        const uint32_t cur = tIdx & 1U;
        const uint32_t nxt = cur ^ 1U;
        const uint32_t rOff = tIdx * tileBytes;
        const uint32_t curRows = ((myRows - rOff) < tileBytes) ? (myRows - rOff) : tileBytes;
        if (tIdx + 1U < numTiles) {
            WaitFlagSlot<HardEvent::V_MTE2>(nxt);
            const uint32_t rNxt = (tIdx + 1U) * tileBytes;
            const uint32_t nRows = ((myRows - rNxt) < tileBytes) ? (myRows - rNxt) : tileBytes;
            CopyGmToUbFast((nxt == 0U) ? S::kIn0 : S::kIn1, S::kCap, a, static_cast<uint64_t>(rowBegin) + rNxt, nRows);
            SetFlagSlot<HardEvent::MTE2_V>(nxt);
        }
        const uint32_t rawReps = (curRows + 255U) >> 8U;
        const uint32_t reps = (rawReps < 2U) ? 2U : rawReps;
        ComputeSqK8CoreMulti(cur, reps);

        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        AddVecI16(S::kOut0, S::kM0p1, S::kM2q0, static_cast<uint8_t>(reps));
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        CopyUbToGmFast(c, static_cast<uint64_t>(rowBegin) + rOff, S::kOut0, S::kCap, curRows);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }

    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
}

__aicore__ inline __attribute__((always_inline)) void InitSqK8Single15KMasks()
{
    using L = SqK8Single15KLayout;
    SetFullMaskNorm();
    Duplicate<uint16_t, false>(BindUb<uint16_t>(L::kM0_02, 256U), static_cast<uint16_t>(0x0202U), 128ULL, 2U, 1U, 8U);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(L::kM1_0C, 256U), static_cast<uint16_t>(0x0C0CU), 128ULL, 2U, 1U, 8U);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(L::kM1_22, 256U), static_cast<uint16_t>(0x2222U), 128ULL, 2U, 1U, 8U);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(L::kM1_55, 256U), static_cast<uint16_t>(0x5555U), 128ULL, 2U, 1U, 8U);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(L::kM1_AA, 256U), static_cast<uint16_t>(0xAAAAU), 128ULL, 2U, 1U, 8U);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(L::kM2_01, 256U), static_cast<uint16_t>(0x0101U), 128ULL, 2U, 1U, 8U);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(L::kM2_03, 256U), static_cast<uint16_t>(0x0303U), 128ULL, 2U, 1U, 8U);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void SqK8Single15KWaves0To2(const K8VecSpan& sp)
{
    using L = SqK8Single15KLayout;
    const UnaryRepeatParams u1{1U, 1U, 8U, 8U};

    And0rrEven<0U>(L::kM1p0, L::kIn0, L::kM2_03, sp.evSpan, sp.evU8);
    And0rrEven<0U>(L::kM2p0, L::kIn0, L::kM1_0C, sp.evSpan, sp.evU8);
    ShiftRight<uint16_t, false>(
        BindUb<uint16_t>(L::kM1q0, sp.uElems), BindUb<uint16_t>(L::kIn0, sp.uElems), 4U, MASK_PLACEHOLDER, sp.rU8, u1);
    ShiftRight<uint16_t, false>(
        BindUb<uint16_t>(L::kM1q1, sp.uElems), BindUb<uint16_t>(L::kIn0, sp.uElems), 6U, MASK_PLACEHOLDER, sp.rU8, u1);
    ShiftRight<uint16_t, false>(
        BindUb<uint16_t>(L::kM1p1, sp.uElems), BindUb<uint16_t>(L::kIn0, sp.uElems), 7U, MASK_PLACEHOLDER, sp.rU8, u1);
    And0rrOdd<0U>(L::kM1p0, L::kIn0, L::kM2_03, sp.odSpan, sp.odU8);
    And0rrOdd<0U>(L::kM2p0, L::kIn0, L::kM1_0C, sp.odSpan, sp.odU8);
    PipeBarrier<PIPE_V>();

    And0rrEven<256U>(L::kM0p0, L::kM1q0, L::kM2_03, sp.evSpan, sp.evU8);
    And0rrEven<256U>(L::kM2q0, L::kM1q0, L::kM0_02, sp.evSpan, sp.evU8);
    And0rrEven<256U>(L::kM0p1, L::kM1q1, L::kM2_01, sp.evSpan, sp.evU8);
    And0rrEven<0U>(L::kM0q1, L::kM1p1, L::kM2_01, sp.evSpan, sp.evU8);
    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(L::kM0q0, sp.uElems), BindUb<uint16_t>(L::kM2p0, sp.uElems), 2U, MASK_PLACEHOLDER, sp.rU8, u1);
    And0rrOdd<256U>(L::kM0p0, L::kM1q0, L::kM2_03, sp.odSpan, sp.odU8);
    And0rrOdd<256U>(L::kM2q0, L::kM1q0, L::kM0_02, sp.odSpan, sp.odU8);
    And0rrOdd<256U>(L::kM0p1, L::kM1q1, L::kM2_01, sp.odSpan, sp.odU8);
    And0rrOdd<0U>(L::kM0q1, L::kM1p1, L::kM2_01, sp.odSpan, sp.odU8);
    PipeBarrier<PIPE_V>();

    AddVecI16(L::kM2p0, L::kM1p0, L::kM0q0, sp.rU8);
    AddVecI16(L::kM1p1, L::kM0p0, L::kM2q0, sp.rU8);
    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(L::kM2q1, sp.uElems), BindUb<uint16_t>(L::kM0q1, sp.uElems), 4U, MASK_PLACEHOLDER, sp.rU8, u1);
    Muls<int16_t, false>(
        BindUb<int16_t>(L::kM1q0, sp.uElems), BindUb<int16_t>(L::kM0p1, sp.uElems), 0x55, MASK_PLACEHOLDER, sp.rU8, u1);
    Muls<int16_t, false>(
        BindUb<int16_t>(L::kM2p1, sp.uElems), BindUb<int16_t>(L::kM0q1, sp.uElems), 0x45, MASK_PLACEHOLDER, sp.rU8, u1);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void SqK8Single15KWaves3To7(const K8VecSpan& sp)
{
    using L = SqK8Single15KLayout;
    const UnaryRepeatParams u1{1U, 1U, 8U, 8U};

    And0rrEven<0U>(L::kM0q0, L::kM2p0, L::kM1_22, sp.evSpan, sp.evU8);
    Muls<int16_t, false>(
        BindUb<int16_t>(L::kM0p0, sp.uElems), BindUb<int16_t>(L::kM1p1, sp.uElems), 0x11, MASK_PLACEHOLDER, sp.rU8, u1);
    Muls<int16_t, false>(
        BindUb<int16_t>(L::kM2q0, sp.uElems), BindUb<int16_t>(L::kM1p1, sp.uElems), 0x0A, MASK_PLACEHOLDER, sp.rU8, u1);
    AddVecI16(L::kM1q1, L::kM0p1, L::kM2q1, sp.rU8);
    AddVecI16(L::kM0q1, L::kM1q0, L::kM2p1, sp.rU8);
    And0rrOdd<0U>(L::kM0q0, L::kM2p0, L::kM1_22, sp.odSpan, sp.odU8);
    PipeBarrier<PIPE_V>();

    And0rrEven<256U>(L::kM0p1, L::kM2q0, L::kM1_AA, sp.evSpan, sp.evU8);
    AddVecI16(L::kM1p0, L::kM2p0, L::kM0q0, sp.rU8);
    AddVecI16(L::kM2q1, L::kM0p0, L::kM1q1, sp.rU8);
    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(L::kM1q0, sp.uElems), BindUb<uint16_t>(L::kM0q1, sp.uElems), 1U, MASK_PLACEHOLDER, sp.rU8, u1);
    And0rrOdd<256U>(L::kM0p1, L::kM2q0, L::kM1_AA, sp.odSpan, sp.odU8);
    PipeBarrier<PIPE_V>();

    AddVecI16(L::kM0p0, L::kM1p0, L::kM2q1, sp.rU8);
    AddVecI16(L::kM2p0, L::kM0p1, L::kM1q0, sp.rU8);
    PipeBarrier<PIPE_V>();

    And0rrEven<0U>(L::kM2q1, L::kM0p0, L::kM1_55, sp.evSpan, sp.evU8);
    And0rrEven<0U>(L::kM0p1, L::kM2p0, L::kM1_AA, sp.evSpan, sp.evU8);
    And0rrOdd<0U>(L::kM2q1, L::kM0p0, L::kM1_55, sp.odSpan, sp.odU8);
    And0rrOdd<0U>(L::kM0p1, L::kM2p0, L::kM1_AA, sp.odSpan, sp.odU8);
    PipeBarrier<PIPE_V>();

    AddVecI16(L::kOut0, L::kM2q1, L::kM0p1, sp.rU8);
}

static __aicore__ __attribute__((noinline, unused, aligned(64))) void RunK8SquareSingle15KCore(
    GM_ADDR a, GM_ADDR c, uint32_t rowBegin, uint32_t myRows)
{
    using L = SqK8Single15KLayout;
    const DataCopyParams cp{1U, static_cast<uint16_t>(myRows >> 5U), 0U, 0U};
    const uint64_t gmOff = static_cast<uint64_t>(rowBegin);
    GlobalTensor<uint8_t> aGm;
    aGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(a));
    DataCopy(BindUb<uint8_t>(L::kIn0, L::kTileCap), aGm[gmOff], cp);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    ICachePreLoad(1);
    InitSqK8Single15KMasks();

    const uint32_t rawReps = (myRows + 255U) >> 8U;
    const K8VecSpan sp = MakeK8VecSpan((rawReps < 2U) ? 2U : rawReps);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    SqK8Single15KWaves0To2(sp);
    SqK8Single15KWaves3To7(sp);

    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    GlobalTensor<uint8_t> cGm;
    cGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(c));
    DataCopy(cGm[gmOff], BindUb<uint8_t>(L::kOut0, L::kTileCap), cp);
}

__aicore__ inline __attribute__((always_inline)) void RunK8SquareSingle15K(
    GM_ADDR a, GM_ADDR c, uint32_t totalN, uint32_t chunksPerCore, uint32_t remChunks, uint32_t alignRows)
{
    uint32_t rowBegin = 0U;
    uint32_t myRows = 0U;
    ComputeCoreSlice(totalN, chunksPerCore, remChunks, alignRows, rowBegin, myRows);
    if (myRows == 0U) {
        return;
    }
    RunK8SquareSingle15KCore(a, c, rowBegin, myRows);
}

__aicore__ inline __attribute__((always_inline)) void RunK8SquareMultiOnly(
    GM_ADDR a, GM_ADDR c, uint32_t totalN, uint32_t chunksPerCore, uint32_t remChunks, uint32_t alignRows)
{
    if (__builtin_expect(totalN <= 32U, 0)) {
        RunTinyK8Square(a, c, totalN);
        return;
    }
    uint32_t rowBegin = 0U;
    uint32_t myRows = 0U;
    ComputeCoreSlice(totalN, chunksPerCore, remChunks, alignRows, rowBegin, myRows);
    if (myRows == 0U) {
        return;
    }
    RunK8SquareMultiCore(a, c, rowBegin, myRows);
}

#endif // !defined(__DAV_C220_CUBE__)

} // namespace Gf2kKernel

#endif
