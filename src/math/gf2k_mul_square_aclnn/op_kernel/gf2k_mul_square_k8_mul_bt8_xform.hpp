/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GF2K_MUL_SQUARE_K8_MUL_BT8_XFORM_HPP
#define GF2K_MUL_SQUARE_K8_MUL_BT8_XFORM_HPP

#include "gf2k_mul_square_common.hpp"

namespace Gf2kKernel {

#if !defined(__DAV_C220_CUBE__)

struct Bt8Layout {
    static constexpr uint32_t kMB0 = 0U;
    static constexpr uint32_t kMB1 = 65536U;
    static constexpr uint32_t kMB2 = 131072U;
    static constexpr uint32_t kMaxPReps = 10U;
    static constexpr uint32_t kTileBytes = 20480U;

    static constexpr uint32_t kM_5555 = 0U;
    static constexpr uint32_t kM_3333 = 512U;
    static constexpr uint32_t kM_0F0F = 1024U;

    static constexpr uint32_t kInAB = kMB0 + 23040U;
    static constexpr uint32_t kWork0 = kMB0 + 1536U;
    static constexpr uint32_t kWork0B = kMB0 + 44032U;

    static constexpr uint32_t kTmp2 = kMB2 + 1536U;
    static constexpr uint32_t kOutA2 = kMB2 + 44032U;
    static constexpr uint32_t kOutC = kMB2 + 43008U;
    static constexpr uint32_t kBuf1 = kMB1 + 1536U;

    static constexpr uint32_t kABatchBase = kMB0 + 1536U;
    static constexpr uint32_t kBBatchBase = kMB2 + 1792U;
    static constexpr uint32_t kBatchStride = 8192U;

    static constexpr uint32_t kSbT0_0 = kMB0 + 34304U;
    static constexpr uint32_t kSbT0_1 = kMB0 + 42752U;
    static constexpr uint32_t kSbT0_2 = kMB0 + 51200U;
    static constexpr uint32_t kSbT2_0 = kMB2 + 34560U;
    static constexpr uint32_t kSbT2_1 = kMB2 + 43008U;
    static constexpr uint32_t kSbT2_2 = kMB2 + 51456U;

    static constexpr uint32_t kD0 = kMB1 + 1536U;
    static constexpr uint32_t kD1 = kMB1 + 10240U;
    static constexpr uint32_t kD2 = kMB1 + 18944U;
    static constexpr uint32_t kD3 = kMB1 + 27648U;
    static constexpr uint32_t kD6 = kMB1 + 36352U;
    static constexpr uint32_t kD4 = kMB1 + 45056U;
    static constexpr uint32_t kD5 = kMB1 + 53760U;
    static constexpr uint32_t kOutPlanes = kMB1 + 45056U;

    static constexpr uint32_t kSlpSlot = 2560U;
    static constexpr uint32_t kM0P0 = kMB0 + 1536U;
    static constexpr uint32_t kM0P1W1 = kMB0 + 32512U;
    static constexpr uint32_t kM0P1W24 = kMB0 + 19712U;
    static constexpr uint32_t kM2P0 = kMB2 + 1536U;
    static constexpr uint32_t kM2P1 = kMB2 + 27392U;
};

static __aicore__ __attribute__((noinline, unused)) void Bt8CopyIn(
    uint32_t ubOff, uint32_t ubCap, GM_ADDR src, uint64_t gmOff, uint32_t nBytes)
{
    CopyGmToUbSafe(ubOff, ubCap, src, gmOff, nBytes);
}

static __aicore__ __attribute__((noinline, unused)) void Bt8CopyOut(
    GM_ADDR dst, uint64_t gmOff, uint32_t ubOff, uint32_t ubCap, uint32_t nBytes)
{
    CopyUbToGmSafe(dst, gmOff, ubOff, ubCap, nBytes);
}

static __aicore__ __attribute__((noinline, unused)) void InitBt8Masks()
{
    using L = Bt8Layout;
    SetFullMaskNorm();
    for (uint32_t m = 0U; m < 3U; ++m) {
        const uint32_t mb = m * 65536U;
        Duplicate<uint16_t, false>(BindUb<uint16_t>(mb + L::kM_5555, 256U), 0x5555U, 128ULL, 2U, 1U, 8U);
        Duplicate<uint16_t, false>(BindUb<uint16_t>(mb + L::kM_3333, 256U), 0x3333U, 128ULL, 2U, 1U, 8U);
        Duplicate<uint16_t, false>(BindUb<uint16_t>(mb + L::kM_0F0F, 256U), 0x0F0FU, 128ULL, 2U, 1U, 8U);
    }
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void Bt8FwdStage1(uint32_t pReps)
{
    using L = Bt8Layout;
    const uint8_t r8P = static_cast<uint8_t>(pReps << 3U);
    const uint32_t halfB1 = static_cast<uint32_t>(r8P) << 8U;
    const uint32_t e8P = pReps << 10U;
    const uint32_t e16P = pReps << 11U;
    const BinaryRepeatParams b16_0{1U, 1U, 1U, 16U, 16U, 0U};
    const BinaryRepeatParams b16_16{1U, 1U, 1U, 16U, 16U, 16U};
    const UnaryRepeatParams u16{1U, 1U, 16U, 16U};
    const BinaryRepeatParams b8_16{1U, 1U, 1U, 8U, 16U, 16U};

    ShiftRight<uint16_t, false>(
        BindUb<uint16_t>(L::kBuf1, e16P), BindUb<uint16_t>(L::kInAB, e16P), 1U, 128ULL, r8P, u16);
    And<uint16_t, false>(
        BindUb<uint16_t>(L::kBuf1 + 256U, e16P), BindUb<uint16_t>(L::kInAB + 256U, e16P),
        BindUb<uint16_t>(L::kMB2 + L::kM_5555, 128U), 128ULL, r8P, b16_0);
    PipeBarrier<PIPE_V>();
    And<uint16_t, false>(
        BindUb<uint16_t>(L::kTmp2, e16P), BindUb<uint16_t>(L::kBuf1, e16P),
        BindUb<uint16_t>(L::kMB0 + L::kM_5555 + 256U, 128U), 128ULL, r8P, b16_0);
    PipeBarrier<PIPE_V>();
    Sub<int16_t, false>(
        BindUb<int16_t>(L::kBuf1, e16P), BindUb<int16_t>(L::kTmp2, e16P), BindUb<int16_t>(L::kBuf1 + 256U, e16P),
        128ULL, r8P, b16_16);
    PipeBarrier<PIPE_V>();
    Add<int16_t, false>(
        BindUb<int16_t>(L::kTmp2 + halfB1, e8P), BindUb<int16_t>(L::kInAB + 256U, e16P),
        BindUb<int16_t>(L::kBuf1, e16P), 128ULL, r8P, b8_16);
    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(L::kBuf1 + 256U, e16P), BindUb<uint16_t>(L::kBuf1, e16P), 1U, 128ULL, r8P, u16);
    PipeBarrier<PIPE_V>();
    Sub<int16_t, false>(
        BindUb<int16_t>(L::kTmp2, e8P), BindUb<int16_t>(L::kInAB, e16P), BindUb<int16_t>(L::kBuf1 + 256U, e16P), 128ULL,
        r8P, b8_16);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void Bt8FwdStage2Delta(uint32_t pReps)
{
    using L = Bt8Layout;
    const uint8_t r8P = static_cast<uint8_t>(pReps << 3U);
    const uint32_t e16P = pReps << 11U;
    const BinaryRepeatParams b16_0{1U, 1U, 1U, 16U, 16U, 0U};
    const BinaryRepeatParams b16_16{1U, 1U, 1U, 16U, 16U, 16U};
    const UnaryRepeatParams u16{1U, 1U, 16U, 16U};

    ShiftRight<uint16_t, false>(
        BindUb<uint16_t>(L::kInAB, e16P), BindUb<uint16_t>(L::kTmp2, e16P), 2U, 128ULL, r8P, u16);
    And<uint16_t, false>(
        BindUb<uint16_t>(L::kInAB + 256U, e16P), BindUb<uint16_t>(L::kTmp2 + 256U, e16P),
        BindUb<uint16_t>(L::kMB1 + L::kM_3333, 128U), 128ULL, r8P, b16_0);
    PipeBarrier<PIPE_V>();
    And<uint16_t, false>(
        BindUb<uint16_t>(L::kBuf1, e16P), BindUb<uint16_t>(L::kInAB, e16P),
        BindUb<uint16_t>(L::kMB2 + L::kM_3333 + 256U, 128U), 128ULL, r8P, b16_0);
    PipeBarrier<PIPE_V>();
    Sub<int16_t, false>(
        BindUb<int16_t>(L::kInAB, e16P), BindUb<int16_t>(L::kBuf1, e16P), BindUb<int16_t>(L::kInAB + 256U, e16P),
        128ULL, r8P, b16_16);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void Bt8FwdStage2Scatter(uint32_t pReps)
{
    using L = Bt8Layout;
    const uint8_t r2P = static_cast<uint8_t>(pReps << 1U);
    const uint8_t r8P = static_cast<uint8_t>(pReps << 3U);
    const uint32_t aSpanB = pReps << 11U;
    const uint32_t e2P = pReps << 8U;
    const uint32_t e8P = pReps << 10U;
    const uint32_t e16P = pReps << 11U;
    const uint32_t c2B = pReps << 9U;
    const uint32_t c4B = pReps << 10U;
    const UnaryRepeatParams u16{1U, 1U, 16U, 16U};
    const BinaryRepeatParams b8_16{1U, 1U, 1U, 8U, 16U, 16U};

    Add<int16_t, false>(
        BindUb<int16_t>(L::kBuf1 + 2U * c2B, e2P), BindUb<int16_t>(L::kTmp2 + 256U, e8P),
        BindUb<int16_t>(L::kInAB, e8P), 128ULL, r2P, b8_16);
    Add<int16_t, false>(
        BindUb<int16_t>(L::kBuf1 + 3U * c2B, e2P), BindUb<int16_t>(L::kTmp2 + 2U * c4B + 256U, e8P),
        BindUb<int16_t>(L::kInAB + 2U * c4B, e8P), 128ULL, r2P, b8_16);
    Add<int16_t, false>(
        BindUb<int16_t>(L::kBuf1 + aSpanB + 2U * c2B, e2P), BindUb<int16_t>(L::kTmp2 + c4B + 256U, e8P),
        BindUb<int16_t>(L::kInAB + c4B, e8P), 128ULL, r2P, b8_16);
    Add<int16_t, false>(
        BindUb<int16_t>(L::kBuf1 + aSpanB + 3U * c2B, e2P), BindUb<int16_t>(L::kTmp2 + 3U * c4B + 256U, e8P),
        BindUb<int16_t>(L::kInAB + 3U * c4B, e8P), 128ULL, r2P, b8_16);
    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(L::kInAB + 256U, e16P), BindUb<uint16_t>(L::kInAB, e16P), 2U, 128ULL, r8P, u16);
    PipeBarrier<PIPE_V>();

    Sub<int16_t, false>(
        BindUb<int16_t>(L::kBuf1, e2P), BindUb<int16_t>(L::kTmp2, e8P), BindUb<int16_t>(L::kInAB + 256U, e8P), 128ULL,
        r2P, b8_16);
    Sub<int16_t, false>(
        BindUb<int16_t>(L::kBuf1 + c2B, e2P), BindUb<int16_t>(L::kTmp2 + 2U * c4B, e8P),
        BindUb<int16_t>(L::kInAB + 2U * c4B + 256U, e8P), 128ULL, r2P, b8_16);
    Sub<int16_t, false>(
        BindUb<int16_t>(L::kBuf1 + aSpanB, e2P), BindUb<int16_t>(L::kTmp2 + c4B, e8P),
        BindUb<int16_t>(L::kInAB + c4B + 256U, e8P), 128ULL, r2P, b8_16);
    Sub<int16_t, false>(
        BindUb<int16_t>(L::kBuf1 + aSpanB + c2B, e2P), BindUb<int16_t>(L::kTmp2 + 3U * c4B, e8P),
        BindUb<int16_t>(L::kInAB + 3U * c4B + 256U, e8P), 128ULL, r2P, b8_16);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void Bt8FwdStage3Delta(uint32_t pReps)
{
    using L = Bt8Layout;
    const uint8_t r4P = static_cast<uint8_t>(pReps << 2U);
    const uint32_t aSpanB = pReps << 11U;
    const uint32_t e8P = pReps << 10U;
    const uint32_t inA = L::kBuf1;
    const uint32_t inB = L::kBuf1 + aSpanB;
    const BinaryRepeatParams b16_0{1U, 1U, 1U, 16U, 16U, 0U};
    const BinaryRepeatParams b16_16{1U, 1U, 1U, 16U, 16U, 16U};
    const UnaryRepeatParams u16{1U, 1U, 16U, 16U};

    ShiftRight<uint16_t, false>(BindUb<uint16_t>(L::kOutA2, e8P), BindUb<uint16_t>(inA, e8P), 4U, 128ULL, r4P, u16);
    And<uint16_t, false>(
        BindUb<uint16_t>(L::kOutA2 + 256U, e8P), BindUb<uint16_t>(inA + 256U, e8P),
        BindUb<uint16_t>(L::kMB0 + L::kM_0F0F, 128U), 128ULL, r4P, b16_0);
    ShiftRight<uint16_t, false>(BindUb<uint16_t>(L::kWork0B, e8P), BindUb<uint16_t>(inB, e8P), 4U, 128ULL, r4P, u16);
    And<uint16_t, false>(
        BindUb<uint16_t>(L::kWork0B + 256U, e8P), BindUb<uint16_t>(inB + 256U, e8P),
        BindUb<uint16_t>(L::kMB2 + L::kM_0F0F, 128U), 128ULL, r4P, b16_0);
    PipeBarrier<PIPE_V>();
    And<uint16_t, false>(
        BindUb<uint16_t>(L::kWork0, e8P), BindUb<uint16_t>(L::kOutA2, e8P),
        BindUb<uint16_t>(L::kMB1 + L::kM_0F0F + 256U, 128U), 128ULL, r4P, b16_0);
    And<uint16_t, false>(
        BindUb<uint16_t>(L::kTmp2, e8P), BindUb<uint16_t>(L::kWork0B, e8P),
        BindUb<uint16_t>(L::kMB1 + L::kM_0F0F + 256U, 128U), 128ULL, r4P, b16_0);
    PipeBarrier<PIPE_V>();
    Sub<int16_t, false>(
        BindUb<int16_t>(L::kOutA2, e8P), BindUb<int16_t>(L::kWork0, e8P), BindUb<int16_t>(L::kOutA2 + 256U, e8P),
        128ULL, r4P, b16_16);
    Sub<int16_t, false>(
        BindUb<int16_t>(L::kWork0B, e8P), BindUb<int16_t>(L::kTmp2, e8P), BindUb<int16_t>(L::kWork0B + 256U, e8P),
        128ULL, r4P, b16_16);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void Bt8FwdStage3Scatter(uint32_t pReps)
{
    using L = Bt8Layout;
    const uint8_t rP = static_cast<uint8_t>(pReps);
    const uint8_t r4P = static_cast<uint8_t>(pReps << 2U);
    const uint32_t spB = (pReps | 1U) << 8U;
    const uint32_t aSpanB = pReps << 11U;
    const uint32_t pElems = pReps << 7U;
    const uint32_t e2P = pReps << 8U;
    const uint32_t e8P = pReps << 10U;
    const uint32_t c2B = pReps << 9U;
    const uint32_t inA = L::kBuf1;
    const uint32_t inB = L::kBuf1 + aSpanB;
    const UnaryRepeatParams u16{1U, 1U, 16U, 16U};
    const BinaryRepeatParams b8_16{1U, 1U, 1U, 8U, 16U, 16U};

    for (uint32_t i = 0U; i < 4U; ++i) {
        const uint32_t srcOff = i * c2B;
        const uint32_t aDst = L::kABatchBase + i * L::kBatchStride;
        const uint32_t bDst = L::kBBatchBase + i * L::kBatchStride;
        Add<int16_t, false>(
            BindUb<int16_t>(aDst + spB, pElems), BindUb<int16_t>(inA + srcOff + 256U, e2P),
            BindUb<int16_t>(L::kOutA2 + srcOff, e2P), 128ULL, rP, b8_16);
        Add<int16_t, false>(
            BindUb<int16_t>(bDst + spB, pElems), BindUb<int16_t>(inB + srcOff + 256U, e2P),
            BindUb<int16_t>(L::kWork0B + srcOff, e2P), 128ULL, rP, b8_16);
    }
    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(L::kOutA2 + 256U, e8P), BindUb<uint16_t>(L::kOutA2, e8P), 4U, 128ULL, r4P, u16);
    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(L::kWork0B + 256U, e8P), BindUb<uint16_t>(L::kWork0B, e8P), 4U, 128ULL, r4P, u16);
    PipeBarrier<PIPE_V>();

    for (uint32_t i = 0U; i < 4U; ++i) {
        const uint32_t srcOff = i * c2B;
        const uint32_t aDst = L::kABatchBase + i * L::kBatchStride;
        const uint32_t bDst = L::kBBatchBase + i * L::kBatchStride;
        Sub<int16_t, false>(
            BindUb<int16_t>(aDst, pElems), BindUb<int16_t>(inA + srcOff, e2P),
            BindUb<int16_t>(L::kOutA2 + srcOff + 256U, e2P), 128ULL, rP, b8_16);
        Sub<int16_t, false>(
            BindUb<int16_t>(bDst, pElems), BindUb<int16_t>(inB + srcOff, e2P),
            BindUb<int16_t>(L::kWork0B + srcOff + 256U, e2P), 128ULL, rP, b8_16);
    }
    PipeBarrier<PIPE_V>();
}

static __aicore__ __attribute__((noinline, unused)) void Bt8FwdPairS135(uint32_t pReps, bool waitPriorMte3)
{
    Bt8FwdStage1(pReps);
    Bt8FwdStage2Delta(pReps);
    Bt8FwdStage2Scatter(pReps);
    if (waitPriorMte3) {
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }
    Bt8FwdStage3Delta(pReps);
    Bt8FwdStage3Scatter(pReps);
}

__aicore__ inline __attribute__((always_inline)) void Bt8InvStageMaskSub(
    uint32_t inOff, uint32_t outOff, uint32_t tmpOff, uint32_t maskOff, uint8_t qS)
{
    const uint32_t mbT = tmpOff & 0xFFFF0000U;
    const uint32_t mbO = outOff & 0xFFFF0000U;
    const uint32_t halfB = static_cast<uint32_t>(qS) << 9U;
    const uint32_t hElems = static_cast<uint32_t>(qS) << 8U;
    const uint32_t wOff = inOff + halfB;
    const BinaryRepeatParams b16_0{1U, 1U, 1U, 16U, 16U, 0U};
    const BinaryRepeatParams b16_16{1U, 1U, 1U, 16U, 16U, 16U};

    And<uint16_t, false>(
        BindUb<uint16_t>(outOff + 256U, hElems), BindUb<uint16_t>(inOff, hElems),
        BindUb<uint16_t>(mbT + maskOff + 256U, 128U), 128ULL, qS, b16_0);
    And<uint16_t, false>(
        BindUb<uint16_t>(outOff, hElems), BindUb<uint16_t>(inOff + 256U, hElems), BindUb<uint16_t>(mbT + maskOff, 128U),
        128ULL, qS, b16_0);
    And<uint16_t, false>(
        BindUb<uint16_t>(tmpOff + 256U, hElems), BindUb<uint16_t>(wOff, hElems),
        BindUb<uint16_t>(mbO + maskOff + 256U, 128U), 128ULL, qS, b16_0);
    And<uint16_t, false>(
        BindUb<uint16_t>(tmpOff, hElems), BindUb<uint16_t>(wOff + 256U, hElems), BindUb<uint16_t>(mbO + maskOff, 128U),
        128ULL, qS, b16_0);
    PipeBarrier<PIPE_V>();

    Sub<int16_t, false>(
        BindUb<int16_t>(tmpOff + halfB + 256U, hElems), BindUb<int16_t>(inOff, hElems),
        BindUb<int16_t>(outOff + 256U, hElems), 128ULL, qS, b16_16);
    Sub<int16_t, false>(
        BindUb<int16_t>(tmpOff + halfB, hElems), BindUb<int16_t>(inOff + 256U, hElems), BindUb<int16_t>(outOff, hElems),
        128ULL, qS, b16_16);
    Sub<int16_t, false>(
        BindUb<int16_t>(outOff + halfB + 256U, hElems), BindUb<int16_t>(wOff, hElems),
        BindUb<int16_t>(tmpOff + 256U, hElems), 128ULL, qS, b16_16);
    Sub<int16_t, false>(
        BindUb<int16_t>(outOff + halfB, hElems), BindUb<int16_t>(wOff + 256U, hElems), BindUb<int16_t>(tmpOff, hElems),
        128ULL, qS, b16_16);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void Bt8InvStageShiftAdd(
    uint32_t inOff, uint32_t outOff, uint32_t tmpOff, uint16_t sh, uint8_t qS)
{
    const uint32_t halfB = static_cast<uint32_t>(qS) << 9U;
    const uint32_t elems = static_cast<uint32_t>(qS) << 9U;
    const uint32_t hElems = static_cast<uint32_t>(qS) << 8U;
    const uint32_t wOff = inOff + halfB;
    const UnaryRepeatParams u16{1U, 1U, 16U, 16U};
    const BinaryRepeatParams b32_16{1U, 1U, 1U, 32U, 16U, 16U};

    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(inOff, hElems), BindUb<uint16_t>(tmpOff + 256U, hElems), sh, 128ULL, qS, u16);
    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(inOff + 256U, hElems), BindUb<uint16_t>(tmpOff, hElems), sh, 128ULL, qS, u16);
    ShiftRight<uint16_t, false>(
        BindUb<uint16_t>(wOff, hElems), BindUb<uint16_t>(tmpOff + halfB + 256U, hElems), sh, 128ULL, qS, u16);
    ShiftRight<uint16_t, false>(
        BindUb<uint16_t>(wOff + 256U, hElems), BindUb<uint16_t>(tmpOff + halfB, hElems), sh, 128ULL, qS, u16);
    PipeBarrier<PIPE_V>();

    Add<int16_t, false>(
        BindUb<int16_t>(tmpOff, elems), BindUb<int16_t>(outOff + 256U, hElems), BindUb<int16_t>(inOff, hElems), 128ULL,
        qS, b32_16);
    Add<int16_t, false>(
        BindUb<int16_t>(tmpOff + 256U, elems), BindUb<int16_t>(outOff + halfB + 256U, hElems),
        BindUb<int16_t>(wOff, hElems), 128ULL, qS, b32_16);
    Add<int16_t, false>(
        BindUb<int16_t>(tmpOff + 512U, elems), BindUb<int16_t>(outOff, hElems), BindUb<int16_t>(inOff + 256U, hElems),
        128ULL, qS, b32_16);
    Add<int16_t, false>(
        BindUb<int16_t>(tmpOff + 768U, elems), BindUb<int16_t>(outOff + halfB, hElems),
        BindUb<int16_t>(wOff + 256U, hElems), 128ULL, qS, b32_16);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void Bt8InvStageInline(
    uint32_t inOff, uint32_t outOff, uint32_t tmpOff, uint32_t maskOff, uint16_t sh, uint8_t qS)
{
    Bt8InvStageMaskSub(inOff, outOff, tmpOff, maskOff, qS);
    Bt8InvStageShiftAdd(inOff, outOff, tmpOff, sh, qS);
}

static __aicore__ __attribute__((noinline, unused)) void Bt8Inv(uint32_t pReps)
{
    using L = Bt8Layout;
    const uint8_t qS = static_cast<uint8_t>(pReps << 1U);
    Bt8InvStageInline(L::kOutPlanes, L::kWork0, L::kTmp2, L::kM_0F0F, 4U, qS);
    Bt8InvStageInline(L::kTmp2, L::kOutPlanes, L::kWork0, L::kM_3333, 2U, qS);
    Bt8InvStageInline(L::kWork0, L::kOutPlanes, L::kOutC, L::kM_5555, 1U, qS);
}

#endif // !defined(__DAV_C220_CUBE__)

} // namespace Gf2kKernel

#endif
