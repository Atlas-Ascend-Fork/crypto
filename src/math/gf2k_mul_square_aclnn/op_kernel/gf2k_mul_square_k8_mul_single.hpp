/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GF2K_MUL_SQUARE_K8_MUL_SINGLE_HPP
#define GF2K_MUL_SQUARE_K8_MUL_SINGLE_HPP

#include "gf2k_mul_square_common.hpp"
#include "gf2k_mul_square_scalar.h"

namespace Gf2kKernel {

#if !defined(__DAV_C220_CUBE__)

__aicore__ inline __attribute__((always_inline)) void LoadTinyK8Pair(
    GM_ADDR a, GM_ADDR b, uint32_t bufCap, uint16_t rdBlks, __ubuf__ uint8_t*& aPtr, __ubuf__ uint8_t*& bPtr)
{
    GlobalTensor<uint8_t> aGm;
    GlobalTensor<uint8_t> bGm;
    aGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(a));
    bGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(b));
    LocalTensor<uint8_t> aUb = BindUb<uint8_t>(0U, bufCap);
    LocalTensor<uint8_t> bUb = BindUb<uint8_t>(64U, bufCap);
    const DataCopyParams rdP{1U, rdBlks, 0U, 0U};
    DataCopy(aUb, aGm, rdP);
    DataCopy(bUb, bGm, rdP);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    aPtr = reinterpret_cast<__ubuf__ uint8_t*>(aUb.GetPhyAddr());
    bPtr = reinterpret_cast<__ubuf__ uint8_t*>(bUb.GetPhyAddr());
}

__aicore__ inline __attribute__((always_inline)) void StoreTinyK8Out(GM_ADDR c, uint32_t totalN, uint32_t bufCap)
{
    GlobalTensor<uint8_t> cGm;
    cGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(c));
    LocalTensor<uint8_t> cUb = BindUb<uint8_t>(256U, bufCap);
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    DataCopyPad(cGm, cUb, DataCopyExtParams{1U, totalN, 0U, 0U, 0U});
}

static __aicore__ __attribute__((noinline, cold, unused)) void RunTinyK8MulMulti(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, uint32_t totalN)
{
    __ubuf__ uint8_t* aPtr = nullptr;
    __ubuf__ uint8_t* bPtr = nullptr;
    LoadTinyK8Pair(a, b, 64U, static_cast<uint16_t>((totalN + 31U) >> 5U), aPtr, bPtr);
    __ubuf__ uint8_t* cPtr = reinterpret_cast<__ubuf__ uint8_t*>(BindUb<uint8_t>(256U, 64U).GetPhyAddr());
    for (uint32_t i = 0U; i < totalN; ++i) {
        cPtr[i] = Gf2kScalar::Mul8Mod11B(aPtr[i], bPtr[i]);
    }
    StoreTinyK8Out(c, totalN, 64U);
}

__aicore__ inline __attribute__((always_inline)) void RunTinyK8Mul(GM_ADDR a, GM_ADDR b, GM_ADDR c, uint32_t totalN)
{
    if (__builtin_expect(GetBlockIdx() != 0U || totalN == 0U, 0)) {
        return;
    }
    if (__builtin_expect(totalN != 1U, 0)) {
        RunTinyK8MulMulti(a, b, c, totalN);
        return;
    }
    __ubuf__ uint8_t* aPtr = nullptr;
    __ubuf__ uint8_t* bPtr = nullptr;
    LoadTinyK8Pair(a, b, 32U, 1U, aPtr, bPtr);
    __ubuf__ uint8_t* cPtr = reinterpret_cast<__ubuf__ uint8_t*>(BindUb<uint8_t>(256U, 32U).GetPhyAddr());
    cPtr[0] = Gf2kScalar::Mul8Mod11B(aPtr[0], bPtr[0]);
    StoreTinyK8Out(c, 1U, 32U);
}

struct Mul512PLayout {
    static constexpr uint32_t kMaxRows = 3584U;
    static constexpr uint32_t kSlotB = 14336U;
    static constexpr uint32_t kMB0 = 0U;
    static constexpr uint32_t kMB1 = 65536U;
    static constexpr uint32_t kMB2 = 131072U;

    static constexpr uint32_t kOut0 = kMB0 + 0U;
    static constexpr uint32_t kRawA = kMB0 + 0U;
    static constexpr uint32_t kRawB = kMB0 + 4096U;
    static constexpr uint32_t kM0p0 = kMB0 + 14336U;
    static constexpr uint32_t kM0q0 = kMB0 + 14592U;
    static constexpr uint32_t kM0p1 = kMB0 + 28672U;
    static constexpr uint32_t kM0q1 = kMB0 + 28928U;
    static constexpr uint32_t kM0p2 = kMB0 + 43008U;
    static constexpr uint32_t kM0q2 = kMB0 + 43264U;
    static constexpr uint32_t kM0_49_P1 = kMB0 + 61696U;
    static constexpr uint32_t kM0_92_P1 = kMB0 + 62208U;
    static constexpr uint32_t kM0_24_P1 = kMB0 + 62720U;
    static constexpr uint32_t kM0_1249_P1 = kMB0 + 63232U;
    static constexpr uint32_t kM0_2492_P0 = kMB0 + 63488U;

    static constexpr uint32_t kInB0 = kMB1 + 0U;
    static constexpr uint32_t kM1p0 = kMB1 + 14336U;
    static constexpr uint32_t kM1q0 = kMB1 + 14592U;
    static constexpr uint32_t kM1p1 = kMB1 + 28672U;
    static constexpr uint32_t kM1q1 = kMB1 + 28928U;
    static constexpr uint32_t kM1p2 = kMB1 + 43008U;
    static constexpr uint32_t kM1q2 = kMB1 + 43264U;
    static constexpr uint32_t kM1_4924_P1 = kMB1 + 61696U;
    static constexpr uint32_t kM1_1F1F_P0 = kMB1 + 61952U;

    static constexpr uint32_t kInA0 = kMB2 + 0U;
    static constexpr uint32_t kM2p0 = kMB2 + 14336U;
    static constexpr uint32_t kM2q0 = kMB2 + 14592U;
    static constexpr uint32_t kM2p1 = kMB2 + 28672U;
    static constexpr uint32_t kM2q1 = kMB2 + 28928U;
    static constexpr uint32_t kM2p2 = kMB2 + 43008U;
    static constexpr uint32_t kM2q2 = kMB2 + 43264U;
    static constexpr uint32_t kM2_49_P1 = kMB2 + 61696U;
    static constexpr uint32_t kM2_2492_P1 = kMB2 + 62208U;
    static constexpr uint32_t kM2_00FF_P1 = kMB2 + 62720U;
    static constexpr uint32_t kM2_FF00_P1 = kMB2 + 63232U;
    static constexpr uint32_t kM2_0707_P1 = kMB2 + 63744U;

    static_assert(kM0p2 + kSlotB <= kM0_49_P1 && kM0_2492_P0 + 256U <= kMB1, "Mul512P MB0");
    static_assert(kM1p2 + kSlotB <= kM1_4924_P1 && kM1_1F1F_P0 + 256U <= kMB2, "Mul512P MB1");
    static_assert(kM2p2 + kSlotB <= kM2_49_P1 && kM2_0707_P1 + 256U <= 196608U, "Mul512P MB2");
};

__aicore__ inline __attribute__((always_inline)) void And512P(
    uint32_t dst, uint32_t src, uint32_t maskOff, uint32_t spanElems, uint8_t reps)
{
    const BinaryRepeatParams b16_0{1U, 1U, 1U, 16U, 16U, 0U};
    And<uint16_t, false>(
        BindUb<uint16_t>(dst, spanElems), BindUb<uint16_t>(src, spanElems), BindUb<uint16_t>(maskOff, 128U),
        MASK_PLACEHOLDER, reps, b16_0);
}

__aicore__ inline __attribute__((always_inline)) void Add512P(
    uint32_t dst, uint32_t s0, uint32_t s1, uint32_t span, uint8_t reps)
{
    const BinaryRepeatParams b16{1U, 1U, 1U, 16U, 16U, 16U};
    Add<int16_t, false>(
        BindUb<int16_t>(dst, span), BindUb<int16_t>(s0, span), BindUb<int16_t>(s1, span), MASK_PLACEHOLDER, reps, b16);
}

__aicore__ inline __attribute__((always_inline)) void Mul512P(
    uint32_t dst, uint32_t s0, uint32_t s1, uint32_t span, uint8_t reps)
{
    const BinaryRepeatParams b16{1U, 1U, 1U, 16U, 16U, 16U};
    Mul<int16_t, false>(
        BindUb<int16_t>(dst, span), BindUb<int16_t>(s0, span), BindUb<int16_t>(s1, span), MASK_PLACEHOLDER, reps, b16);
}

__aicore__ inline __attribute__((always_inline)) void Oa512P(
    uint32_t tO, uint32_t tA, uint32_t s0, uint32_t s1, uint32_t span, uint8_t reps)
{
    const BinaryRepeatParams b16{1U, 1U, 1U, 16U, 16U, 16U};
    Or<uint16_t, false>(
        BindUb<uint16_t>(tO, span), BindUb<uint16_t>(s0, span), BindUb<uint16_t>(s1, span), MASK_PLACEHOLDER, reps,
        b16);
    And<uint16_t, false>(
        BindUb<uint16_t>(tA, span), BindUb<uint16_t>(s0, span), BindUb<uint16_t>(s1, span), MASK_PLACEHOLDER, reps,
        b16);
}

__aicore__ inline __attribute__((always_inline)) void Sub512P(
    uint32_t dst, uint32_t tO, uint32_t tA, uint32_t span, uint8_t reps)
{
    const BinaryRepeatParams b16{1U, 1U, 1U, 16U, 16U, 16U};
    Sub<int16_t, false>(
        BindUb<int16_t>(dst, span), BindUb<int16_t>(tO, span), BindUb<int16_t>(tA, span), MASK_PLACEHOLDER, reps, b16);
}

__aicore__ inline __attribute__((always_inline)) void InitMul512PMasks()
{
    using L = Mul512PLayout;
    SetFullMaskNorm();
    Duplicate<uint16_t, false>(BindUb<uint16_t>(L::kM0_49_P1, 128U), 0x0049U, 128ULL, 1U, 1U, 8U);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(L::kM0_92_P1, 128U), 0x0092U, 128ULL, 1U, 1U, 8U);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(L::kM0_24_P1, 128U), 0x0024U, 128ULL, 1U, 1U, 8U);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(L::kM0_1249_P1, 128U), 0x1249U, 128ULL, 1U, 1U, 8U);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(L::kM0_2492_P0, 128U), 0x2492U, 128ULL, 1U, 1U, 8U);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(L::kM1_4924_P1, 128U), 0x4924U, 128ULL, 1U, 1U, 8U);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(L::kM1_1F1F_P0, 128U), 0x1F1FU, 128ULL, 1U, 1U, 8U);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(L::kM2_49_P1, 128U), 0x0049U, 128ULL, 1U, 1U, 8U);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(L::kM2_2492_P1, 128U), 0x2492U, 128ULL, 1U, 1U, 8U);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(L::kM2_00FF_P1, 128U), 0x00FFU, 128ULL, 1U, 1U, 8U);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(L::kM2_FF00_P1, 128U), 0xFF00U, 128ULL, 1U, 1U, 8U);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(L::kM2_0707_P1, 128U), 0x0707U, 128ULL, 1U, 1U, 8U);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void Mul512PScatterAndClMul(
    uint32_t reps, uint32_t halfB, uint32_t cElems, uint32_t rSpan, uint32_t dSpan, uint8_t rU8, uint8_t dU8)
{
    using L = Mul512PLayout;
    (void)reps;
    const CopyRepeatParams cScat{1U, 1U, 16U, 8U};
    const UnaryRepeatParams uScat{1U, 1U, 16U, 8U};

    Copy<uint16_t, false>(BindUb<uint16_t>(L::kInA0, rSpan), BindUb<uint16_t>(L::kRawA, cElems), 128ULL, rU8, cScat);
    ShiftRight<uint16_t, false>(
        BindUb<uint16_t>(L::kInA0 + halfB, rSpan), BindUb<uint16_t>(L::kRawA, cElems), 8U, MASK_PLACEHOLDER, rU8,
        uScat);
    Copy<uint16_t, false>(BindUb<uint16_t>(L::kInB0, rSpan), BindUb<uint16_t>(L::kRawB, cElems), 128ULL, rU8, cScat);
    ShiftRight<uint16_t, false>(
        BindUb<uint16_t>(L::kInB0 + halfB, rSpan), BindUb<uint16_t>(L::kRawB, cElems), 8U, MASK_PLACEHOLDER, rU8,
        uScat);
    PipeBarrier<PIPE_V>();

    And512P(L::kM1q0, L::kInA0, L::kM0_49_P1, dSpan, dU8);
    And512P(L::kM1q1, L::kInA0, L::kM0_92_P1, dSpan, dU8);
    And512P(L::kM1q2, L::kInA0, L::kM0_24_P1, dSpan, dU8);
    And512P(L::kM0p0, L::kInB0, L::kM2_49_P1, dSpan, dU8);
    And512P(L::kM2p0, L::kInB0, L::kM0_92_P1, dSpan, dU8);
    And512P(L::kM2p1, L::kInB0, L::kM0_24_P1, dSpan, dU8);
    PipeBarrier<PIPE_V>();

    Mul512P(L::kM0p1, L::kM1q0, L::kM2p0, dSpan, dU8);
    Mul512P(L::kM0p2, L::kM1q1, L::kM2p1, dSpan, dU8);
    Mul512P(L::kM0q2, L::kM1q0, L::kM2p1, dSpan, dU8);
    Mul512P(L::kM2q0, L::kM1q1, L::kM0p0, dSpan, dU8);
    Mul512P(L::kM2q1, L::kM1q0, L::kM0p0, dSpan, dU8);
    Mul512P(L::kM2p2, L::kM1q2, L::kM0p0, dSpan, dU8);
    PipeBarrier<PIPE_V>();

    Add512P(L::kM1q0, L::kM0p1, L::kM2q0, dSpan, dU8);
    Add512P(L::kM1p0, L::kM2q1, L::kM0p2, dSpan, dU8);
    Add512P(L::kM1p2, L::kM0q2, L::kM2p2, dSpan, dU8);
    Mul512P(L::kM0p0, L::kM1q2, L::kM2p1, dSpan, dU8);
    Mul512P(L::kM0q0, L::kM1q2, L::kM2p0, dSpan, dU8);
    Mul512P(L::kM0q1, L::kM1q1, L::kM2p0, dSpan, dU8);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void Mul512PClMulCombine(uint32_t dSpan, uint8_t dU8)
{
    using L = Mul512PLayout;
    And512P(L::kM2q0, L::kM1q0, L::kM0_2492_P0, dSpan, dU8);
    Add512P(L::kM2p0, L::kM1p0, L::kM0q0, dSpan, dU8);
    Add512P(L::kM2p1, L::kM1p2, L::kM0q1, dSpan, dU8);
    PipeBarrier<PIPE_V>();

    And512P(L::kM1p2, L::kM2p0, L::kM0_1249_P1, dSpan, dU8);
    And512P(L::kM0q2, L::kM2p1, L::kM1_4924_P1, dSpan, dU8);
    Add512P(L::kM1p0, L::kM2q0, L::kM0p0, dSpan, dU8);
    PipeBarrier<PIPE_V>();

    And512P(L::kM0q0, L::kM1p0, L::kM2_2492_P1, dSpan, dU8);
    Add512P(L::kM2p0, L::kM1p2, L::kM0q2, dSpan, dU8);
    PipeBarrier<PIPE_V>();

    Add512P(L::kM1p1, L::kM0q0, L::kM2p0, dSpan, dU8);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void Mul512PReduceStep1(uint32_t halfB, uint32_t rSpan, uint8_t rU8)
{
    using L = Mul512PLayout;
    const UnaryRepeatParams u16{1U, 1U, 16U, 16U};
    const uint32_t zOdOff = L::kM1p1 + halfB;
    And512P(L::kM0p1, L::kM1p1, L::kM2_00FF_P1, rSpan, rU8);
    And512P(L::kM0p2, zOdOff, L::kM2_FF00_P1, rSpan, rU8);
    ShiftRight<uint16_t, false>(
        BindUb<uint16_t>(L::kM2q0, rSpan), BindUb<uint16_t>(L::kM1p1, rSpan), 8U, MASK_PLACEHOLDER, rU8, u16);
    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(L::kM2q1, rSpan), BindUb<uint16_t>(zOdOff, rSpan), 8U, MASK_PLACEHOLDER, rU8, u16);
    PipeBarrier<PIPE_V>();

    Add512P(L::kM1p0, L::kM0p1, L::kM2q1, rSpan, rU8);
    Add512P(L::kM1p1, L::kM2q0, L::kM0p2, rSpan, rU8);
    PipeBarrier<PIPE_V>();
    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(L::kM0q0, rSpan), BindUb<uint16_t>(L::kM1p1, rSpan), 1U, MASK_PLACEHOLDER, rU8, u16);
    PipeBarrier<PIPE_V>();
    Oa512P(L::kM2p0, L::kM2q0, L::kM1p1, L::kM0q0, rSpan, rU8);
    PipeBarrier<PIPE_V>();
    Sub512P(L::kM0q0, L::kM2p0, L::kM2q0, rSpan, rU8);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void Mul512PReduceStep2(uint32_t cElems, uint32_t rSpan, uint8_t rU8)
{
    using L = Mul512PLayout;
    const UnaryRepeatParams u16{1U, 1U, 16U, 16U};
    const BinaryRepeatParams bComp{1U, 1U, 1U, 8U, 16U, 16U};

    And512P(L::kM2p1, L::kM0q0, L::kM1_1F1F_P0, rSpan, rU8);
    ShiftRight<uint16_t, false>(
        BindUb<uint16_t>(L::kM1p2, rSpan), BindUb<uint16_t>(L::kM0q0, rSpan), 5U, MASK_PLACEHOLDER, rU8, u16);
    Oa512P(L::kM2p0, L::kM2q0, L::kM1p0, L::kM0q0, rSpan, rU8);
    PipeBarrier<PIPE_V>();

    And512P(L::kM0p0, L::kM1p2, L::kM2_0707_P1, rSpan, rU8);
    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(L::kM0q0, rSpan), BindUb<uint16_t>(L::kM2p1, rSpan), 3U, MASK_PLACEHOLDER, rU8, u16);
    Sub512P(L::kM1p0, L::kM2p0, L::kM2q0, rSpan, rU8);
    PipeBarrier<PIPE_V>();

    Muls<int16_t, false>(
        BindUb<int16_t>(L::kM1p1, rSpan), BindUb<int16_t>(L::kM0p0, rSpan), 9, MASK_PLACEHOLDER, rU8, u16);
    Muls<int16_t, false>(
        BindUb<int16_t>(L::kM2q1, rSpan), BindUb<int16_t>(L::kM0p0, rSpan), 18, MASK_PLACEHOLDER, rU8, u16);
    Oa512P(L::kM2p0, L::kM2q0, L::kM1p0, L::kM0q0, rSpan, rU8);
    PipeBarrier<PIPE_V>();

    Sub512P(L::kM0p1, L::kM2p0, L::kM2q0, rSpan, rU8);
    Oa512P(L::kM0p0, L::kM0q0, L::kM1p1, L::kM2q1, rSpan, rU8);
    PipeBarrier<PIPE_V>();
    Sub512P(L::kM1q0, L::kM0p0, L::kM0q0, rSpan, rU8);
    PipeBarrier<PIPE_V>();
    Oa512P(L::kM2p2, L::kM2q2, L::kM0p1, L::kM1q0, rSpan, rU8);
    PipeBarrier<PIPE_V>();
    Sub<int16_t, false>(
        BindUb<int16_t>(L::kOut0, cElems), BindUb<int16_t>(L::kM2p2, rSpan), BindUb<int16_t>(L::kM2q2, rSpan),
        MASK_PLACEHOLDER, rU8, bComp);
}

__aicore__ inline __attribute__((always_inline)) void Mul512PCombineAndReduce(
    uint32_t halfB, uint32_t cElems, uint32_t rSpan, uint32_t dSpan, uint8_t rU8, uint8_t dU8)
{
    Mul512PClMulCombine(dSpan, dU8);
    Mul512PReduceStep1(halfB, rSpan, rU8);
    Mul512PReduceStep2(cElems, rSpan, rU8);
}

static __aicore__ __attribute__((noinline, unused, aligned(64))) void RunK8MulSingle512PCore(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, uint32_t rowBegin, uint32_t myRows)
{
    using L = Mul512PLayout;
    if (myRows == 0U || myRows > L::kMaxRows) {
        return;
    }
    const uint64_t gmOff = static_cast<uint64_t>(rowBegin);
    CopyGmToUbSafe(L::kRawA, L::kMaxRows, a, gmOff, myRows);
    CopyGmToUbSafe(L::kRawB, L::kMaxRows, b, gmOff, myRows);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    ICachePreLoad(1);
    InitMul512PMasks();

    const uint32_t reps = (myRows + 255U) >> 8U;
    const uint32_t dblR = reps << 1U;
    const uint32_t halfB = reps << 9U;
    const uint8_t rU8 = static_cast<uint8_t>(reps);
    const uint8_t dU8 = static_cast<uint8_t>(dblR);
    const uint32_t cElems = reps << 7U;
    const uint32_t rSpan = (reps << 8U) - 128U;
    const uint32_t dSpan = (dblR << 8U) - 128U;

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Mul512PScatterAndClMul(reps, halfB, cElems, rSpan, dSpan, rU8, dU8);
    Mul512PCombineAndReduce(halfB, cElems, rSpan, dSpan, rU8, dU8);

    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    CopyUbToGmSafe(c, gmOff, L::kOut0, L::kMaxRows, myRows);
}

__aicore__ inline __attribute__((always_inline)) void RunK8MulSingle512POnly(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, uint32_t totalN, uint32_t chunksPerCore, uint32_t remChunks, uint32_t alignRows)
{
    uint32_t rowBegin = 0U;
    uint32_t myRows = 0U;
    ComputeCoreSlice(totalN, chunksPerCore, remChunks, alignRows, rowBegin, myRows);
    if (myRows == 0U) {
        return;
    }
    RunK8MulSingle512PCore(a, b, c, rowBegin, myRows);
}

#endif // !defined(__DAV_C220_CUBE__)

} // namespace Gf2kKernel

#endif
