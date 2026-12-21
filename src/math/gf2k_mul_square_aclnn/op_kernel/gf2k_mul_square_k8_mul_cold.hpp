/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GF2K_MUL_SQUARE_K8_MUL_COLD_HPP
#define GF2K_MUL_SQUARE_K8_MUL_COLD_HPP

#include "gf2k_mul_square_k8_mul_bt8_core.hpp"
#include "gf2k_mul_square_k8_sq.hpp"

namespace Gf2kKernel {

#if !defined(__DAV_C220_CUBE__)

struct MulK8ColdLayout {
    static constexpr uint32_t kCap = 8960U;
    static constexpr uint32_t kOut0 = 0U;
    static constexpr uint32_t kM0q0 = 8960U;
    static constexpr uint32_t kM0p0 = 17920U;
    static constexpr uint32_t kM0q1 = 26880U;
    static constexpr uint32_t kM0p1 = 35840U;
    static constexpr uint32_t kM0q2 = 44800U;
    static constexpr uint32_t kM0p2 = 53760U;
    static constexpr uint32_t kM0_49 = 62976U;
    static constexpr uint32_t kM0_92 = 63488U;
    static constexpr uint32_t kM0_24 = 64000U;
    static constexpr uint32_t kM0_1249 = 64512U;
    static constexpr uint32_t kM0_2492 = 65024U;

    static constexpr uint32_t kInB0 = 65536U;
    static constexpr uint32_t kM1q0 = 74496U;
    static constexpr uint32_t kM1p0 = 83456U;
    static constexpr uint32_t kM1q1 = 92416U;
    static constexpr uint32_t kM1p1 = 101376U;
    static constexpr uint32_t kM1q2 = 110336U;
    static constexpr uint32_t kM1p2 = 119296U;
    static constexpr uint32_t kM1_4924 = 128512U;
    static constexpr uint32_t kM1_1F1F = 129024U;

    static constexpr uint32_t kInA0 = 131072U;
    static constexpr uint32_t kM2q0 = 140032U;
    static constexpr uint32_t kM2p0 = 148992U;
    static constexpr uint32_t kM2q1 = 157952U;
    static constexpr uint32_t kM2p1 = 166912U;
    static constexpr uint32_t kM2q2 = 175872U;
    static constexpr uint32_t kM2p2 = 184832U;
    static constexpr uint32_t kM2_49 = 194048U;
    static constexpr uint32_t kM2_2492 = 194560U;
    static constexpr uint32_t kM2_00FF = 195072U;
    static constexpr uint32_t kM2_FF00 = 195584U;
    static constexpr uint32_t kM2_0707 = 196096U;

    static_assert(kM2_0707 + 512U == 196608U, "MulK8Cold peak UB");
};

__aicore__ inline __attribute__((always_inline)) void InitMulK8ColdMasks()
{
    using L = MulK8ColdLayout;
    SetFullMaskNorm();
    Duplicate<uint16_t, false>(BindUb<uint16_t>(L::kM0_49, 256U), 0x0049U, 128ULL, 2U, 1U, 8U);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(L::kM0_92, 256U), 0x0092U, 128ULL, 2U, 1U, 8U);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(L::kM0_24, 256U), 0x0024U, 128ULL, 2U, 1U, 8U);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(L::kM0_1249, 256U), 0x1249U, 128ULL, 2U, 1U, 8U);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(L::kM0_2492, 256U), 0x2492U, 128ULL, 2U, 1U, 8U);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(L::kM1_4924, 256U), 0x4924U, 128ULL, 2U, 1U, 8U);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(L::kM1_1F1F, 256U), 0x1F1FU, 128ULL, 2U, 1U, 8U);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(L::kM2_49, 256U), 0x0049U, 128ULL, 2U, 1U, 8U);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(L::kM2_2492, 256U), 0x2492U, 128ULL, 2U, 1U, 8U);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(L::kM2_00FF, 256U), 0x00FFU, 128ULL, 2U, 1U, 8U);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(L::kM2_FF00, 256U), 0xFF00U, 128ULL, 2U, 1U, 8U);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(L::kM2_0707, 256U), 0x0707U, 128ULL, 2U, 1U, 8U);
    PipeBarrier<PIPE_V>();
}

static __aicore__ __attribute__((noinline, cold, unused)) void UnpackMulK8Cold(
    uint32_t srcP0, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t m0, uint8_t evU8, uint8_t odU8)
{
    using L = MulK8ColdLayout;
    const uint32_t evSpan = (static_cast<uint32_t>(evU8) << 8U) - 128U;
    const uint32_t odSpan = (static_cast<uint32_t>(odU8) << 8U) - 128U;
    And0rrEven<0U>(d0, srcP0, m0, evSpan, evU8);
    And0rrEven<0U>(d1, srcP0, L::kM0_92, evSpan, evU8);
    And0rrEven<0U>(d2, srcP0, L::kM0_24, evSpan, evU8);
    And0rrOdd<0U>(d0, srcP0, m0, odSpan, odU8);
    And0rrOdd<0U>(d1, srcP0, L::kM0_92, odSpan, odU8);
    And0rrOdd<0U>(d2, srcP0, L::kM0_24, odSpan, odU8);
}

__aicore__ inline __attribute__((always_inline)) void MulI16Contig(uint32_t dst, uint32_t s0, uint32_t s1, uint8_t reps)
{
    const uint32_t el = static_cast<uint32_t>(reps) << 7U;
    const BinaryRepeatParams b1{1U, 1U, 1U, 8U, 8U, 8U};
    Mul<int16_t, false>(
        BindUb<int16_t>(dst, el), BindUb<int16_t>(s0, el), BindUb<int16_t>(s1, el), MASK_PLACEHOLDER, reps, b1);
}

static __aicore__ __attribute__((noinline, cold, unused)) void ClMul8ColdCore(uint32_t dstZ, uint32_t reps)
{
    using L = MulK8ColdLayout;
    const K8VecSpan sp = MakeK8VecSpan(reps);

    MulI16Contig(L::kM0p1, L::kM1q0, L::kM2p0, sp.rU8);
    MulI16Contig(L::kM0p2, L::kM1q1, L::kM2p1, sp.rU8);
    MulI16Contig(L::kM0q2, L::kM1q0, L::kM2p1, sp.rU8);
    MulI16Contig(L::kM2q0, L::kM1q1, L::kM0p0, sp.rU8);
    MulI16Contig(L::kM2q1, L::kM1q0, L::kM0p0, sp.rU8);
    MulI16Contig(L::kM2p2, L::kM1q2, L::kM0p0, sp.rU8);
    PipeBarrier<PIPE_V>();

    AddVecI16(L::kM1q0, L::kM0p1, L::kM2q0, sp.rU8);
    AddVecI16(L::kM1p0, L::kM2q1, L::kM0p2, sp.rU8);
    AddVecI16(L::kM1p2, L::kM0q2, L::kM2p2, sp.rU8);
    MulI16Contig(L::kM0p0, L::kM1q2, L::kM2p1, sp.rU8);
    MulI16Contig(L::kM0q0, L::kM1q2, L::kM2p0, sp.rU8);
    MulI16Contig(L::kM0q1, L::kM1q1, L::kM2p0, sp.rU8);
    PipeBarrier<PIPE_V>();

    And0rrEven<256U>(L::kM2q0, L::kM1q0, L::kM0_2492, sp.evSpan, sp.evU8);
    AddVecI16(L::kM2p0, L::kM1p0, L::kM0q0, sp.rU8);
    AddVecI16(L::kM2p1, L::kM1p2, L::kM0q1, sp.rU8);
    And0rrOdd<256U>(L::kM2q0, L::kM1q0, L::kM0_2492, sp.odSpan, sp.odU8);
    PipeBarrier<PIPE_V>();

    And0rrEven<0U>(L::kM1p2, L::kM2p0, L::kM0_1249, sp.evSpan, sp.evU8);
    And0rrEven<0U>(L::kM0q2, L::kM2p1, L::kM1_4924, sp.evSpan, sp.evU8);
    AddVecI16(L::kM1p0, L::kM2q0, L::kM0p0, sp.rU8);
    And0rrOdd<0U>(L::kM1p2, L::kM2p0, L::kM0_1249, sp.odSpan, sp.odU8);
    And0rrOdd<0U>(L::kM0q2, L::kM2p1, L::kM1_4924, sp.odSpan, sp.odU8);
    PipeBarrier<PIPE_V>();

    And0rrEven<0U>(L::kM0q0, L::kM1p0, L::kM2_2492, sp.evSpan, sp.evU8);
    AddVecI16(L::kM2p0, L::kM1p2, L::kM0q2, sp.rU8);
    And0rrOdd<0U>(L::kM0q0, L::kM1p0, L::kM2_2492, sp.odSpan, sp.odU8);
    PipeBarrier<PIPE_V>();

    AddVecI16(dstZ, L::kM0q0, L::kM2p0, sp.rU8);
}

__aicore__ inline __attribute__((always_inline)) void MulK8ColdReducePart1(uint32_t zOdOff, const K8VecSpan& sp)
{
    using L = MulK8ColdLayout;
    const UnaryRepeatParams u1{1U, 1U, 8U, 8U};

    And0rrEven<0U>(L::kM0p1, L::kM1p1, L::kM2_00FF, sp.evSpan, sp.evU8);
    And0rrEven<0U>(L::kM0p2, zOdOff, L::kM2_FF00, sp.evSpan, sp.evU8);
    ShiftRight<uint16_t, false>(
        BindUb<uint16_t>(L::kM2q0, sp.uElems), BindUb<uint16_t>(L::kM1p1, sp.uElems), 8U, MASK_PLACEHOLDER, sp.rU8, u1);
    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(L::kM2q1, sp.uElems), BindUb<uint16_t>(zOdOff, sp.uElems), 8U, MASK_PLACEHOLDER, sp.rU8, u1);
    And0rrOdd<0U>(L::kM0p1, L::kM1p1, L::kM2_00FF, sp.odSpan, sp.odU8);
    And0rrOdd<0U>(L::kM0p2, zOdOff, L::kM2_FF00, sp.odSpan, sp.odU8);
    PipeBarrier<PIPE_V>();

    AddVecI16(L::kM1p0, L::kM0p1, L::kM2q1, sp.rU8);
    AddVecI16(L::kM1p1, L::kM2q0, L::kM0p2, sp.rU8);
    PipeBarrier<PIPE_V>();
    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(L::kM0q0, sp.uElems), BindUb<uint16_t>(L::kM1p1, sp.uElems), 1U, MASK_PLACEHOLDER, sp.rU8, u1);
    PipeBarrier<PIPE_V>();
    OaVec(L::kM2p0, L::kM2q0, L::kM1p1, L::kM0q0, sp.rU8);
    PipeBarrier<PIPE_V>();
    SubVec(L::kM0q0, L::kM2p0, L::kM2q0, sp.rU8);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void MulK8ColdReducePart2(const K8VecSpan& sp)
{
    using L = MulK8ColdLayout;
    const UnaryRepeatParams u1{1U, 1U, 8U, 8U};

    And0rrEven<256U>(L::kM2p1, L::kM0q0, L::kM1_1F1F, sp.evSpan, sp.evU8);
    ShiftRight<uint16_t, false>(
        BindUb<uint16_t>(L::kM1p2, sp.uElems), BindUb<uint16_t>(L::kM0q0, sp.uElems), 5U, MASK_PLACEHOLDER, sp.rU8, u1);
    OaVec(L::kM2p0, L::kM2q0, L::kM1p0, L::kM0q0, sp.rU8);
    And0rrOdd<256U>(L::kM2p1, L::kM0q0, L::kM1_1F1F, sp.odSpan, sp.odU8);
    PipeBarrier<PIPE_V>();

    And0rrEven<0U>(L::kM0p0, L::kM1p2, L::kM2_0707, sp.evSpan, sp.evU8);
    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(L::kM0q0, sp.uElems), BindUb<uint16_t>(L::kM2p1, sp.uElems), 3U, MASK_PLACEHOLDER, sp.rU8, u1);
    SubVec(L::kM1p0, L::kM2p0, L::kM2q0, sp.rU8);
    And0rrOdd<0U>(L::kM0p0, L::kM1p2, L::kM2_0707, sp.odSpan, sp.odU8);
    PipeBarrier<PIPE_V>();

    Muls<int16_t, false>(
        BindUb<int16_t>(L::kM1p1, sp.uElems), BindUb<int16_t>(L::kM0p0, sp.uElems), 9, MASK_PLACEHOLDER, sp.rU8, u1);
    Muls<int16_t, false>(
        BindUb<int16_t>(L::kM2q1, sp.uElems), BindUb<int16_t>(L::kM0p0, sp.uElems), 18, MASK_PLACEHOLDER, sp.rU8, u1);
    OaVec(L::kM2p0, L::kM2q0, L::kM1p0, L::kM0q0, sp.rU8);
    PipeBarrier<PIPE_V>();

    SubVec(L::kM0p1, L::kM2p0, L::kM2q0, sp.rU8);
    OaVec(L::kM0p0, L::kM0q0, L::kM1p1, L::kM2q1, sp.rU8);
    PipeBarrier<PIPE_V>();
    SubVec(L::kM1q0, L::kM0p0, L::kM0q0, sp.rU8);
    PipeBarrier<PIPE_V>();
    OaVec(L::kM2p2, L::kM2q2, L::kM0p1, L::kM1q0, sp.rU8);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) uint32_t MulK8ColdFusedPass(uint32_t reps, const K8VecSpan& sp)
{
    using L = MulK8ColdLayout;
    const UnaryRepeatParams u1{1U, 1U, 8U, 8U};
    const uint32_t halfReps = (reps + 1U) & ~1U;
    const uint32_t halfOff = halfReps << 8U;
    const uint8_t hU8 = static_cast<uint8_t>(halfReps);
    Muls<int16_t, false>(
        BindUb<int16_t>(L::kInA0, sp.uElems), BindUb<int16_t>(L::kM0p0, sp.uElems), 1, MASK_PLACEHOLDER, sp.rU8, u1);
    ShiftRight<uint16_t, false>(
        BindUb<uint16_t>(L::kInA0 + halfOff, sp.uElems), BindUb<uint16_t>(L::kM0p0, sp.uElems), 8U, MASK_PLACEHOLDER,
        sp.rU8, u1);
    Muls<int16_t, false>(
        BindUb<int16_t>(L::kInB0, sp.uElems), BindUb<int16_t>(L::kM0p1, sp.uElems), 1, MASK_PLACEHOLDER, sp.rU8, u1);
    ShiftRight<uint16_t, false>(
        BindUb<uint16_t>(L::kInB0 + halfOff, sp.uElems), BindUb<uint16_t>(L::kM0p1, sp.uElems), 8U, MASK_PLACEHOLDER,
        sp.rU8, u1);
    PipeBarrier<PIPE_V>();
    UnpackMulK8Cold(L::kInA0, L::kM1q0, L::kM1q1, L::kM1q2, L::kM0_49, hU8, hU8);
    UnpackMulK8Cold(L::kInB0, L::kM0p0, L::kM2p0, L::kM2p1, L::kM2_49, hU8, hU8);
    PipeBarrier<PIPE_V>();
    ClMul8ColdCore(L::kM1p1, halfReps << 1U);
    PipeBarrier<PIPE_V>();
    return L::kM1p1 + halfOff;
}

__aicore__ inline __attribute__((always_inline)) uint32_t MulK8ColdTwoPass(uint32_t reps, const K8VecSpan& sp)
{
    using L = MulK8ColdLayout;
    const UnaryRepeatParams u1{1U, 1U, 8U, 8U};
    UnpackMulK8Cold(L::kInA0, L::kM1q0, L::kM1q1, L::kM1q2, L::kM0_49, sp.evU8, sp.odU8);
    UnpackMulK8Cold(L::kInB0, L::kM0p0, L::kM2p0, L::kM2p1, L::kM2_49, sp.evU8, sp.odU8);
    PipeBarrier<PIPE_V>();
    ClMul8ColdCore(L::kM1p1, reps);
    ShiftRight<uint16_t, false>(
        BindUb<uint16_t>(L::kM1p0, sp.uElems), BindUb<uint16_t>(L::kInA0, sp.uElems), 8U, MASK_PLACEHOLDER, sp.rU8, u1);
    ShiftRight<uint16_t, false>(
        BindUb<uint16_t>(L::kM2p2, sp.uElems), BindUb<uint16_t>(L::kInB0, sp.uElems), 8U, MASK_PLACEHOLDER, sp.rU8, u1);
    PipeBarrier<PIPE_V>();
    UnpackMulK8Cold(L::kM2p2, L::kM1q0, L::kM1q1, L::kM1q2, L::kM0_49, sp.evU8, sp.odU8);
    UnpackMulK8Cold(L::kM1p0, L::kM0p0, L::kM2p0, L::kM2p1, L::kM2_49, sp.evU8, sp.odU8);
    PipeBarrier<PIPE_V>();
    ClMul8ColdCore(L::kM1p0, reps);
    PipeBarrier<PIPE_V>();
    return L::kM1p0;
}

static __aicore__ __attribute__((noinline, cold, unused)) void ComputeMulK8ColdCore(
    uint32_t reps, bool doPreload, bool fusedInMb0)
{
    if (doPreload) {
        ICachePreLoad(2);
    }
    const K8VecSpan sp = MakeK8VecSpan(reps);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    const uint32_t zOdOff = fusedInMb0 ? MulK8ColdFusedPass(reps, sp) : MulK8ColdTwoPass(reps, sp);
    MulK8ColdReducePart1(zOdOff, sp);
    MulK8ColdReducePart2(sp);
}

static __aicore__ __attribute__((noinline, cold, unused)) void RunK8MulSingle0rrCold(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, uint32_t rowBegin, uint32_t myRows, bool doPreload)
{
    using L = MulK8ColdLayout;
    const uint32_t rawReps = (myRows + 255U) >> 8U;
    const uint32_t reps = (rawReps < 2U) ? 2U : rawReps;
    const bool useFused = (reps <= 16U);
    const uint32_t inAOff = useFused ? L::kM0p0 : L::kInA0;
    const uint32_t inBOff = useFused ? L::kM0p1 : L::kInB0;
    CopyGmToUbPairFast(inAOff, inBOff, L::kCap, a, b, static_cast<uint64_t>(rowBegin), myRows);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    InitMulK8ColdMasks();
    ComputeMulK8ColdCore(reps, doPreload, useFused);
    SubVec(L::kOut0, L::kM2p2, L::kM2q2, static_cast<uint8_t>(reps));
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    CopyUbToGmFast(c, static_cast<uint64_t>(rowBegin), L::kOut0, L::kCap, myRows);
}

__aicore__ inline __attribute__((always_inline)) void RunK8MulLargeOnly(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, uint32_t totalN, uint32_t chunksPerCore, uint32_t remChunks, uint32_t alignRows)
{
    uint32_t rowBegin = 0U;
    uint32_t myRows = 0U;
    ComputeCoreSlice(totalN, chunksPerCore, remChunks, alignRows, rowBegin, myRows);
    if (myRows == 0U) {
        return;
    }
    if (__builtin_expect(myRows > MulK8ColdLayout::kCap, 1)) {
        RunK8MulBt8(a, b, c, static_cast<uint64_t>(rowBegin), myRows);
        return;
    }
    RunK8MulSingle0rrCold(a, b, c, rowBegin, myRows, true);
}

#endif // !defined(__DAV_C220_CUBE__)

} // namespace Gf2kKernel

#endif
