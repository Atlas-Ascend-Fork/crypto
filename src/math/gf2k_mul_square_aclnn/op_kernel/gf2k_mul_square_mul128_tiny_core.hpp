/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GF2K_MUL_SQUARE_MUL128_TINY_CORE_HPP
#define GF2K_MUL_SQUARE_MUL128_TINY_CORE_HPP

#include "gf2k_mul_square_common.hpp"

namespace Gf2kKernel {

#if !defined(__DAV_C220_CUBE__)

struct LayoutKaraTiny {
    static constexpr uint32_t kMB0 = 0U;
    static constexpr uint32_t kMB1 = 65536U;
    static constexpr uint32_t kMB2 = 131072U;
    static constexpr uint32_t kTile = 64U;
    static constexpr uint32_t kStepO = 6912U;
    static constexpr uint32_t kStepE = 7168U;
    static constexpr uint32_t kBBase = kMB2 + 3U * kStepE + 256U;

    static constexpr uint32_t kZeroBuf = kMB0 + 59904U;
    static constexpr uint32_t kRawB = kMB0 + 60928U;
    static constexpr uint32_t kRawA = kMB0 + 61952U;
    static constexpr uint32_t kOutC = kMB1 + 62464U;
    static constexpr uint32_t kMasks1 = kMB1 + 64000U;
    static constexpr uint32_t kMasks1M2 = kMB2 + 63232U;
    static constexpr uint32_t kMasks2 = kMB2 + 64000U;
    static constexpr uint32_t kLOff = kMB0 + 20480U;
    static constexpr uint32_t kHOff = kMB2 + 30976U;

    static_assert(6U * kStepO <= 59904U && kRawA + 1024U <= kMB1, "KaraTiny MB0");
    static_assert(9U * kStepO <= 62464U && kOutC + 1024U <= kMasks1 && kMasks1 + 1536U == kMB2, "KaraTiny MB1");
    static_assert(kBBase + 2U * kStepE + 6912U <= kMasks1M2 && kMasks2 + 1536U == 196608U, "KaraTiny MB2");
};

__aicore__ inline __attribute__((always_inline)) void InitClMul16MaskPair(uint32_t m1Off, uint32_t m2Off)
{
    Duplicate<uint32_t, false>(BindUb<uint32_t>(m1Off + 0U, 128U), 0x00009249U, 64ULL, 2U, 1U, 8U);
    Duplicate<uint32_t, false>(BindUb<uint32_t>(m1Off + 512U, 128U), 0x00002492U, 64ULL, 2U, 1U, 8U);
    Duplicate<uint32_t, false>(BindUb<uint32_t>(m1Off + 1024U, 128U), 0x00004924U, 64ULL, 2U, 1U, 8U);
    Duplicate<uint32_t, false>(BindUb<uint32_t>(m2Off + 0U, 128U), 0x49249249U, 64ULL, 2U, 1U, 8U);
    Duplicate<uint32_t, false>(BindUb<uint32_t>(m2Off + 512U, 128U), 0x12492492U, 64ULL, 2U, 1U, 8U);
    Duplicate<uint32_t, false>(BindUb<uint32_t>(m2Off + 1024U, 128U), 0x24924924U, 64ULL, 2U, 1U, 8U);
}

__aicore__ inline __attribute__((always_inline)) void MulI32Contig(uint32_t dst, uint32_t s0, uint32_t s1, uint8_t reps)
{
    const uint32_t el = static_cast<uint32_t>(reps) * 64U;
    const BinaryRepeatParams b1{1U, 1U, 1U, 8U, 8U, 8U};
    Mul<int32_t, false>(
        BindUb<int32_t>(dst, el), BindUb<int32_t>(s0, el), BindUb<int32_t>(s1, el), MASK_PLACEHOLDER, reps, b1);
}

__aicore__ inline __attribute__((always_inline)) void AddI32Contig(uint32_t dst, uint32_t s0, uint32_t s1, uint8_t reps)
{
    const uint32_t el = static_cast<uint32_t>(reps) * 64U;
    const BinaryRepeatParams b1{1U, 1U, 1U, 8U, 8U, 8U};
    Add<int32_t, false>(
        BindUb<int32_t>(dst, el), BindUb<int32_t>(s0, el), BindUb<int32_t>(s1, el), MASK_PLACEHOLDER, reps, b1);
}

static __aicore__ __attribute__((noinline, unused)) void AndOppAny(
    uint32_t dstOff, uint32_t srcOff, uint32_t maskBase512, uint8_t reps)
{
    const BinaryRepeatParams b2{1U, 1U, 1U, 16U, 16U, 0U};
    const uint8_t evenReps = static_cast<uint8_t>((static_cast<uint32_t>(reps) + 1U) >> 1U);
    const uint8_t oddReps = static_cast<uint8_t>(static_cast<uint32_t>(reps) >> 1U);
    const uint32_t evenSpan = static_cast<uint32_t>(evenReps) * 256U - 128U;
    const uint32_t oddSpan = static_cast<uint32_t>(oddReps) * 256U - 128U;
    const uint32_t mEven = maskBase512 + (((srcOff & 256U) == 0U) ? 256U : 0U);
    const uint32_t mOdd = mEven ^ 256U;
    And<uint16_t, false>(
        BindUb<uint16_t>(dstOff, evenSpan), BindUb<uint16_t>(srcOff, evenSpan), BindUb<uint16_t>(mEven, 128U),
        MASK_PLACEHOLDER, evenReps, b2);
    And<uint16_t, false>(
        BindUb<uint16_t>(dstOff + 256U, oddSpan), BindUb<uint16_t>(srcOff + 256U, oddSpan),
        BindUb<uint16_t>(mOdd, 128U), MASK_PLACEHOLDER, oddReps, b2);
}

__aicore__ inline __attribute__((always_inline)) void KaraTinyExpandWave1()
{
    using L = LayoutKaraTiny;
    constexpr uint32_t kMB0 = L::kMB0;
    constexpr uint32_t kMB1 = L::kMB1;
    constexpr uint32_t kMB2 = L::kMB2;

    OaVec(kMB0 + 0U, kMB0 + 256U, kMB2 + 0U, kMB2 + 256U, 1U);
    OaVec(kMB0 + 512U, kMB0 + 768U, kMB2 + 768U, kMB2 + 1024U, 1U);
    OaVec(kMB0 + 1024U, kMB0 + 1792U, kMB2 + 0U, kMB2 + 768U, 2U);
    OaVec(kMB0 + 2560U, kMB0 + 2816U, kMB2 + 2304U, kMB2 + 2560U, 1U);
    OaVec(kMB0 + 3072U, kMB0 + 3328U, kMB2 + 3072U, kMB2 + 3328U, 1U);
    OaVec(kMB0 + 3584U, kMB0 + 4352U, kMB2 + 2304U, kMB2 + 3072U, 2U);
    OaVec(kMB0 + 5120U, kMB0 + 5376U, kMB1 + 0U, kMB1 + 256U, 1U);
    OaVec(kMB0 + 5632U, kMB0 + 5888U, kMB1 + 768U, kMB1 + 1024U, 1U);
    OaVec(kMB0 + 6144U, kMB0 + 6912U, kMB1 + 0U, kMB1 + 768U, 2U);
    OaVec(kMB0 + 7680U, kMB0 + 7936U, kMB1 + 2304U, kMB1 + 2560U, 1U);
    OaVec(kMB0 + 8192U, kMB0 + 8448U, kMB1 + 3072U, kMB1 + 3328U, 1U);
    OaVec(kMB0 + 8704U, kMB0 + 9472U, kMB1 + 2304U, kMB1 + 3072U, 2U);
    PipeBarrier<PIPE_V>();

    SubVec(kMB2 + 512U, kMB0 + 0U, kMB0 + 256U, 1U);
    SubVec(kMB2 + 1280U, kMB0 + 512U, kMB0 + 768U, 1U);
    SubVec(kMB2 + 1536U, kMB0 + 1024U, kMB0 + 1792U, 2U);
    SubVec(kMB2 + 2816U, kMB0 + 2560U, kMB0 + 2816U, 1U);
    SubVec(kMB2 + 3584U, kMB0 + 3072U, kMB0 + 3328U, 1U);
    SubVec(kMB2 + 3840U, kMB0 + 3584U, kMB0 + 4352U, 2U);
    SubVec(kMB1 + 512U, kMB0 + 5120U, kMB0 + 5376U, 1U);
    SubVec(kMB1 + 1280U, kMB0 + 5632U, kMB0 + 5888U, 1U);
    SubVec(kMB1 + 1536U, kMB0 + 6144U, kMB0 + 6912U, 2U);
    SubVec(kMB1 + 2816U, kMB0 + 7680U, kMB0 + 7936U, 1U);
    SubVec(kMB1 + 3584U, kMB0 + 8192U, kMB0 + 8448U, 1U);
    SubVec(kMB1 + 3840U, kMB0 + 8704U, kMB0 + 9472U, 2U);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void KaraTinyExpandWave2And3()
{
    using L = LayoutKaraTiny;
    constexpr uint32_t kMB0 = L::kMB0;
    constexpr uint32_t kMB1 = L::kMB1;
    constexpr uint32_t kMB2 = L::kMB2;

    OaVec(kMB0 + 0U, kMB0 + 256U, kMB2 + 512U, kMB2 + 1280U, 1U);
    OaVec(kMB0 + 512U, kMB0 + 768U, kMB2 + 2816U, kMB2 + 3584U, 1U);
    OaVec(kMB0 + 1024U, kMB0 + 1280U, kMB1 + 512U, kMB1 + 1280U, 1U);
    OaVec(kMB0 + 1536U, kMB0 + 1792U, kMB1 + 2816U, kMB1 + 3584U, 1U);
    PipeBarrier<PIPE_V>();
    SubVec(kMB2 + 2048U, kMB0 + 0U, kMB0 + 256U, 1U);
    SubVec(kMB2 + 4352U, kMB0 + 512U, kMB0 + 768U, 1U);
    SubVec(kMB1 + 2048U, kMB0 + 1024U, kMB0 + 1280U, 1U);
    SubVec(kMB1 + 4352U, kMB0 + 1536U, kMB0 + 1792U, 1U);
    PipeBarrier<PIPE_V>();

    OaVec(kMB0 + 0U, kMB0 + 2304U, kMB2 + 0U, kMB2 + 2304U, 9U);
    OaVec(kMB0 + 4608U, kMB0 + 6912U, kMB1 + 0U, kMB1 + 2304U, 9U);
    PipeBarrier<PIPE_V>();
    SubVec(kMB2 + 4608U, kMB0 + 0U, kMB0 + 2304U, 9U);
    SubVec(kMB1 + 4608U, kMB0 + 4608U, kMB0 + 6912U, 9U);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void KaraTinyClMul16(uint16_t blkLen, uint16_t srcGap, uint8_t rOp)
{
    using L = LayoutKaraTiny;
    constexpr uint32_t kA0 = L::kMB2;
    constexpr uint32_t kA1 = L::kMB2 + L::kStepE;
    constexpr uint32_t kA2 = L::kMB2 + 2U * L::kStepE;
    constexpr uint32_t kB0 = L::kBBase;
    constexpr uint32_t kB1 = L::kBBase + L::kStepE;
    constexpr uint32_t kB2 = L::kBBase + 2U * L::kStepE;

    const DataCopyParams packP{27U, blkLen, srcGap, 0U};
    DataCopy(BindUb<uint8_t>(L::kMB0, 6912U), BindUb<uint8_t>(L::kMB2, 6912U), packP);
    DataCopy(BindUb<uint8_t>(L::kMB0 + 7168U, 6912U), BindUb<uint8_t>(L::kMB1, 6912U), packP);
    PipeBarrier<PIPE_V>();

    AndOppAny(kA0, L::kMB0, L::kMasks1, rOp);
    AndOppAny(kB0, L::kMB0 + 7168U, L::kMasks1, rOp);
    AndOppAny(kA1, L::kMB0, L::kMasks1 + 512U, rOp);
    AndOppAny(kB1, L::kMB0 + 7168U, L::kMasks1 + 512U, rOp);
    AndOppAny(kA2, L::kMB0, L::kMasks1 + 1024U, rOp);
    AndOppAny(kB2, L::kMB0 + 7168U, L::kMasks1 + 1024U, rOp);
    PipeBarrier<PIPE_V>();

    MulI32Contig(L::kMB1 + 0U * L::kStepO, kA0, kB0, rOp);
    MulI32Contig(L::kMB1 + 1U * L::kStepO, kA1, kB2, rOp);
    MulI32Contig(L::kMB1 + 2U * L::kStepO, kA2, kB1, rOp);
    MulI32Contig(L::kMB1 + 3U * L::kStepO, kA0, kB1, rOp);
    MulI32Contig(L::kMB1 + 4U * L::kStepO, kA1, kB0, rOp);
    MulI32Contig(L::kMB1 + 5U * L::kStepO, kA2, kB2, rOp);
    MulI32Contig(L::kMB1 + 6U * L::kStepO, kA0, kB2, rOp);
    MulI32Contig(L::kMB1 + 7U * L::kStepO, kA2, kB0, rOp);
    MulI32Contig(L::kMB1 + 8U * L::kStepO, kA1, kB1, rOp);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void KaraTinyClMulCombine(
    uint16_t blkLen, uint16_t srcGap, uint8_t rOp)
{
    using L = LayoutKaraTiny;
    AndOppAny(L::kMB0 + 0U * L::kStepO, L::kMB1 + 0U * L::kStepO, L::kMasks2, rOp);
    AndOppAny(L::kMB0 + 1U * L::kStepO, L::kMB1 + 1U * L::kStepO, L::kMasks2, rOp);
    AndOppAny(L::kMB0 + 2U * L::kStepO, L::kMB1 + 3U * L::kStepO, L::kMasks2 + 512U, rOp);
    AndOppAny(L::kMB0 + 3U * L::kStepO, L::kMB1 + 4U * L::kStepO, L::kMasks2 + 512U, rOp);
    AndOppAny(L::kMB0 + 4U * L::kStepO, L::kMB1 + 6U * L::kStepO, L::kMasks2 + 1024U, rOp);
    AndOppAny(L::kMB0 + 5U * L::kStepO, L::kMB1 + 7U * L::kStepO, L::kMasks2 + 1024U, rOp);
    PipeBarrier<PIPE_V>();

    AddI32Contig(L::kMB2 + 256U, L::kMB0 + 0U * L::kStepO, L::kMB0 + 1U * L::kStepO, rOp);
    AddI32Contig(L::kMB2 + L::kStepE, L::kMB0 + 2U * L::kStepO, L::kMB0 + 3U * L::kStepO, rOp);
    AddI32Contig(L::kMB2 + 2U * L::kStepE + 256U, L::kMB0 + 4U * L::kStepO, L::kMB0 + 5U * L::kStepO, rOp);
    PipeBarrier<PIPE_V>();

    AddI32Contig(L::kMB0 + 0U * L::kStepO, L::kMB2 + 256U, L::kMB1 + 2U * L::kStepO, rOp);
    AddI32Contig(L::kMB0 + 1U * L::kStepO, L::kMB2 + L::kStepE, L::kMB1 + 5U * L::kStepO, rOp);
    AddI32Contig(L::kMB0 + 2U * L::kStepO, L::kMB2 + 2U * L::kStepE + 256U, L::kMB1 + 8U * L::kStepO, rOp);
    PipeBarrier<PIPE_V>();

    AndOppAny(L::kMB1 + 0U * L::kStepO, L::kMB0 + 0U * L::kStepO, L::kMasks2, rOp);
    AndOppAny(L::kMB1 + 1U * L::kStepO, L::kMB0 + 1U * L::kStepO, L::kMasks2 + 512U, rOp);
    AndOppAny(L::kMB1 + 2U * L::kStepO, L::kMB0 + 2U * L::kStepO, L::kMasks2 + 1024U, rOp);
    PipeBarrier<PIPE_V>();

    AddI32Contig(L::kMB0 + 256U, L::kMB1 + 0U * L::kStepO, L::kMB1 + 1U * L::kStepO, rOp);
    PipeBarrier<PIPE_V>();
    AddI32Contig(L::kMB2, L::kMB0 + 256U, L::kMB1 + 2U * L::kStepO, rOp);
    PipeBarrier<PIPE_V>();

    const DataCopyParams unpackP{27U, blkLen, 0U, srcGap};
    DataCopy(BindUb<uint8_t>(L::kMB0, 6912U), BindUb<uint8_t>(L::kMB2, 6912U), unpackP);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void KaraTinyRecombineL2()
{
    using L = LayoutKaraTiny;
    const UnaryRepeatParams u1{1U, 1U, 8U, 8U};

    OaVec(L::kMB2, L::kMB2 + 2304U, L::kMB0, L::kMB0 + 2304U, 9U);
    PipeBarrier<PIPE_V>();
    SubVec(L::kMB1 + 256U, L::kMB2, L::kMB2 + 2304U, 9U);
    PipeBarrier<PIPE_V>();
    OaVec(L::kMB2, L::kMB2 + 2304U, L::kMB1 + 256U, L::kMB0 + 4608U, 9U);
    PipeBarrier<PIPE_V>();
    SubVec(L::kMB1 + 256U, L::kMB2, L::kMB2 + 2304U, 9U);
    PipeBarrier<PIPE_V>();

    ShiftLeft<uint32_t, false>(
        BindUb<uint32_t>(L::kMB2 + 256U, 576U), BindUb<uint32_t>(L::kMB1 + 256U, 576U), 16U, MASK_PLACEHOLDER, 9U, u1);
    ShiftRight<uint32_t, false>(
        BindUb<uint32_t>(L::kMB2 + 2560U, 576U), BindUb<uint32_t>(L::kMB1 + 256U, 576U), 16U, MASK_PLACEHOLDER, 9U, u1);
    PipeBarrier<PIPE_V>();

    OaVec(L::kMB1, L::kMB1 + 2304U, L::kMB0, L::kMB2 + 256U, 9U);
    OaVec(L::kMB1 + 4608U, L::kMB1 + 6912U, L::kMB0 + 2304U, L::kMB2 + 2560U, 9U);
    PipeBarrier<PIPE_V>();

    SubVec(L::kMB2, L::kMB1, L::kMB1 + 2304U, 3U);
    SubVec(L::kMB0 + 1024U, L::kMB1 + 4608U, L::kMB1 + 6912U, 3U);
    SubVec(L::kMB2 + 768U, L::kMB1 + 768U, L::kMB1 + 3072U, 3U);
    SubVec(L::kMB0 + 1792U, L::kMB1 + 5376U, L::kMB1 + 7680U, 3U);
    SubVec(L::kMB0 + 256U, L::kMB1 + 1536U, L::kMB1 + 3840U, 3U);
    SubVec(L::kMB2 + 1536U, L::kMB1 + 6144U, L::kMB1 + 8448U, 3U);

    SubVec(L::kLOff, L::kMB1, L::kMB1 + 2304U, 1U);
    SubVec(L::kMB2 + 24576U, L::kMB1 + 256U, L::kMB1 + 2560U, 1U);
    SubVec(L::kMB2 + 20736U, L::kMB1 + 512U, L::kMB1 + 2816U, 1U);
    SubVec(L::kMB0 + 25088U, L::kMB1 + 5376U, L::kMB1 + 7680U, 1U);
    SubVec(L::kMB0 + 23040U, L::kMB1 + 5632U, L::kMB1 + 7936U, 1U);
    SubVec(L::kMB2 + 22784U, L::kMB1 + 5888U, L::kMB1 + 8192U, 1U);
    SubVec(L::kHOff + 768U, L::kMB1 + 5632U, L::kMB1 + 7936U, 1U);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void KaraTinyRecombineL1AndL0()
{
    using L = LayoutKaraTiny;
    OaVec(L::kMB1, L::kMB1 + 768U, L::kMB2, L::kMB0 + 256U, 3U);
    OaVec(L::kMB1 + 1536U, L::kMB1 + 2304U, L::kMB0 + 1792U, L::kMB2 + 1536U, 3U);
    OaVec(L::kMB1 + 3072U, L::kMB1 + 3840U, L::kMB2 + 768U, L::kMB0 + 1024U, 3U);
    PipeBarrier<PIPE_V>();
    SubVec(L::kMB2 + 2304U, L::kMB1, L::kMB1 + 768U, 3U);
    SubVec(L::kMB2 + 3328U, L::kMB1 + 1536U, L::kMB1 + 2304U, 3U);
    SubVec(L::kMB0 + 2560U, L::kMB1 + 3072U, L::kMB1 + 3840U, 3U);
    PipeBarrier<PIPE_V>();
    OaVec(L::kMB1 + 3072U, L::kMB1 + 3840U, L::kMB2 + 2304U, L::kMB0 + 2560U, 3U);
    OaVec(L::kMB1 + 1536U, L::kMB1 + 2304U, L::kMB2 + 3328U, L::kMB0 + 2560U, 3U);
    PipeBarrier<PIPE_V>();

    SubVec(L::kLOff + 256U, L::kMB1 + 3072U, L::kMB1 + 3840U, 1U);
    SubVec(L::kMB2 + 24832U, L::kMB1 + 3328U, L::kMB1 + 4096U, 1U);
    SubVec(L::kMB2 + 20992U, L::kMB1 + 3584U, L::kMB1 + 4352U, 1U);
    SubVec(L::kMB0 + 24832U, L::kMB1 + 1536U, L::kMB1 + 2304U, 1U);
    SubVec(L::kMB0 + 22784U, L::kMB1 + 1792U, L::kMB1 + 2560U, 1U);
    SubVec(L::kMB2 + 22528U, L::kMB1 + 2048U, L::kMB1 + 2816U, 1U);
    SubVec(L::kHOff + 512U, L::kMB1 + 1792U, L::kMB1 + 2560U, 1U);
    PipeBarrier<PIPE_V>();

    OaVec(L::kMB1, L::kMB1 + 768U, L::kLOff, L::kMB2 + 20736U, 2U);
    OaVec(L::kMB1 + 1536U, L::kMB1 + 2304U, L::kMB0 + 22784U, L::kMB2 + 22528U, 2U);
    OaVec(L::kMB1 + 3072U, L::kMB1 + 3840U, L::kMB2 + 24576U, L::kMB0 + 24832U, 2U);
    PipeBarrier<PIPE_V>();
    SubVec(L::kMB2, L::kMB1, L::kMB1 + 768U, 2U);
    SubVec(L::kMB2 + 1024U, L::kMB1 + 1536U, L::kMB1 + 2304U, 2U);
    SubVec(L::kMB0 + 256U, L::kMB1 + 3072U, L::kMB1 + 3840U, 2U);
    PipeBarrier<PIPE_V>();
    OaVec(L::kMB1 + 3072U, L::kMB1 + 3840U, L::kMB2, L::kMB0 + 256U, 2U);
    OaVec(L::kMB1 + 1536U, L::kMB1 + 2304U, L::kMB2 + 1024U, L::kMB0 + 256U, 2U);
    PipeBarrier<PIPE_V>();
    SubVec(L::kLOff + 512U, L::kMB1 + 3072U, L::kMB1 + 3840U, 2U);
    SubVec(L::kHOff, L::kMB1 + 1536U, L::kMB1 + 2304U, 2U);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void KaraTinyRed87Shifts()
{
    using L = LayoutKaraTiny;
    constexpr uint32_t kLOff = L::kMB0 + 20480U;
    constexpr uint32_t kHOff = L::kMB2 + 30976U;
    const UnaryRepeatParams u1{1U, 1U, 8U, 8U};

    ShiftRight<uint32_t, false>(
        BindUb<uint32_t>(L::kMB1, 256U), BindUb<uint32_t>(kHOff, 256U), 31U, MASK_PLACEHOLDER, 4U, u1);
    ShiftRight<uint32_t, false>(
        BindUb<uint32_t>(L::kMB1 + 1280U, 192U), BindUb<uint32_t>(kHOff, 192U), 30U, MASK_PLACEHOLDER, 3U, u1);
    ShiftRight<uint32_t, false>(
        BindUb<uint32_t>(L::kMB1 + 2560U, 256U), BindUb<uint32_t>(kHOff, 256U), 25U, MASK_PLACEHOLDER, 4U, u1);
    ShiftLeft<uint32_t, false>(
        BindUb<uint32_t>(L::kMB1 + 3840U, 256U), BindUb<uint32_t>(kHOff, 256U), 1U, MASK_PLACEHOLDER, 4U, u1);
    ShiftLeft<uint32_t, false>(
        BindUb<uint32_t>(L::kMB1 + 5120U, 256U), BindUb<uint32_t>(kHOff, 256U), 2U, MASK_PLACEHOLDER, 4U, u1);
    ShiftLeft<uint32_t, false>(
        BindUb<uint32_t>(L::kMB1 + 6400U, 256U), BindUb<uint32_t>(kHOff, 256U), 7U, MASK_PLACEHOLDER, 4U, u1);
    OaVec(L::kMB1 + 7680U, L::kMB1 + 8960U, kLOff, kHOff, 4U);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void KaraTinyRed87Part1()
{
    using L = LayoutKaraTiny;
    const UnaryRepeatParams u1{1U, 1U, 8U, 8U};

    KaraTinyRed87Shifts();
    SubVec(L::kMB0, L::kMB1 + 7680U, L::kMB1 + 8960U, 4U);
    OaVec(L::kMB0 + 1280U, L::kMB0 + 2560U, L::kMB1, L::kMB1 + 1280U, 3U);
    OaVec(L::kMB0 + 3840U, L::kMB0 + 5120U, L::kMB1 + 3840U, L::kMB1 + 5120U, 4U);
    Muls<int16_t, false>(
        BindUb<int16_t>(L::kMB0 + 6400U, 128U), BindUb<int16_t>(L::kMB1 + 768U, 128U), 393, MASK_PLACEHOLDER, 1U, u1);
    Muls<int16_t, false>(
        BindUb<int16_t>(L::kMB0 + 6656U, 128U), BindUb<int16_t>(L::kMB1 + 3328U, 128U), 129, MASK_PLACEHOLDER, 1U, u1);
    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(L::kMB0 + 6912U, 128U), BindUb<uint16_t>(L::kMB1 + 3328U, 128U), 1U, MASK_PLACEHOLDER, 1U, u1);
    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(L::kMB0 + 7168U, 128U), BindUb<uint16_t>(L::kMB1 + 3328U, 128U), 2U, MASK_PLACEHOLDER, 1U, u1);
    ShiftRight<uint32_t, false>(
        BindUb<uint32_t>(L::kMB0 + 7424U, 64U), BindUb<uint32_t>(L::kMB1 + 4608U, 64U), 31U, MASK_PLACEHOLDER, 1U, u1);
    PipeBarrier<PIPE_V>();

    SubVec(L::kMB2 + 256U, L::kMB0 + 1280U, L::kMB0 + 2560U, 3U);
    SubVec(L::kMB2 + 1536U, L::kMB0 + 3840U, L::kMB0 + 5120U, 4U);
    Muls<int16_t, false>(
        BindUb<int16_t>(L::kMB2 + 1280U, 128U), BindUb<int16_t>(L::kMB0 + 7424U, 128U), 135, MASK_PLACEHOLDER, 1U, u1);
    OaVec(L::kMB2 + 2816U, L::kMB2 + 4096U, L::kMB0, L::kMB1 + 6400U, 4U);
    OaVec(L::kMB2 + 5376U, L::kMB2 + 5632U, L::kMB0 + 6400U, L::kMB0 + 6656U, 1U);
    OaVec(L::kMB2 + 5888U, L::kMB2 + 6144U, L::kMB0 + 6912U, L::kMB0 + 7168U, 1U);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void KaraTinyRed87Part2()
{
    using L = LayoutKaraTiny;
    constexpr uint32_t kMB0 = L::kMB0;
    constexpr uint32_t kMB1 = L::kMB1;
    constexpr uint32_t kMB2 = L::kMB2;
    const UnaryRepeatParams u1{1U, 1U, 8U, 8U};

    SubVec(kMB0 + 256U, kMB2 + 2816U, kMB2 + 4096U, 4U);
    SubVec(kMB0, kMB2 + 5376U, kMB2 + 5632U, 1U);
    SubVec(kMB0 + 1280U, kMB2 + 5888U, kMB2 + 6144U, 1U);
    OaVec(kMB0 + 1536U, kMB0 + 2816U, kMB2 + 256U, kMB1 + 2560U, 3U);
    OaVec(kMB0 + 4096U, kMB0 + 4352U, kMB2 + 1536U, kMB2 + 1280U, 1U);
    ShiftRight<uint32_t, false>(
        BindUb<uint32_t>(kMB0 + 4608U, 64U), BindUb<uint32_t>(kMB2 + 1536U, 64U), 16U, MASK_PLACEHOLDER, 1U, u1);
    PipeBarrier<PIPE_V>();

    SubVec(kMB1, kMB0 + 1536U, kMB0 + 2816U, 3U);
    SubVec(kMB1 + 1024U, kMB0 + 4096U, kMB0 + 4352U, 1U);
    OaVec(kMB1 + 1280U, kMB1 + 2560U, kMB0 + 512U, kMB2 + 1792U, 3U);
    OaVec(kMB1 + 3840U, kMB1 + 4096U, kMB0 + 256U, kMB0, 1U);
    ShiftRight<uint32_t, false>(
        BindUb<uint32_t>(kMB1 + 4352U, 64U), BindUb<uint32_t>(kMB0 + 256U, 64U), 16U, MASK_PLACEHOLDER, 1U, u1);
    PipeBarrier<PIPE_V>();

    SubVec(kMB2 + 1280U, kMB1 + 1280U, kMB1 + 2560U, 3U);
    SubVec(kMB2 + 2560U, kMB1 + 3840U, kMB1 + 4096U, 1U);
    OaVec(kMB2 + 2816U, kMB2 + 3072U, kMB0 + 1280U, kMB1 + 1024U, 1U);
    OaVec(kMB2 + 3328U, kMB2 + 3584U, kMB1 + 4352U, kMB0 + 4608U, 1U);
    PipeBarrier<PIPE_V>();

    SubVec(kMB0 + 256U, kMB2 + 2816U, kMB2 + 3072U, 1U);
    SubVec(kMB0 + 3072U, kMB2 + 3328U, kMB2 + 3584U, 1U);
    ShiftRight<uint32_t, false>(
        BindUb<uint32_t>(kMB0 + 3328U, 192U), BindUb<uint32_t>(kMB2 + 1280U, 192U), 16U, MASK_PLACEHOLDER, 3U, u1);
    OaVec(kMB0 + 1024U, kMB0 + 1792U, kMB2 + 1280U, kMB1, 3U);
    PipeBarrier<PIPE_V>();

    OaVec(kMB1, kMB1 + 256U, kMB2 + 2560U, kMB0 + 256U, 1U);
    PipeBarrier<PIPE_V>();
    SubVec(kMB2, kMB1, kMB1 + 256U, 1U);
    SubVec(kMB2 + 256U, kMB0 + 1024U, kMB0 + 1792U, 3U);
    PipeBarrier<PIPE_V>();
}

static __aicore__ __attribute__((noinline, unused, aligned(256))) void Kara128TinyComputeCore(
    uint16_t blkLen, uint16_t srcGap, uint8_t clmR8)
{
    KaraTinyExpandWave1();
    KaraTinyExpandWave2And3();
    KaraTinyClMul16(blkLen, srcGap, clmR8);
    KaraTinyClMulCombine(blkLen, srcGap, clmR8);
    KaraTinyRecombineL2();
    KaraTinyRecombineL1AndL0();
    KaraTinyRed87Part1();
    KaraTinyRed87Part2();
}

#endif // !defined(__DAV_C220_CUBE__)

} // namespace Gf2kKernel

#endif
