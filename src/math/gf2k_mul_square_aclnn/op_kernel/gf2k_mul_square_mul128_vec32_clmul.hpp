/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GF2K_MUL_SQUARE_MUL128_VEC32_CLMUL_HPP
#define GF2K_MUL_SQUARE_MUL128_VEC32_CLMUL_HPP

#include "gf2k_mul_square_mul128_tiny.hpp"

namespace Gf2kKernel {

#if !defined(__DAV_C220_CUBE__)

struct LayoutVec32 {
    static constexpr uint32_t kMB0 = 0U;
    static constexpr uint32_t kMB1 = 65536U;
    static constexpr uint32_t kMB2 = 131072U;
    static constexpr uint32_t kMaxTile = 192U;
    static constexpr uint32_t kStepO = 6912U;
    static constexpr uint32_t kStepE = 7168U;

    static constexpr uint32_t kBHi = kMB0 + 41472U;
    static constexpr uint32_t kBMid = kMB0 + 48384U;
    static constexpr uint32_t kRawB = kMB0 + 57856U;
    static constexpr uint32_t kRawA = kMB0 + 60928U;
    static constexpr uint32_t kMasks0 = kMB0 + 64000U;
    static constexpr uint32_t kMasks1 = kMB1 + 63488U;

    static constexpr uint32_t kALo = kMB2 + 21504U;
    static constexpr uint32_t kAHi = kMB2 + 28416U;
    static constexpr uint32_t kAMid = kMB2 + 35328U;
    static constexpr uint32_t kOutC = kMB2 + 60928U;
    static constexpr uint32_t kMasks2 = kMB2 + 64000U;
    static constexpr uint32_t kLOff = kMB0 + 30720U;
    static constexpr uint32_t kHOff = kMB2 + 30976U;

    static_assert(6U * kStepO == 41472U && kBMid + kStepO <= kRawB && kMasks0 + 1536U == kMB1, "Vec32 MB0");
    static_assert(9U * kStepO <= 63488U && kMasks1 + 2048U == kMB2, "Vec32 MB1");
    static_assert(
        256U + 2U * kStepE + kStepO == 21504U && kAMid + kStepO <= kOutC && kMasks2 + 1536U == 196608U, "MB2");
};

__aicore__ inline __attribute__((always_inline)) void And0rr27Even(
    uint32_t dstOff, uint32_t srcOff, uint32_t maskBase512)
{
    const BinaryRepeatParams b2{1U, 1U, 1U, 16U, 16U, 0U};
    const uint32_t mEven = maskBase512 + (((srcOff & 256U) == 0U) ? 256U : 0U);
    And<uint16_t, false>(
        BindUb<uint16_t>(dstOff, 3456U), BindUb<uint16_t>(srcOff, 3456U), BindUb<uint16_t>(mEven, 128U),
        MASK_PLACEHOLDER, 14U, b2);
}

__aicore__ inline __attribute__((always_inline)) void And0rr27Odd(
    uint32_t dstOff, uint32_t srcOff, uint32_t maskBase512)
{
    const BinaryRepeatParams b2{1U, 1U, 1U, 16U, 16U, 0U};
    const uint32_t mOdd = maskBase512 + (((srcOff & 256U) == 0U) ? 0U : 256U);
    And<uint16_t, false>(
        BindUb<uint16_t>(dstOff + 256U, 3200U), BindUb<uint16_t>(srcOff + 256U, 3200U), BindUb<uint16_t>(mOdd, 128U),
        MASK_PLACEHOLDER, 13U, b2);
}

__aicore__ inline __attribute__((always_inline)) void Vec32R3ExpandWave1()
{
    using L = LayoutVec32;
    constexpr uint32_t kMB0 = L::kMB0;
    constexpr uint32_t kMB1 = L::kMB1;
    constexpr uint32_t kALo = L::kALo;
    constexpr uint32_t kAHi = L::kAHi;

    OaVec(kMB0 + 0U, kMB0 + 768U, kALo + 0U, kALo + 768U, 3U);
    OaVec(kMB0 + 1536U, kMB0 + 2304U, kALo + 2304U, kALo + 3072U, 3U);
    OaVec(kMB0 + 3072U, kMB0 + 4864U, kALo + 0U, kALo + 2304U, 6U);
    OaVec(kMB0 + 6656U, kMB0 + 7424U, kAHi + 0U, kAHi + 768U, 3U);
    OaVec(kMB0 + 8192U, kMB0 + 8960U, kAHi + 2304U, kAHi + 3072U, 3U);
    OaVec(kMB0 + 9728U, kMB0 + 11520U, kAHi + 0U, kAHi + 2304U, 6U);
    OaVec(kMB0 + 13312U, kMB0 + 14080U, kMB1 + 0U, kMB1 + 768U, 3U);
    OaVec(kMB0 + 14848U, kMB0 + 15616U, kMB1 + 2304U, kMB1 + 3072U, 3U);
    OaVec(kMB0 + 16384U, kMB0 + 18176U, kMB1 + 0U, kMB1 + 2304U, 6U);
    OaVec(kMB0 + 19968U, kMB0 + 20736U, kMB1 + 6912U, kMB1 + 7680U, 3U);
    OaVec(kMB0 + 21504U, kMB0 + 22272U, kMB1 + 9216U, kMB1 + 9984U, 3U);
    OaVec(kMB0 + 23040U, kMB0 + 24832U, kMB1 + 6912U, kMB1 + 9216U, 6U);
    PipeBarrier<PIPE_V>();

    SubVec(kALo + 1536U, kMB0 + 0U, kMB0 + 768U, 3U);
    SubVec(kALo + 3840U, kMB0 + 1536U, kMB0 + 2304U, 3U);
    SubVec(kALo + 4608U, kMB0 + 3072U, kMB0 + 4864U, 6U);
    SubVec(kAHi + 1536U, kMB0 + 6656U, kMB0 + 7424U, 3U);
    SubVec(kAHi + 3840U, kMB0 + 8192U, kMB0 + 8960U, 3U);
    SubVec(kAHi + 4608U, kMB0 + 9728U, kMB0 + 11520U, 6U);
    SubVec(kMB1 + 1536U, kMB0 + 13312U, kMB0 + 14080U, 3U);
    SubVec(kMB1 + 3840U, kMB0 + 14848U, kMB0 + 15616U, 3U);
    SubVec(kMB1 + 4608U, kMB0 + 16384U, kMB0 + 18176U, 6U);
    SubVec(kMB1 + 8448U, kMB0 + 19968U, kMB0 + 20736U, 3U);
    SubVec(kMB1 + 10752U, kMB0 + 21504U, kMB0 + 22272U, 3U);
    SubVec(kMB1 + 11520U, kMB0 + 23040U, kMB0 + 24832U, 6U);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void Vec32R3ExpandWave2And3()
{
    using L = LayoutVec32;
    constexpr uint32_t kMB0 = L::kMB0;
    constexpr uint32_t kMB1 = L::kMB1;
    constexpr uint32_t kALo = L::kALo;
    constexpr uint32_t kAHi = L::kAHi;

    OaVec(kMB0 + 0U, kMB0 + 768U, kALo + 1536U, kALo + 3840U, 3U);
    OaVec(kMB0 + 1536U, kMB0 + 2304U, kAHi + 1536U, kAHi + 3840U, 3U);
    OaVec(kMB0 + 3072U, kMB0 + 3840U, kMB1 + 1536U, kMB1 + 3840U, 3U);
    OaVec(kMB0 + 4608U, kMB0 + 5376U, kMB1 + 8448U, kMB1 + 10752U, 3U);
    PipeBarrier<PIPE_V>();

    SubVec(kALo + 6144U, kMB0 + 0U, kMB0 + 768U, 3U);
    SubVec(kAHi + 6144U, kMB0 + 1536U, kMB0 + 2304U, 3U);
    SubVec(kMB1 + 6144U, kMB0 + 3072U, kMB0 + 3840U, 3U);
    SubVec(kMB1 + 13056U, kMB0 + 4608U, kMB0 + 5376U, 3U);
    PipeBarrier<PIPE_V>();

    OaVec(kMB0, kMB0 + 6912U, kALo, kAHi, 27U);
    OaVec(L::kMB2, L::kMB2 + 6912U, kMB1, kMB1 + 6912U, 27U);
    CopyUbBytesDc(L::kBHi, kMB1 + 6912U, 6912U);
    PipeBarrier<PIPE_V>();
    SubVec(L::kAMid, kMB0, kMB0 + 6912U, 27U);
    SubVec(L::kBMid, L::kMB2, L::kMB2 + 6912U, 27U);
    PipeBarrier<PIPE_V>();
}

static __aicore__ __attribute__((noinline, unused, aligned(256))) void Vec32R3Expand()
{
    Vec32R3ExpandWave1();
    Vec32R3ExpandWave2And3();
}

__aicore__ inline __attribute__((always_inline)) void Vec32R3ClMul27Part1(
    uint32_t srcAOff, uint32_t srcBOff, uint32_t maskBOff)
{
    using L = LayoutVec32;
    constexpr uint32_t kA0 = L::kMB0;
    constexpr uint32_t kA1 = L::kMB0 + L::kStepE;
    constexpr uint32_t kA2 = L::kMB0 + 2U * L::kStepE;
    constexpr uint32_t kB0 = L::kMB2 + 256U;
    constexpr uint32_t kB1 = L::kMB2 + 256U + L::kStepE;
    constexpr uint32_t kB2 = L::kMB2 + 256U + 2U * L::kStepE;

    And0rr27Even(kA0, srcAOff, L::kMasks1);
    And0rr27Even(kB0, srcBOff, maskBOff);
    And0rr27Even(kA1, srcAOff, L::kMasks1 + 512U);
    And0rr27Even(kB1, srcBOff, maskBOff + 512U);
    And0rr27Even(kA2, srcAOff, L::kMasks1 + 1024U);
    And0rr27Even(kB2, srcBOff, maskBOff + 1024U);
    PipeBarrier<PIPE_V>();
    And0rr27Odd(kA0, srcAOff, L::kMasks1);
    And0rr27Odd(kB0, srcBOff, maskBOff);
    And0rr27Odd(kA1, srcAOff, L::kMasks1 + 512U);
    And0rr27Odd(kB1, srcBOff, maskBOff + 512U);
    And0rr27Odd(kA2, srcAOff, L::kMasks1 + 1024U);
    And0rr27Odd(kB2, srcBOff, maskBOff + 1024U);
    PipeBarrier<PIPE_V>();

    MulI32Contig(L::kMB1 + 0U * L::kStepO, kA0, kB0, 27U);
    MulI32Contig(L::kMB1 + 1U * L::kStepO, kA1, kB2, 27U);
    MulI32Contig(L::kMB1 + 2U * L::kStepO, kA2, kB1, 27U);
    MulI32Contig(L::kMB1 + 3U * L::kStepO, kA0, kB1, 27U);
    MulI32Contig(L::kMB1 + 4U * L::kStepO, kA1, kB0, 27U);
    MulI32Contig(L::kMB1 + 5U * L::kStepO, kA2, kB2, 27U);
    MulI32Contig(L::kMB1 + 6U * L::kStepO, kA0, kB2, 27U);
    MulI32Contig(L::kMB1 + 7U * L::kStepO, kA2, kB0, 27U);
    MulI32Contig(L::kMB1 + 8U * L::kStepO, kA1, kB1, 27U);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void Vec32R3ClMul27Part2(uint32_t dstPOff)
{
    using L = LayoutVec32;
    And0rr27Even(L::kMB0 + 0U * L::kStepO, L::kMB1 + 0U * L::kStepO, L::kMasks2);
    And0rr27Even(L::kMB0 + 1U * L::kStepO, L::kMB1 + 1U * L::kStepO, L::kMasks2);
    And0rr27Even(L::kMB0 + 2U * L::kStepO, L::kMB1 + 3U * L::kStepO, L::kMasks2 + 512U);
    And0rr27Even(L::kMB0 + 3U * L::kStepO, L::kMB1 + 4U * L::kStepO, L::kMasks2 + 512U);
    And0rr27Even(L::kMB0 + 4U * L::kStepO, L::kMB1 + 6U * L::kStepO, L::kMasks2 + 1024U);
    And0rr27Even(L::kMB0 + 5U * L::kStepO, L::kMB1 + 7U * L::kStepO, L::kMasks2 + 1024U);
    PipeBarrier<PIPE_V>();
    And0rr27Odd(L::kMB0 + 0U * L::kStepO, L::kMB1 + 0U * L::kStepO, L::kMasks2);
    And0rr27Odd(L::kMB0 + 1U * L::kStepO, L::kMB1 + 1U * L::kStepO, L::kMasks2);
    And0rr27Odd(L::kMB0 + 2U * L::kStepO, L::kMB1 + 3U * L::kStepO, L::kMasks2 + 512U);
    And0rr27Odd(L::kMB0 + 3U * L::kStepO, L::kMB1 + 4U * L::kStepO, L::kMasks2 + 512U);
    And0rr27Odd(L::kMB0 + 4U * L::kStepO, L::kMB1 + 6U * L::kStepO, L::kMasks2 + 1024U);
    And0rr27Odd(L::kMB0 + 5U * L::kStepO, L::kMB1 + 7U * L::kStepO, L::kMasks2 + 1024U);
    PipeBarrier<PIPE_V>();

    AddI32Contig(L::kMB2 + 256U, L::kMB0 + 0U * L::kStepO, L::kMB0 + 1U * L::kStepO, 27U);
    AddI32Contig(L::kMB2 + L::kStepE, L::kMB0 + 2U * L::kStepO, L::kMB0 + 3U * L::kStepO, 27U);
    AddI32Contig(L::kMB2 + 2U * L::kStepE + 256U, L::kMB0 + 4U * L::kStepO, L::kMB0 + 5U * L::kStepO, 27U);
    PipeBarrier<PIPE_V>();

    AddI32Contig(L::kMB0 + 0U * L::kStepO, L::kMB2 + 256U, L::kMB1 + 2U * L::kStepO, 27U);
    AddI32Contig(L::kMB0 + 1U * L::kStepO, L::kMB2 + L::kStepE, L::kMB1 + 5U * L::kStepO, 27U);
    AddI32Contig(L::kMB0 + 2U * L::kStepO, L::kMB2 + 2U * L::kStepE + 256U, L::kMB1 + 8U * L::kStepO, 27U);
    PipeBarrier<PIPE_V>();

    And0rr27Even(L::kMB1 + 0U * L::kStepO, L::kMB0 + 0U * L::kStepO, L::kMasks2);
    And0rr27Even(L::kMB1 + 1U * L::kStepO, L::kMB0 + 1U * L::kStepO, L::kMasks2 + 512U);
    And0rr27Even(L::kMB1 + 2U * L::kStepO, L::kMB0 + 2U * L::kStepO, L::kMasks2 + 1024U);
    PipeBarrier<PIPE_V>();
    And0rr27Odd(L::kMB1 + 0U * L::kStepO, L::kMB0 + 0U * L::kStepO, L::kMasks2);
    And0rr27Odd(L::kMB1 + 1U * L::kStepO, L::kMB0 + 1U * L::kStepO, L::kMasks2 + 512U);
    And0rr27Odd(L::kMB1 + 2U * L::kStepO, L::kMB0 + 2U * L::kStepO, L::kMasks2 + 1024U);
    PipeBarrier<PIPE_V>();

    AddI32Contig(L::kMB0 + 256U, L::kMB1 + 0U * L::kStepO, L::kMB1 + 1U * L::kStepO, 27U);
    PipeBarrier<PIPE_V>();
    AddI32Contig(dstPOff, L::kMB0 + 256U, L::kMB1 + 2U * L::kStepO, 27U);
    PipeBarrier<PIPE_V>();
}

static __aicore__ __attribute__((noinline, unused)) void Vec32R3ClMul27(
    uint32_t srcAOff, uint32_t srcBOff, uint32_t maskBOff, uint32_t dstPOff)
{
    Vec32R3ClMul27Part1(srcAOff, srcBOff, maskBOff);
    Vec32R3ClMul27Part2(dstPOff);
}

#endif // !defined(__DAV_C220_CUBE__)

} // namespace Gf2kKernel

#endif
