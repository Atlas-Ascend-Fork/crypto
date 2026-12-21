/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GF2K_MUL_SQUARE_MUL128_SB8_KARA32_HPP
#define GF2K_MUL_SQUARE_MUL128_SB8_KARA32_HPP

#include "gf2k_mul_square_mul128_sb8_kernel.hpp"

namespace Gf2kKernel {

#if !defined(__DAV_C220_CUBE__)

__aicore__ inline __attribute__((always_inline)) void ExpOa8(uint32_t tO, uint32_t hb, uint32_t e0, uint32_t e1)
{
    const BinaryRepeatParams rdP{1U, 1U, 1U, 16U, 80U, 80U};
    Or<uint16_t, false>(
        BindUb<uint16_t>(tO, 2048U), BindUb<uint16_t>(hb + e0, 10240U), BindUb<uint16_t>(hb + e1, 10240U),
        MASK_PLACEHOLDER, 8U, rdP);
    And<uint16_t, false>(
        BindUb<uint16_t>(tO + 256U, 2048U), BindUb<uint16_t>(hb + e0, 10240U), BindUb<uint16_t>(hb + e1, 10240U),
        MASK_PLACEHOLDER, 8U, rdP);
}

__aicore__ inline __attribute__((always_inline)) void ExpSub8(uint32_t hb, uint32_t ed, uint32_t tO)
{
    const BinaryRepeatParams wrP{1U, 1U, 1U, 80U, 16U, 16U};
    Sub<int16_t, false>(
        BindUb<int16_t>(hb + ed, 10240U), BindUb<int16_t>(tO, 2048U), BindUb<int16_t>(tO + 256U, 2048U),
        MASK_PLACEHOLDER, 8U, wrP);
}

__aicore__ inline __attribute__((always_inline)) void L2ColOa(
    uint32_t cO, uint32_t m0tO, uint32_t m1tO, uint32_t kU0, uint32_t kU1, uint32_t kT)
{
    const BinaryRepeatParams exColRd{1U, 1U, 1U, 8U, 24U, 24U};
    Or<uint16_t, false>(
        BindUb<uint16_t>(m0tO, 896U), BindUb<uint16_t>(kU0 + cO, 2688U), BindUb<uint16_t>(kT + cO, 2688U),
        MASK_PLACEHOLDER, 7U, exColRd);
    And<uint16_t, false>(
        BindUb<uint16_t>(m0tO + 2304U, 896U), BindUb<uint16_t>(kU0 + cO, 2688U), BindUb<uint16_t>(kT + cO, 2688U),
        MASK_PLACEHOLDER, 7U, exColRd);
    Or<uint16_t, false>(
        BindUb<uint16_t>(m1tO, 896U), BindUb<uint16_t>(kU1 + cO, 2688U), BindUb<uint16_t>(kT + cO, 2688U),
        MASK_PLACEHOLDER, 7U, exColRd);
    And<uint16_t, false>(
        BindUb<uint16_t>(m1tO + 2304U, 896U), BindUb<uint16_t>(kU1 + cO, 2688U), BindUb<uint16_t>(kT + cO, 2688U),
        MASK_PLACEHOLDER, 7U, exColRd);
}

__aicore__ inline __attribute__((always_inline)) void Kara32CopyAndStash(
    uint32_t aLo, uint32_t aHi, uint32_t bLo, uint32_t bHi, uint32_t stashMode)
{
    constexpr uint32_t kMB0 = Layout2048::kMB0;
    constexpr uint32_t kMB1 = Layout2048::kMB1;
    constexpr uint32_t kMB2 = Layout2048::kMB2;
    constexpr uint32_t kA = kMB0;
    constexpr uint32_t kB = kMB2 + 256U;

    VCopy1(kA + 0U, aLo + 0U, 8U, 80U, 8U);
    VCopy1(kA + 256U, aHi + 0U, 8U, 80U, 8U);
    VCopy1(kA + 768U, aLo + 2048U, 8U, 80U, 8U);
    VCopy1(kA + 1024U, aHi + 2048U, 8U, 80U, 8U);
    VCopy1(kB + 0U, bLo + 0U, 8U, 80U, 8U);
    VCopy1(kB + 256U, bHi + 0U, 8U, 80U, 8U);
    VCopy1(kB + 768U, bLo + 2048U, 8U, 80U, 8U);
    VCopy1(kB + 1024U, bHi + 2048U, 8U, 80U, 8U);
    PipeBarrier<PIPE_V>();

    if (stashMode == 2U) {
        CopyUbBytesVec(aLo, kMB1, 8192U);
        CopyUbBytesVec(bLo, kMB1 + 8192U, 8192U);
    } else if (stashMode >= 3U && stashMode <= 4U) {
        CopyUbBytesVec(bLo, kMB1, 8192U);
        CopyUbBytesVec(aLo, kMB1 + 8192U, 8192U);
    } else if (stashMode == 1U) {
        CopyUbBytesVec(Layout2048::kB3Hi, kMB0 + 20480U, 4096U);
        CopyUbBytesVec(Layout2048::kA3Lo, kMB0 + 24576U, 4096U);
        CopyUbBytesVec(Layout2048::kA3Hi, kMB2 + 20480U, 4096U);
        CopyUbBytesVec(Layout2048::kB3Lo, kMB2 + 24576U, 4096U);
    }
}

__aicore__ inline __attribute__((always_inline)) void Kara32ExpandWaves(uint32_t stashMode)
{
    constexpr uint32_t kMB1 = Layout2048::kMB1;
    constexpr uint32_t kA = Layout2048::kMB0;
    constexpr uint32_t kB = Layout2048::kMB2 + 256U;
    constexpr uint32_t kExpTmp = kMB1 + 16384U;

    ExpOa8(kExpTmp + 0U, kA, 0U, 256U);
    ExpOa8(kExpTmp + 16384U, kB, 0U, 256U);
    ExpOa8(kExpTmp + 4096U, kA, 768U, 1024U);
    ExpOa8(kExpTmp + 20480U, kB, 768U, 1024U);
    ExpOa8(kExpTmp + 8192U, kA, 0U, 768U);
    ExpOa8(kExpTmp + 24576U, kB, 0U, 768U);
    ExpOa8(kExpTmp + 12288U, kA, 256U, 1024U);
    ExpOa8(kExpTmp + 28672U, kB, 256U, 1024U);
    PipeBarrier<PIPE_V>();

    ExpSub8(kA, 512U, kExpTmp + 0U);
    ExpSub8(kB, 512U, kExpTmp + 16384U);
    ExpSub8(kA, 1280U, kExpTmp + 4096U);
    ExpSub8(kB, 1280U, kExpTmp + 20480U);
    ExpSub8(kA, 1536U, kExpTmp + 8192U);
    ExpSub8(kB, 1536U, kExpTmp + 24576U);
    ExpSub8(kA, 1792U, kExpTmp + 12288U);
    ExpSub8(kB, 1792U, kExpTmp + 28672U);
    PipeBarrier<PIPE_V>();

    if (stashMode == 5U) {
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }
    ExpOa8(kMB1, kA, 1536U, 1792U);
    ExpOa8(kMB1 + 4096U, kB, 1536U, 1792U);
    PipeBarrier<PIPE_V>();
    ExpSub8(kA, 2048U, kMB1);
    ExpSub8(kB, 2048U, kMB1 + 4096U);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void Kara32ExpandAndStash(
    uint32_t aLo, uint32_t aHi, uint32_t bLo, uint32_t bHi, uint32_t stashMode)
{
    Kara32CopyAndStash(aLo, aHi, bLo, bHi, stashMode);
    Kara32ExpandWaves(stashMode);
}

__aicore__ inline __attribute__((always_inline)) void Kara32PostSb8Part1()
{
    constexpr uint32_t kMB0 = Layout2048::kMB0;
    constexpr uint32_t kMB1 = Layout2048::kMB1;
    constexpr uint32_t kMB2 = Layout2048::kMB2;
    constexpr uint32_t kPlB = 2304U;
    constexpr uint8_t kPlBlk = 72U;
    const BinaryRepeatParams rdIn{1U, 1U, 1U, 24U, kPlBlk, kPlBlk};

    for (uint32_t col = 0U; col < 3U; ++col) {
        const uint32_t cO = col * 256U;
        Or<uint16_t, false>(
            BindUb<uint16_t>(kMB0 + cO, 3072U), BindUb<uint16_t>(kMB1 + cO, 9216U),
            BindUb<uint16_t>(kMB1 + 15U * kPlB + cO, 9216U), MASK_PLACEHOLDER, 8U, rdIn);
        And<uint16_t, false>(
            BindUb<uint16_t>(kMB0 + 6400U + cO, 3072U), BindUb<uint16_t>(kMB1 + cO, 9216U),
            BindUb<uint16_t>(kMB1 + 15U * kPlB + cO, 9216U), MASK_PLACEHOLDER, 8U, rdIn);
        Or<uint16_t, false>(
            BindUb<uint16_t>(kMB0 + 12800U + cO, 2688U), BindUb<uint16_t>(kMB1 + 8U * kPlB + cO, 8064U),
            BindUb<uint16_t>(kMB1 + 768U + cO, 8064U), MASK_PLACEHOLDER, 7U, rdIn);
        And<uint16_t, false>(
            BindUb<uint16_t>(kMB0 + 18176U + cO, 2688U), BindUb<uint16_t>(kMB1 + 8U * kPlB + cO, 8064U),
            BindUb<uint16_t>(kMB1 + 768U + cO, 8064U), MASK_PLACEHOLDER, 7U, rdIn);
        Or<uint16_t, false>(
            BindUb<uint16_t>(kMB2 + cO, 2688U), BindUb<uint16_t>(kMB1 + 8U * kPlB + 768U + cO, 8064U),
            BindUb<uint16_t>(kMB1 + 8U * kPlB + 1536U + cO, 8064U), MASK_PLACEHOLDER, 7U, rdIn);
        And<uint16_t, false>(
            BindUb<uint16_t>(kMB2 + 5376U + cO, 2688U), BindUb<uint16_t>(kMB1 + 8U * kPlB + 768U + cO, 8064U),
            BindUb<uint16_t>(kMB1 + 8U * kPlB + 1536U + cO, 8064U), MASK_PLACEHOLDER, 7U, rdIn);
    }
    PipeBarrier<PIPE_V>();

    constexpr uint32_t kU0 = kMB1 + 34816U;
    constexpr uint32_t kU1 = kMB1 + 40960U;
    constexpr uint32_t kT = kMB1 + 46848U;
    SubVec(kU0, kMB0, kMB0 + 6400U, 24U);
    SubVec(kT, kMB0 + 12800U, kMB0 + 18176U, 21U);
    SubVec(kU1, kMB2, kMB2 + 5376U, 21U);
    VCopy1(kMB0 + 24576U, kMB1 + 7U * kPlB + 768U, 1U);
    VCopy1(kMB2 + 24832U, kMB1 + 7U * kPlB + 1024U, 1U);
    VCopy1(kMB0 + 25088U, kMB1 + 7U * kPlB + 1280U, 1U);
    PipeBarrier<PIPE_V>();
}

struct Kara32PostSlots {
    static constexpr uint32_t kPlB = 2304U;
    static constexpr uint8_t kPlBlk = 72U;
    static constexpr uint32_t kU0 = Layout2048::kMB1 + 34816U;
    static constexpr uint32_t kU1 = Layout2048::kMB1 + 40960U;
    static constexpr uint32_t kT = Layout2048::kMB1 + 46848U;
    static constexpr uint32_t kP0Lo = Layout2048::kMB0 + 26368U;
    static constexpr uint32_t kP0Hi = Layout2048::kMB0 + 30720U;
    static constexpr uint32_t kP2Lo = Layout2048::kMB2 + 26368U;
    static constexpr uint32_t kP2Hi = Layout2048::kMB2 + 30720U;
    static constexpr uint32_t kP1LoHi = Layout2048::kMB1 + 34816U;
    static constexpr uint32_t kP1HiLo = Layout2048::kMB1 + 37120U;
};

__aicore__ inline __attribute__((always_inline)) void Kara32PostSb8Cols()
{
    using S = Kara32PostSlots;
    constexpr uint32_t kMB0 = Layout2048::kMB0;
    constexpr uint32_t kMB1 = Layout2048::kMB1;
    constexpr uint32_t kMB2 = Layout2048::kMB2;

    L2ColOa(0U, kMB2, kMB2 + 4608U, S::kU0, S::kU1, S::kT);
    L2ColOa(256U, kMB0, kMB0 + 4608U, S::kU0, S::kU1, S::kT);
    L2ColOa(512U, kMB0 + 9216U, kMB0 + 13824U, S::kU0, S::kU1, S::kT);
    OaVec(kMB2 + 18432U, kMB2 + 18688U, S::kU0 + 7U * 768U, kMB0 + 24576U, 1U);
    OaVec(kMB0 + 18432U, kMB0 + 18688U, S::kU0 + 7U * 768U + 256U, kMB2 + 24832U, 1U);
    OaVec(kMB2 + 18944U, kMB2 + 19200U, S::kU0 + 7U * 768U + 512U, kMB0 + 25088U, 1U);

    VCopy1(S::kP0Lo, kMB1, 8U, 8U, 72U);
    VCopy1(S::kP0Hi + 1792U, kMB1 + 7U * S::kPlB + 768U, 8U, 8U, 72U);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(S::kP0Hi + 3840U, 128U), 0U, MASK_PLACEHOLDER, 1U, 1U, 8U);
    VCopy1(S::kP2Lo, kMB1 + 256U, 8U, 8U, 72U);
    VCopy1(S::kP2Hi + 1792U, kMB1 + 7U * S::kPlB + 1024U, 8U, 8U, 72U);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(S::kP2Hi + 3840U, 128U), 0U, MASK_PLACEHOLDER, 1U, 1U, 8U);
    PipeBarrier<PIPE_V>();

    SubVec(S::kP0Lo + 2048U, kMB2, kMB2 + 2304U, 7U);
    SubVec(S::kP0Hi, kMB2 + 4608U, kMB2 + 6912U, 7U);
    SubVec(S::kP2Lo + 2048U, kMB0, kMB0 + 2304U, 7U);
    SubVec(S::kP2Hi, kMB0 + 4608U, kMB0 + 6912U, 7U);
    SubVec(S::kP1LoHi, kMB0 + 9216U, kMB0 + 11520U, 7U);
    SubVec(S::kP1HiLo, kMB0 + 13824U, kMB0 + 16128U, 7U);
    SubVec(S::kP0Lo + 3840U, kMB2 + 18432U, kMB2 + 18688U, 1U);
    SubVec(S::kP2Lo + 3840U, kMB0 + 18432U, kMB0 + 18688U, 1U);
    SubVec(S::kP1LoHi + 1792U, kMB2 + 18944U, kMB2 + 19200U, 1U);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void Kara32PostSb8Assemble()
{
    using S = Kara32PostSlots;
    constexpr uint32_t kMB0 = Layout2048::kMB0;
    constexpr uint32_t kMB1 = Layout2048::kMB1;
    constexpr uint32_t kMB2 = Layout2048::kMB2;
    const BinaryRepeatParams rdSt72{1U, 1U, 1U, 8U, 8U, S::kPlBlk};

    Or<uint16_t, false>(
        BindUb<uint16_t>(kMB2, 1024U), BindUb<uint16_t>(S::kP0Lo, 1024U), BindUb<uint16_t>(kMB1 + 512U, 9216U),
        MASK_PLACEHOLDER, 8U, rdSt72);
    And<uint16_t, false>(
        BindUb<uint16_t>(kMB2 + 4352U, 1024U), BindUb<uint16_t>(S::kP0Lo, 1024U), BindUb<uint16_t>(kMB1 + 512U, 9216U),
        MASK_PLACEHOLDER, 8U, rdSt72);
    OaVec(kMB2 + 2048U, kMB2 + 6400U, S::kP0Lo + 2048U, S::kP1LoHi, 8U);
    OaVec(kMB0, kMB0 + 4352U, S::kP2Hi, S::kP1HiLo, 7U);
    Or<uint16_t, false>(
        BindUb<uint16_t>(kMB0 + 1792U, 1024U), BindUb<uint16_t>(S::kP2Hi + 1792U, 1024U),
        BindUb<uint16_t>(kMB1 + 7U * S::kPlB + 1280U, 9216U), MASK_PLACEHOLDER, 8U, rdSt72);
    And<uint16_t, false>(
        BindUb<uint16_t>(kMB0 + 6144U, 1024U), BindUb<uint16_t>(S::kP2Hi + 1792U, 1024U),
        BindUb<uint16_t>(kMB1 + 7U * S::kPlB + 1280U, 9216U), MASK_PLACEHOLDER, 8U, rdSt72);
    OaVec(kMB1 + 39168U, kMB1 + 43520U, S::kP2Lo, S::kP0Hi, 16U);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void Kara32PostSb8Part2()
{
    Kara32PostSb8Cols();
    Kara32PostSb8Assemble();
}

__aicore__ inline __attribute__((always_inline)) void Kara32WriteOut(uint32_t outMode)
{
    constexpr uint32_t kMB0 = Layout2048::kMB0;
    constexpr uint32_t kMB1 = Layout2048::kMB1;
    constexpr uint32_t kMB2 = Layout2048::kMB2;
    constexpr uint32_t kP0Lo = kMB0 + 26368U;
    constexpr uint32_t kP2Hi = kMB2 + 30720U;

    if (outMode != 1U) {
        const uint32_t loPad = (outMode == 3U) ? 256U : 0U;
        const uint32_t hiPad = (outMode == 2U || outMode == 3U) ? 256U : 0U;
        SubVec(kMB1 + 17408U, kMB2, kMB2 + 4352U, 16U);
        SubVec(kMB1 + 21504U, kMB0, kMB0 + 4352U, 15U);
        Duplicate<uint16_t, false>(BindUb<uint16_t>(kMB1 + 25344U, 128U), 0U, MASK_PLACEHOLDER, 1U, 1U, 8U);
        SubVec(kMB0 + 17664U, kMB1 + 39168U, kMB1 + 43520U, 16U);
        PipeBarrier<PIPE_V>();

        OaVec(kMB2, kMB2 + 4352U, kMB1 + 17408U, kMB0 + 17664U, 16U);
        OaVec(kMB2 + 8704U, kMB2 + 13056U, kMB1 + 21504U, kMB0 + 17664U, 16U);
        CopyUbBytesVec(kMB1 + loPad, kP0Lo, 4096U);
        CopyUbBytesVec(kMB1 + 12288U + loPad + hiPad, kP2Hi, 4096U);
        PipeBarrier<PIPE_V>();

        SubVec(kMB1 + 4096U + loPad, kMB2, kMB2 + 4352U, 16U);
        SubVec(kMB1 + 8192U + loPad + hiPad, kMB2 + 8704U, kMB2 + 13056U, 16U);
        PipeBarrier<PIPE_V>();
    } else {
        SubVec(kMB0 + 8704U, kMB2, kMB2 + 4352U, 16U);
        SubVec(kMB1 + 8704U, kMB0, kMB0 + 4352U, 15U);
        Duplicate<uint16_t, false>(BindUb<uint16_t>(kMB1 + 12544U, 128U), 0U, MASK_PLACEHOLDER, 1U, 1U, 8U);
        SubVec(kMB2 + 13056U, kMB1 + 39168U, kMB1 + 43520U, 16U);
        CopyUbBytesVec(kMB1 + 16384U, kP0Lo, 4096U);
        CopyUbBytesVec(kMB1 + 20480U, kP2Hi, 4096U);
        PipeBarrier<PIPE_V>();

        OaVec(kMB1, kMB1 + 4352U, kMB0 + 8704U, kMB2 + 13056U, 16U);
        OaVec(kMB0, kMB0 + 4352U, kMB1 + 8704U, kMB2 + 13056U, 16U);
        CopyUbBytesVec(kMB0 + 20480U, kMB1 + 16384U, 4096U);
        CopyUbBytesVec(kMB2 + 24576U, kMB1 + 20480U, 4096U);
        PipeBarrier<PIPE_V>();

        SubVec(kMB0 + 24576U, kMB1, kMB1 + 4352U, 16U);
        SubVec(kMB2 + 20480U, kMB0, kMB0 + 4352U, 16U);
        PipeBarrier<PIPE_V>();
    }
}

static __aicore__ __attribute__((noinline, unused)) void Kara32Sb8(
    uint32_t aLo, uint32_t aHi, uint32_t bLo, uint32_t bHi, uint32_t outMode, uint32_t stashMode)
{
    SetFullMaskNorm();
    Kara32ExpandAndStash(aLo, aHi, bLo, bHi, stashMode);
    Sb8Kernel9r();
    Kara32PostSb8Part1();
    Kara32PostSb8Part2();
    Kara32WriteOut(outMode);
}

#endif // !defined(__DAV_C220_CUBE__)

} // namespace Gf2kKernel

#endif
