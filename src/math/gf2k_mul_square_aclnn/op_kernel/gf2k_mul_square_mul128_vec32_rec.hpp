/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GF2K_MUL_SQUARE_MUL128_VEC32_REC_HPP
#define GF2K_MUL_SQUARE_MUL128_VEC32_REC_HPP

#include "gf2k_mul_square_mul128_vec32_clmul.hpp"

namespace Gf2kKernel {

#if !defined(__DAV_C220_CUBE__)

__aicore__ inline __attribute__((always_inline)) void Vec32R3RecL2()
{
    using L = LayoutVec32;
    const UnaryRepeatParams u1{1U, 1U, 8U, 8U};

    OaVec(L::kMB0, L::kMB0 + 6912U, L::kALo, L::kAHi, 27U);
    PipeBarrier<PIPE_V>();
    SubVec(L::kMB1 + 256U, L::kMB0, L::kMB0 + 6912U, 27U);
    PipeBarrier<PIPE_V>();
    OaVec(L::kMB0, L::kMB0 + 6912U, L::kMB1 + 256U, L::kAMid, 27U);
    PipeBarrier<PIPE_V>();
    SubVec(L::kMB1 + 256U, L::kMB0, L::kMB0 + 6912U, 27U);
    PipeBarrier<PIPE_V>();

    ShiftLeft<uint32_t, false>(
        BindUb<uint32_t>(L::kMB0 + 256U, 1728U), BindUb<uint32_t>(L::kMB1 + 256U, 1728U), 16U, MASK_PLACEHOLDER, 27U,
        u1);
    ShiftRight<uint32_t, false>(
        BindUb<uint32_t>(L::kMB0 + 7168U, 1728U), BindUb<uint32_t>(L::kMB1 + 256U, 1728U), 16U, MASK_PLACEHOLDER, 27U,
        u1);
    PipeBarrier<PIPE_V>();

    OaVec(L::kMB1, L::kMB1 + 6912U, L::kALo, L::kMB0 + 256U, 27U);
    OaVec(L::kMB1 + 13824U, L::kMB1 + 20736U, L::kAHi, L::kMB0 + 7168U, 27U);
    PipeBarrier<PIPE_V>();

    SubVec(L::kMB2, L::kMB1, L::kMB1 + 6912U, 9U);
    SubVec(L::kMB0 + 3072U, L::kMB1 + 13824U, L::kMB1 + 20736U, 9U);
    SubVec(L::kMB2 + 2304U, L::kMB1 + 2304U, L::kMB1 + 9216U, 9U);
    SubVec(L::kMB0 + 5376U, L::kMB1 + 16128U, L::kMB1 + 23040U, 9U);
    SubVec(L::kMB0 + 768U, L::kMB1 + 4608U, L::kMB1 + 11520U, 9U);
    SubVec(L::kMB2 + 4608U, L::kMB1 + 18432U, L::kMB1 + 25344U, 9U);

    SubVec(L::kLOff, L::kMB1, L::kMB1 + 6912U, 3U);
    SubVec(L::kMB2 + 28416U, L::kMB1 + 768U, L::kMB1 + 7680U, 3U);
    SubVec(L::kMB2 + 24832U, L::kMB1 + 1536U, L::kMB1 + 8448U, 3U);
    SubVec(L::kMB0 + 36608U, L::kMB1 + 16128U, L::kMB1 + 23040U, 3U);
    SubVec(L::kMB0 + 34816U, L::kMB1 + 16896U, L::kMB1 + 23808U, 3U);
    SubVec(L::kMB2 + 27392U, L::kMB1 + 17664U, L::kMB1 + 24576U, 3U);
    SubVec(L::kHOff + 2304U, L::kMB1 + 16896U, L::kMB1 + 23808U, 3U);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void Vec32R3RecL1AndL0()
{
    using L = LayoutVec32;
    OaVec(L::kMB1, L::kMB1 + 2304U, L::kMB2, L::kMB0 + 768U, 9U);
    OaVec(L::kMB1 + 4608U, L::kMB1 + 6912U, L::kMB0 + 5376U, L::kMB2 + 4608U, 9U);
    OaVec(L::kMB1 + 9216U, L::kMB1 + 11520U, L::kMB2 + 2304U, L::kMB0 + 3072U, 9U);
    PipeBarrier<PIPE_V>();
    SubVec(L::kMB2 + 6912U, L::kMB1, L::kMB1 + 2304U, 9U);
    SubVec(L::kMB2 + 9472U, L::kMB1 + 4608U, L::kMB1 + 6912U, 9U);
    SubVec(L::kMB0 + 7680U, L::kMB1 + 9216U, L::kMB1 + 11520U, 9U);
    PipeBarrier<PIPE_V>();
    OaVec(L::kMB1 + 9216U, L::kMB1 + 11520U, L::kMB2 + 6912U, L::kMB0 + 7680U, 9U);
    OaVec(L::kMB1 + 4608U, L::kMB1 + 6912U, L::kMB2 + 9472U, L::kMB0 + 7680U, 9U);
    PipeBarrier<PIPE_V>();

    SubVec(L::kLOff + 768U, L::kMB1 + 9216U, L::kMB1 + 11520U, 3U);
    SubVec(L::kMB2 + 29184U, L::kMB1 + 9984U, L::kMB1 + 12288U, 3U);
    SubVec(L::kMB2 + 25600U, L::kMB1 + 10752U, L::kMB1 + 13056U, 3U);
    SubVec(L::kMB0 + 35840U, L::kMB1 + 4608U, L::kMB1 + 6912U, 3U);
    SubVec(L::kMB0 + 34048U, L::kMB1 + 5376U, L::kMB1 + 7680U, 3U);
    SubVec(L::kMB2 + 26624U, L::kMB1 + 6144U, L::kMB1 + 8448U, 3U);
    SubVec(L::kHOff + 1536U, L::kMB1 + 5376U, L::kMB1 + 7680U, 3U);
    PipeBarrier<PIPE_V>();

    OaVec(L::kMB1, L::kMB1 + 1792U, L::kLOff, L::kMB2 + 24832U, 6U);
    OaVec(L::kMB1 + 3584U, L::kMB1 + 5376U, L::kMB0 + 34048U, L::kMB2 + 26624U, 6U);
    OaVec(L::kMB1 + 7168U, L::kMB1 + 8960U, L::kMB2 + 28416U, L::kMB0 + 35840U, 6U);
    PipeBarrier<PIPE_V>();
    SubVec(L::kMB2, L::kMB1, L::kMB1 + 1792U, 6U);
    SubVec(L::kMB2 + 2048U, L::kMB1 + 3584U, L::kMB1 + 5376U, 6U);
    SubVec(L::kMB0 + 256U, L::kMB1 + 7168U, L::kMB1 + 8960U, 6U);
    PipeBarrier<PIPE_V>();
    OaVec(L::kMB1 + 7168U, L::kMB1 + 8960U, L::kMB2, L::kMB0 + 256U, 6U);
    OaVec(L::kMB1 + 3584U, L::kMB1 + 5376U, L::kMB2 + 2048U, L::kMB0 + 256U, 6U);
    PipeBarrier<PIPE_V>();
    SubVec(L::kLOff + 1536U, L::kMB1 + 7168U, L::kMB1 + 8960U, 6U);
    SubVec(L::kHOff, L::kMB1 + 3584U, L::kMB1 + 5376U, 6U);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void Vec32R3Red87Shifts()
{
    using L = LayoutVec32;
    const UnaryRepeatParams u1{1U, 1U, 8U, 8U};

    ShiftRight<uint32_t, false>(
        BindUb<uint32_t>(L::kMB1, 768U), BindUb<uint32_t>(L::kHOff, 768U), 31U, MASK_PLACEHOLDER, 12U, u1);
    ShiftRight<uint32_t, false>(
        BindUb<uint32_t>(L::kMB1 + 3328U, 576U), BindUb<uint32_t>(L::kHOff, 576U), 30U, MASK_PLACEHOLDER, 9U, u1);
    ShiftRight<uint32_t, false>(
        BindUb<uint32_t>(L::kMB1 + 6656U, 768U), BindUb<uint32_t>(L::kHOff, 768U), 25U, MASK_PLACEHOLDER, 12U, u1);
    ShiftLeft<uint32_t, false>(
        BindUb<uint32_t>(L::kMB1 + 9984U, 768U), BindUb<uint32_t>(L::kHOff, 768U), 1U, MASK_PLACEHOLDER, 12U, u1);
    ShiftLeft<uint32_t, false>(
        BindUb<uint32_t>(L::kMB1 + 13312U, 768U), BindUb<uint32_t>(L::kHOff, 768U), 2U, MASK_PLACEHOLDER, 12U, u1);
    ShiftLeft<uint32_t, false>(
        BindUb<uint32_t>(L::kMB1 + 16640U, 768U), BindUb<uint32_t>(L::kHOff, 768U), 7U, MASK_PLACEHOLDER, 12U, u1);
    OaVec(L::kMB1 + 19968U, L::kMB1 + 23296U, L::kLOff, L::kHOff, 12U);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void Vec32R3Red87Part1()
{
    using L = LayoutVec32;
    const UnaryRepeatParams u1{1U, 1U, 8U, 8U};

    Vec32R3Red87Shifts();
    SubVec(L::kMB0, L::kMB1 + 19968U, L::kMB1 + 23296U, 12U);
    OaVec(L::kMB0 + 3328U, L::kMB0 + 6656U, L::kMB1, L::kMB1 + 3328U, 9U);
    OaVec(L::kMB0 + 9984U, L::kMB0 + 13312U, L::kMB1 + 9984U, L::kMB1 + 13312U, 12U);
    Muls<int16_t, false>(
        BindUb<int16_t>(L::kMB0 + 16640U, 384U), BindUb<int16_t>(L::kMB1 + 2304U, 384U), 393, MASK_PLACEHOLDER, 3U, u1);
    Muls<int16_t, false>(
        BindUb<int16_t>(L::kMB0 + 17408U, 384U), BindUb<int16_t>(L::kMB1 + 8960U, 384U), 129, MASK_PLACEHOLDER, 3U, u1);
    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(L::kMB0 + 18176U, 384U), BindUb<uint16_t>(L::kMB1 + 8960U, 384U), 1U, MASK_PLACEHOLDER, 3U,
        u1);
    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(L::kMB0 + 18944U, 384U), BindUb<uint16_t>(L::kMB1 + 8960U, 384U), 2U, MASK_PLACEHOLDER, 3U,
        u1);
    ShiftRight<uint32_t, false>(
        BindUb<uint32_t>(L::kMB0 + 19712U, 192U), BindUb<uint32_t>(L::kMB1 + 12288U, 192U), 31U, MASK_PLACEHOLDER, 3U,
        u1);
    PipeBarrier<PIPE_V>();

    SubVec(L::kMB2 + 256U, L::kMB0 + 3328U, L::kMB0 + 6656U, 9U);
    SubVec(L::kMB2 + 3584U, L::kMB0 + 9984U, L::kMB0 + 13312U, 12U);
    Muls<int16_t, false>(
        BindUb<int16_t>(L::kMB2 + 2816U, 384U), BindUb<int16_t>(L::kMB0 + 19712U, 384U), 135, MASK_PLACEHOLDER, 3U, u1);
    OaVec(L::kMB2 + 6912U, L::kMB2 + 10240U, L::kMB0, L::kMB1 + 16640U, 12U);
    OaVec(L::kMB2 + 13568U, L::kMB2 + 14336U, L::kMB0 + 16640U, L::kMB0 + 17408U, 3U);
    OaVec(L::kMB2 + 15104U, L::kMB2 + 15872U, L::kMB0 + 18176U, L::kMB0 + 18944U, 3U);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void Vec32R3Red87Part2()
{
    using L = LayoutVec32;
    constexpr uint32_t kMB0 = L::kMB0;
    constexpr uint32_t kMB1 = L::kMB1;
    constexpr uint32_t kMB2 = L::kMB2;
    const UnaryRepeatParams u1{1U, 1U, 8U, 8U};

    SubVec(kMB0 + 256U, kMB2 + 6912U, kMB2 + 10240U, 12U);
    SubVec(kMB0 + 3584U, kMB2 + 13568U, kMB2 + 14336U, 3U);
    SubVec(kMB0 + 4352U, kMB2 + 15104U, kMB2 + 15872U, 3U);
    OaVec(kMB0 + 5120U, kMB0 + 7424U, kMB2 + 256U, kMB1 + 6656U, 9U);
    OaVec(kMB0 + 13312U, kMB0 + 14080U, kMB2 + 3584U, kMB2 + 2816U, 3U);
    ShiftRight<uint32_t, false>(
        BindUb<uint32_t>(kMB0 + 14848U, 192U), BindUb<uint32_t>(kMB2 + 3584U, 192U), 16U, MASK_PLACEHOLDER, 3U, u1);
    PipeBarrier<PIPE_V>();

    SubVec(kMB1, kMB0 + 5120U, kMB0 + 7424U, 9U);
    SubVec(kMB1 + 2560U, kMB0 + 13312U, kMB0 + 14080U, 3U);
    OaVec(kMB1 + 3328U, kMB1 + 5632U, kMB0 + 1024U, kMB2 + 4352U, 9U);
    OaVec(kMB1 + 7936U, kMB1 + 8704U, kMB0 + 256U, kMB0 + 3584U, 3U);
    ShiftRight<uint32_t, false>(
        BindUb<uint32_t>(kMB1 + 9472U, 192U), BindUb<uint32_t>(kMB0 + 256U, 192U), 16U, MASK_PLACEHOLDER, 3U, u1);
    PipeBarrier<PIPE_V>();

    SubVec(kMB2 + 3328U, kMB1 + 3328U, kMB1 + 5632U, 9U);
    SubVec(kMB2 + 5632U, kMB1 + 7936U, kMB1 + 8704U, 3U);
    OaVec(kMB2 + 6400U, kMB2 + 7168U, kMB0 + 4352U, kMB1 + 2560U, 3U);
    OaVec(kMB2 + 7936U, kMB2 + 8704U, kMB1 + 9472U, kMB0 + 14848U, 3U);
    PipeBarrier<PIPE_V>();

    SubVec(kMB0 + 256U, kMB2 + 6400U, kMB2 + 7168U, 3U);
    SubVec(kMB0 + 9216U, kMB2 + 7936U, kMB2 + 8704U, 3U);
    ShiftRight<uint32_t, false>(
        BindUb<uint32_t>(kMB0 + 9984U, 576U), BindUb<uint32_t>(kMB2 + 3328U, 576U), 16U, MASK_PLACEHOLDER, 9U, u1);
    OaVec(kMB0 + 1024U, kMB0 + 3328U, kMB2 + 3328U, kMB1, 9U);
    PipeBarrier<PIPE_V>();

    OaVec(kMB1, kMB1 + 768U, kMB2 + 5632U, kMB0 + 256U, 3U);
    PipeBarrier<PIPE_V>();
    SubVec(kMB2, kMB1, kMB1 + 768U, 3U);
    SubVec(kMB2 + 768U, kMB0 + 1024U, kMB0 + 3328U, 9U);
    PipeBarrier<PIPE_V>();
}

static __aicore__ __attribute__((noinline, unused)) void Vec32R3RecAndRed87()
{
    Vec32R3RecL2();
    Vec32R3RecL1AndL0();
    Vec32R3Red87Part1();
    Vec32R3Red87Part2();
}

__aicore__ inline __attribute__((always_inline)) void Vec32InitMasks()
{
    using L = LayoutVec32;
    SetFullMaskU16();
    Duplicate<uint32_t, false>(BindUb<uint32_t>(L::kMasks0 + 0U, 128U), 0x00009249U, 64ULL, 2U, 1U, 8U);
    Duplicate<uint32_t, false>(BindUb<uint32_t>(L::kMasks0 + 512U, 128U), 0x00002492U, 64ULL, 2U, 1U, 8U);
    Duplicate<uint32_t, false>(BindUb<uint32_t>(L::kMasks0 + 1024U, 128U), 0x00004924U, 64ULL, 2U, 1U, 8U);
    InitClMul16MaskPair(L::kMasks1, L::kMasks2);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(L::kMB0, 1536U), static_cast<uint16_t>(0U), 128ULL, 12U, 1U, 8U);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void Vec32UnpackIn(uint64_t ubBase)
{
    using L = LayoutVec32;
    uint64_t lSrc[16];
    uint64_t lDst[16];
    const uint64_t zeroB = ubBase + L::kMB0;
    const TransDataTo5HDParams tdIn{false, false, 12U, 1U, 8U};
    for (uint32_t op = 0U; op < 2U; ++op) {
        const uint64_t rawB = ubBase + ((op == 0U) ? L::kRawA : L::kRawB);
        const uint64_t dstB = ubBase + ((op == 0U) ? L::kALo : L::kMB1);
        for (uint32_t i = 0U; i < 8U; ++i) {
            lSrc[2U * i] = rawB + i * 32U;
            lSrc[2U * i + 1U] = zeroB;
            const uint32_t lOff = (((i & 1U) ? 9U : 0U) + ((i & 2U) ? 3U : 0U) + ((i & 4U) ? 1U : 0U)) * 768U;
            lDst[i] = dstB + lOff;
            lDst[8U + i] = dstB + lOff + 384U;
        }
        TransDataTo5HD<uint16_t>(lDst, lSrc, tdIn);
    }
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void Vec32PackOut(uint64_t ubBase)
{
    using L = LayoutVec32;
    uint64_t lSrc[16];
    uint64_t lDst[16];
    const uint64_t cLo = ubBase + L::kMB2;
    const uint64_t cHi = ubBase + L::kMB0 + 9216U;
    const uint64_t outB = ubBase + L::kMB1;
    const uint64_t dumB = ubBase + L::kMB1 + 3072U;
    for (uint32_t w = 0U; w < 4U; ++w) {
        const uint32_t wOff = w * 768U;
        lSrc[2U * w] = cLo + wOff;
        lSrc[2U * w + 1U] = cHi + wOff;
        lSrc[8U + 2U * w] = cLo + wOff + 384U;
        lSrc[8U + 2U * w + 1U] = cHi + wOff + 384U;
    }
    for (uint32_t i = 0U; i < 8U; ++i) {
        lDst[2U * i] = outB + i * 32U;
        lDst[2U * i + 1U] = dumB + i * 32U;
    }
    TransDataTo5HD<uint16_t>(lDst, lSrc, TransDataTo5HDParams{false, false, 12U, 8U, 1U});
}

__aicore__ inline __attribute__((always_inline)) void RunMul128Vec32(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, uint32_t rowBegin, uint32_t myRows, uint32_t totalN)
{
    if (myRows == 0U || rowBegin >= totalN) {
        return;
    }
    if (myRows <= 128U || myRows > LayoutVec32::kMaxTile) {
        Mul128TinySlowPath(a, b, c, rowBegin, myRows);
        return;
    }
    using L = LayoutVec32;
    const uint64_t gm0 = static_cast<uint64_t>(rowBegin) * 16ULL;
    const uint32_t bytes = myRows * 16U;
    CopyGmToUbSafe(L::kRawA, 3072U, a, gm0, bytes);
    CopyGmToUbSafe(L::kRawB, 3072U, b, gm0, bytes);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    ICachePreLoad(3);

    Vec32InitMasks();
    const uint64_t ubBase = reinterpret_cast<uint64_t>(BindUb<uint8_t>(0U, 1U).GetPhyAddr());
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    Vec32UnpackIn(ubBase);
    Vec32R3Expand();
    Vec32R3ClMul27(L::kALo, L::kMB1, L::kMasks0, L::kALo);
    Vec32R3ClMul27(L::kAHi, L::kBHi, L::kMasks1, L::kAHi);
    Vec32R3ClMul27(L::kAMid, L::kBMid, L::kMasks1, L::kAMid);
    Vec32R3RecAndRed87();
    Vec32PackOut(ubBase);

    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    CopyUbToGmSafe(c, gm0, L::kMB1, 3072U, bytes);
}

#endif // !defined(__DAV_C220_CUBE__)

} // namespace Gf2kKernel

#endif
