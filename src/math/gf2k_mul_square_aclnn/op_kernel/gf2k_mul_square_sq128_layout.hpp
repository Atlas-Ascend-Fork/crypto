/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GF2K_MUL_SQUARE_SQ128_LAYOUT_HPP
#define GF2K_MUL_SQUARE_SQ128_LAYOUT_HPP

#include "gf2k_mul_square_common.hpp"
#include "gf2k_mul_square_scalar.h"

namespace Gf2kKernel {

#if !defined(__DAV_C220_CUBE__)

struct Sq128Layout {
    static constexpr uint32_t kTileRows = 1664U;
    static constexpr uint32_t kTileBytes = 26624U;
    static constexpr uint32_t kMaxWReps = 13U;
    static constexpr uint32_t kMaxWordB = 3328U;
    static constexpr uint32_t kHalfP0Max = 13312U;
    static constexpr uint32_t kHalfP1Off = 13568U;

    static constexpr uint32_t kIn0 = 0U;
    static constexpr uint32_t kIn1 = 27136U;
    static constexpr uint32_t kW0A = 54272U;
    static constexpr uint32_t kW0B = 58112U;
    static constexpr uint32_t kM0 = 61440U;

    static constexpr uint32_t kB1A = 65792U;
    static constexpr uint32_t kB1B = 92672U;
    static constexpr uint32_t kW1A = 119808U;
    static constexpr uint32_t kW1B = 123648U;
    static constexpr uint32_t kM1 = 126976U;

    static constexpr uint32_t kOut0 = 131072U;
    static constexpr uint32_t kOut1 = 158208U;
    static constexpr uint32_t kW2A = 185344U;
    static constexpr uint32_t kW2B = 189184U;
    static constexpr uint32_t kM2 = 192512U;

    static constexpr uint32_t kIn0Half1 = kIn0 + kHalfP1Off;
    static constexpr uint32_t kIn1Half1 = kIn1 + kHalfP1Off;
    static constexpr uint32_t kB1AHalf1 = kB1A + kHalfP1Off;
    static constexpr uint32_t kB1BHalf1 = kB1B + kHalfP1Off;
    static constexpr uint32_t kOut0Half1 = kOut0 + kHalfP1Off;
    static constexpr uint32_t kOut1Half1 = kOut1 + kHalfP1Off;

    static_assert((kIn0 & 511U) == 0U && (kIn1 & 511U) == 0U, "MB0 slot parity");
    static_assert((kW0A & 511U) == 0U && (kW0B & 511U) == 256U && (kM0 & 511U) == 0U, "MB0 work parity");
    static_assert(
        kIn1 + kHalfP1Off + kHalfP0Max <= kW0A && kW0A + kMaxWordB <= kW0B && kW0B + kMaxWordB <= kM0 &&
            kM0 + 2048U <= 65536U,
        "MB0 bounds");
    static_assert((kB1A & 511U) == 256U && ((kB1A + kHalfP1Off) & 511U) == 0U && (kB1B & 511U) == 0U, "MB1 parity");
    static_assert(
        kB1A + kHalfP1Off + kHalfP0Max <= kB1B && kB1B + kHalfP1Off + kHalfP0Max <= kW1A && kW1A + kMaxWordB <= kW1B &&
            kW1B + kMaxWordB <= kM1 && kM1 + 1024U <= 131072U,
        "MB1 bounds");
    static_assert((kOut0 & 511U) == 0U && (kOut1 & 511U) == 0U, "MB2 slot parity");
    static_assert(
        kOut1 + kHalfP1Off + kHalfP0Max <= kW2A && kW2A + kMaxWordB <= kW2B && kW2B + kMaxWordB <= kM2 &&
            kM2 + 1024U <= 196608U,
        "MB2 bounds");
};

__aicore__ inline __attribute__((always_inline)) void InitSq128Masks()
{
    using L = Sq128Layout;
    SetFullMaskNorm();
    Duplicate<uint16_t, false>(BindUb<uint16_t>(L::kM0 + 0U, 256U), static_cast<uint16_t>(0x3333U), 128ULL, 2, 1, 8);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(L::kM0 + 512U, 256U), static_cast<uint16_t>(0xCCCCU), 128ULL, 2, 1, 8);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(L::kM0 + 1024U, 256U), static_cast<uint16_t>(0x00FFU), 128ULL, 2, 1, 8);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(L::kM0 + 1536U, 256U), static_cast<uint16_t>(0xFF00U), 128ULL, 2, 1, 8);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(L::kM1 + 0U, 256U), static_cast<uint16_t>(0x0F0FU), 128ULL, 2, 1, 8);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(L::kM1 + 512U, 256U), static_cast<uint16_t>(0xF0F0U), 128ULL, 2, 1, 8);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(L::kM2 + 0U, 256U), static_cast<uint16_t>(0x5555U), 128ULL, 2, 1, 8);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(L::kM2 + 512U, 256U), static_cast<uint16_t>(0xAAAAU), 128ULL, 2, 1, 8);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void Sq128WordTransposeIn(
    uint32_t inOff, uint32_t loOff, uint32_t hiOff, uint32_t wordBytes, uint32_t n32)
{
    const uint64_t inBase = static_cast<uint64_t>(BindUb<uint8_t>(inOff, 1U).GetPhyAddr());
    const uint64_t loBase = static_cast<uint64_t>(BindUb<uint8_t>(loOff, 1U).GetPhyAddr());
    const uint64_t hiBase = static_cast<uint64_t>(BindUb<uint8_t>(hiOff, 1U).GetPhyAddr());
    uint64_t srcList[16];
    uint64_t dstList[16];
    for (uint32_t i = 0U; i < 16U; ++i) {
        srcList[i] = inBase + i * 32U;
    }
    for (uint32_t w = 0U; w < 4U; ++w) {
        const uint64_t wOff = static_cast<uint64_t>(wordBytes) * w;
        dstList[w] = loBase + wOff;
        dstList[8U + w] = loBase + wOff + 32U;
        dstList[4U + w] = hiBase + wOff;
        dstList[12U + w] = hiBase + wOff + 32U;
    }
    const uint16_t ds = (n32 == 1U) ? static_cast<uint16_t>(0U) : static_cast<uint16_t>(2U);
    const uint16_t ss = (n32 == 1U) ? static_cast<uint16_t>(0U) : static_cast<uint16_t>(16U);
    TransDataTo5HD<uint16_t>(dstList, srcList, TransDataTo5HDParams{false, false, static_cast<uint8_t>(n32), ds, ss});
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void Sq128WordTransposeOut(
    uint32_t loOff, uint32_t hiOff, uint32_t outOff, uint32_t wordBytes, uint32_t n32)
{
    const uint64_t loBase = static_cast<uint64_t>(BindUb<uint8_t>(loOff, 1U).GetPhyAddr());
    const uint64_t hiBase = static_cast<uint64_t>(BindUb<uint8_t>(hiOff, 1U).GetPhyAddr());
    const uint64_t outBase = static_cast<uint64_t>(BindUb<uint8_t>(outOff, 1U).GetPhyAddr());
    uint64_t srcList[16];
    uint64_t dstList[16];
    for (uint32_t w = 0U; w < 4U; ++w) {
        const uint64_t wOff = static_cast<uint64_t>(wordBytes) * w;
        srcList[2U * w] = loBase + wOff;
        srcList[2U * w + 1U] = hiBase + wOff;
        srcList[8U + 2U * w] = loBase + wOff + 32U;
        srcList[8U + 2U * w + 1U] = hiBase + wOff + 32U;
    }
    for (uint32_t i = 0U; i < 16U; ++i) {
        dstList[i] = outBase + i * 32U;
    }
    const uint16_t ds = (n32 == 1U) ? static_cast<uint16_t>(0U) : static_cast<uint16_t>(16U);
    const uint16_t ss = (n32 == 1U) ? static_cast<uint16_t>(0U) : static_cast<uint16_t>(2U);
    TransDataTo5HD<uint16_t>(dstList, srcList, TransDataTo5HDParams{false, false, static_cast<uint8_t>(n32), ds, ss});
}

__aicore__ inline __attribute__((always_inline)) void RunTinySq128(
    GM_ADDR a, GM_ADDR c, uint32_t totalN, uint32_t chunksPerCore, uint32_t remChunks, uint32_t alignRows)
{
    uint32_t rowBegin = 0U;
    uint32_t myRows = 0U;
    ComputeCoreSlice(totalN, chunksPerCore, remChunks, alignRows, rowBegin, myRows);
    if (myRows == 0U) {
        return;
    }
    static constexpr uint32_t kTinyCap = 64U * 16U + 32U;
    static constexpr uint32_t kUbInOff = 0U;
    static constexpr uint32_t kUbOutOff = 1088U;

    GlobalTensor<uint8_t> aGm;
    aGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(a));
    LocalTensor<uint8_t> aUb = BindUb<uint8_t>(kUbInOff, kTinyCap);
    LocalTensor<uint8_t> cUb = BindUb<uint8_t>(kUbOutOff, kTinyCap);
    __ubuf__ uint64_t* a64 = reinterpret_cast<__ubuf__ uint64_t*>(aUb.GetPhyAddr());
    __ubuf__ uint64_t* c64 = reinterpret_cast<__ubuf__ uint64_t*>(cUb.GetPhyAddr());

    const uint32_t curBytes = myRows << 4U;
    const uint64_t gmOff = static_cast<uint64_t>(rowBegin) << 4U;
    const uint16_t blkCnt = static_cast<uint16_t>((curBytes + 31U) >> 5U);
    DataCopy(aUb, aGm[gmOff], DataCopyParams{1U, blkCnt, 0U, 0U});
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

    const uint32_t pairs = (myRows + 1U) >> 1U;
    for (uint32_t p = 0U; p < pairs; ++p) {
        const uint32_t idx = p << 2U;
        uint64_t c00 = 0ULL;
        uint64_t c01 = 0ULL;
        uint64_t c10 = 0ULL;
        uint64_t c11 = 0ULL;
        Gf2kScalar::Square128Mod87(a64[idx + 0U], a64[idx + 1U], c00, c01);
        Gf2kScalar::Square128Mod87(a64[idx + 2U], a64[idx + 3U], c10, c11);
        c64[idx + 0U] = c00;
        c64[idx + 1U] = c01;
        c64[idx + 2U] = c10;
        c64[idx + 3U] = c11;
    }

    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    CopyUbToGmSafe(c, gmOff, kUbOutOff, kTinyCap, curBytes);
}

#endif // !defined(__DAV_C220_CUBE__)

} // namespace Gf2kKernel

#endif
