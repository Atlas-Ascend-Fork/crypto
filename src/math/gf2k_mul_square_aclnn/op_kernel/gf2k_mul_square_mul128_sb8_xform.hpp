/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GF2K_MUL_SQUARE_MUL128_SB8_XFORM_HPP
#define GF2K_MUL_SQUARE_MUL128_SB8_XFORM_HPP

#include "gf2k_mul_square_common.hpp"

namespace Gf2kKernel {

#if !defined(__DAV_C220_CUBE__)

struct Layout2048 {
    static constexpr uint32_t kMB0 = 0U;
    static constexpr uint32_t kMB1 = 65536U;
    static constexpr uint32_t kMB2 = 131072U;
    static constexpr uint32_t kTile = 2048U;
    static constexpr uint32_t kTileB = 32768U;

    static constexpr uint32_t kMaskOff = 61440U;
    static constexpr uint32_t kMaskM0 = kMB0 + kMaskOff;
    static constexpr uint32_t kMaskM1 = kMB1 + kMaskOff;
    static constexpr uint32_t kMaskM2 = kMB2 + kMaskOff;

    static constexpr uint32_t kRawA = kMB2 + 28672U;
    static constexpr uint32_t kRawB = kMB0 + 28672U;
    static constexpr uint32_t kOutCHi = kMB1 + 16896U;
    static constexpr uint32_t kOutCLo = kMB1 + 33792U;

    static constexpr uint32_t kA0 = kMB2 + 36608U;
    static constexpr uint32_t kA1 = kMB2 + 45056U;
    static constexpr uint32_t kA2 = kMB2 + 53248U;
    static constexpr uint32_t kA3Lo = kMB2 + 61440U;
    static constexpr uint32_t kA3Hi = kMB1 + 61184U;

    static constexpr uint32_t kB0 = kMB0 + 36608U;
    static constexpr uint32_t kB1 = kMB0 + 45056U;
    static constexpr uint32_t kB2 = kMB0 + 53248U;
    static constexpr uint32_t kB3Lo = kMB0 + 61440U;
    static constexpr uint32_t kB3Hi = kMB1 + 57088U;

    static constexpr uint32_t kDLo = kMB1 + 0U;
    static constexpr uint32_t kHPad = kMB2 + 0U;
    static constexpr uint32_t kH0 = kMB2 + 2048U;

    static_assert((kOutCHi & 511U) == 0U && kOutCHi + 16640U <= kOutCLo, "Inv slot layout");
    static_assert(kMaskOff + 4096U <= 65536U, "Stockham15 masks fit");
};

static __aicore__ __attribute__((noinline, unused)) void Sb8CopyGmToUb(
    uint32_t ubOff, GM_ADDR src, uint64_t gmOff, uint32_t nBytes)
{
    const uint32_t cap = (nBytes + 31U) & ~31U;
    CopyGmToUbSafe(ubOff, cap, src, gmOff, nBytes);
}

static __aicore__ __attribute__((noinline, unused)) void Sb8CopyUbToGm(
    GM_ADDR dst, uint64_t gmOff, uint32_t ubOff, uint32_t nBytes)
{
    const uint32_t cap = (nBytes + 31U) & ~31U;
    CopyUbToGmSafe(dst, gmOff, ubOff, cap, nBytes);
}

__aicore__ inline __attribute__((always_inline)) void DupMasksMb(uint32_t mBase)
{
    Duplicate<uint16_t, false>(BindUb<uint16_t>(mBase + 0U, 256U), 0x5555U, MASK_PLACEHOLDER, 2U, 1U, 8U);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(mBase + 512U, 256U), 0xAAAAU, MASK_PLACEHOLDER, 2U, 1U, 8U);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(mBase + 1024U, 256U), 0x3333U, MASK_PLACEHOLDER, 2U, 1U, 8U);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(mBase + 1536U, 256U), 0xCCCCU, MASK_PLACEHOLDER, 2U, 1U, 8U);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(mBase + 2048U, 256U), 0x0F0FU, MASK_PLACEHOLDER, 2U, 1U, 8U);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(mBase + 2560U, 256U), 0xF0F0U, MASK_PLACEHOLDER, 2U, 1U, 8U);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(mBase + 3072U, 256U), 0x00FFU, MASK_PLACEHOLDER, 2U, 1U, 8U);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(mBase + 3584U, 256U), 0xFF00U, MASK_PLACEHOLDER, 2U, 1U, 8U);
}

static __aicore__ __attribute__((noinline, unused)) void InitStockhamMasks()
{
    SetFullMaskNorm();
    DupMasksMb(Layout2048::kMaskM0);
    DupMasksMb(Layout2048::kMaskM1);
    DupMasksMb(Layout2048::kMaskM2);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void Td16In32(
    uint32_t srcMx, uint32_t dstC0, uint32_t dstC1, uint32_t dstC2, uint32_t dstC3)
{
    const uint64_t ubBase = static_cast<uint64_t>(BindUb<uint8_t>(0U, 1U).GetPhyAddr());
    uint64_t lSrc[16];
    uint64_t lDst[16];
    for (uint32_t q = 0U; q < 16U; ++q) {
        lSrc[q] = ubBase + srcMx + q * 32U;
    }
    const uint32_t bases[8] = {dstC0, dstC0 + 4096U, dstC1, dstC1 + 4096U, dstC2, dstC2 + 4096U, dstC3, dstC3 + 4096U};
    for (uint32_t w = 0U; w < 8U; ++w) {
        lDst[w] = ubBase + bases[w];
        lDst[8U + w] = ubBase + bases[w] + 32U;
    }
    TransDataTo5HD<uint16_t>(lDst, lSrc, TransDataTo5HDParams{false, false, 16U, 8U, 16U});
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void Td16Out32(uint32_t srcPlanes, uint32_t dstMx)
{
    const uint64_t ubBase = static_cast<uint64_t>(BindUb<uint8_t>(0U, 1U).GetPhyAddr());
    uint64_t lSrc[16];
    uint64_t lDst[16];
    for (uint32_t w = 0U; w < 8U; ++w) {
        const uint32_t base = srcPlanes + w * 4096U;
        lSrc[w] = ubBase + base;
        lSrc[8U + w] = ubBase + base + 32U;
    }
    for (uint32_t q = 0U; q < 16U; ++q) {
        lDst[q] = ubBase + dstMx + q * 32U;
    }
    TransDataTo5HD<uint16_t>(lDst, lSrc, TransDataTo5HDParams{false, false, 16U, 16U, 8U});
    PipeBarrier<PIPE_V>();
}

static __aicore__ __attribute__((noinline, unused)) void Td16In64(
    uint32_t srcMx, uint32_t halfOffB, uint32_t isA, uint32_t w6Dst, uint32_t w7Dst)
{
    const uint64_t ubBase = static_cast<uint64_t>(BindUb<uint8_t>(0U, 1U).GetPhyAddr());
    uint64_t lSrc0[16];
    uint64_t lSrc1[16];
    uint64_t lDst0[16];
    uint64_t lDst1[16];
    for (uint32_t q = 0U; q < 16U; ++q) {
        lSrc0[q] = ubBase + srcMx + q * 32U;
        lSrc1[q] = ubBase + srcMx + 512U + q * 32U;
    }
    const uint32_t c0 = (isA != 0U) ? Layout2048::kA0 : Layout2048::kB0;
    const uint32_t c1 = (isA != 0U) ? Layout2048::kA1 : Layout2048::kB1;
    const uint32_t c2 = (isA != 0U) ? Layout2048::kA2 : Layout2048::kB2;
    const uint32_t bases[8] = {c0, c0 + 4096U, c1, c1 + 4096U, c2, c2 + 4096U, w6Dst, w7Dst};
    for (uint32_t w = 0U; w < 8U; ++w) {
        const uint32_t b = bases[w] + halfOffB;
        lDst0[w] = ubBase + b;
        lDst0[8U + w] = ubBase + b + 64U;
        lDst1[w] = ubBase + b + 32U;
        lDst1[8U + w] = ubBase + b + 96U;
    }
    TransDataTo5HD<uint16_t>(lDst0, lSrc0, TransDataTo5HDParams{false, false, 16U, 8U, 32U});
    TransDataTo5HD<uint16_t>(lDst1, lSrc1, TransDataTo5HDParams{false, false, 16U, 8U, 32U});
    PipeBarrier<PIPE_V>();
}

static __aicore__ __attribute__((noinline, unused)) void Td16Out64(
    uint32_t srcPlanes, uint32_t dstMx, uint32_t halfOffB)
{
    const uint64_t ubBase = static_cast<uint64_t>(BindUb<uint8_t>(0U, 1U).GetPhyAddr());
    uint64_t lSrc0[16];
    uint64_t lSrc1[16];
    uint64_t lDst0[16];
    uint64_t lDst1[16];
    for (uint32_t w = 0U; w < 8U; ++w) {
        const uint32_t base = srcPlanes + w * 4096U + halfOffB;
        lSrc0[w] = ubBase + base;
        lSrc0[8U + w] = ubBase + base + 64U;
        lSrc1[w] = ubBase + base + 32U;
        lSrc1[8U + w] = ubBase + base + 96U;
    }
    for (uint32_t q = 0U; q < 16U; ++q) {
        lDst0[q] = ubBase + dstMx + q * 32U;
        lDst1[q] = ubBase + dstMx + 512U + q * 32U;
    }
    TransDataTo5HD<uint16_t>(lDst0, lSrc0, TransDataTo5HDParams{false, false, 16U, 32U, 8U});
    TransDataTo5HD<uint16_t>(lDst1, lSrc1, TransDataTo5HDParams{false, false, 16U, 32U, 8U});
    PipeBarrier<PIPE_V>();
}

struct StockhamSpan {
    uint32_t halfB;
    uint32_t elems;
    uint32_t hElems;
    uint8_t rS8;
    uint8_t rHalf;
};

__aicore__ inline __attribute__((always_inline)) StockhamSpan MakeStockhamSpan(uint32_t rS)
{
    return StockhamSpan{
        (rS >> 1U) << 8U, rS << 7U, (rS >> 1U) << 7U, static_cast<uint8_t>(rS), static_cast<uint8_t>(rS >> 1U)};
}

__aicore__ inline __attribute__((always_inline)) void Stockham15FwdStage1(
    uint32_t srcIn, uint32_t bS0, uint32_t bOut, uint32_t bS1P1, uint32_t mOut, uint32_t mAux, const StockhamSpan& sp)
{
    const UnaryRepeatParams u1{1U, 1U, 8U, 8U};
    const BinaryRepeatParams bDeint{1U, 2U, 2U, 8U, 16U, 0U};

    And<uint16_t, false>(
        BindUb<uint16_t>(bOut, sp.hElems), BindUb<uint16_t>(srcIn + 32U, sp.elems - 16U), BindUb<uint16_t>(mAux, 256U),
        MASK_PLACEHOLDER, sp.rHalf, bDeint);
    And<uint16_t, false>(
        BindUb<uint16_t>(bOut + sp.halfB, sp.hElems), BindUb<uint16_t>(srcIn, sp.elems),
        BindUb<uint16_t>(mAux + 544U, 240U), MASK_PLACEHOLDER, sp.rHalf, bDeint);
    And<uint16_t, false>(
        BindUb<uint16_t>(bS1P1, sp.hElems), BindUb<uint16_t>(srcIn, sp.elems), BindUb<uint16_t>(mOut + 32U, 240U),
        MASK_PLACEHOLDER, sp.rHalf, bDeint);
    And<uint16_t, false>(
        BindUb<uint16_t>(bS1P1 + sp.halfB, sp.hElems), BindUb<uint16_t>(srcIn + 32U, sp.elems - 16U),
        BindUb<uint16_t>(mOut + 512U, 256U), MASK_PLACEHOLDER, sp.rHalf, bDeint);
    PipeBarrier<PIPE_V>();
    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(bS0, sp.hElems), BindUb<uint16_t>(bOut, sp.hElems), 1U, MASK_PLACEHOLDER, sp.rHalf, u1);
    ShiftRight<uint16_t, false>(
        BindUb<uint16_t>(bS0 + sp.halfB, sp.hElems), BindUb<uint16_t>(bOut + sp.halfB, sp.hElems), 1U, MASK_PLACEHOLDER,
        sp.rHalf, u1);
    PipeBarrier<PIPE_V>();
    AddVecI16(bOut, bS0, bS1P1, sp.rS8);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void Stockham15FwdStage2(
    uint32_t bS0, uint32_t bOut, uint32_t bS1P1, uint32_t mIn, uint32_t mAux, const StockhamSpan& sp)
{
    const UnaryRepeatParams u1{1U, 1U, 8U, 8U};
    const BinaryRepeatParams bDeint{1U, 2U, 2U, 8U, 16U, 0U};

    And<uint16_t, false>(
        BindUb<uint16_t>(bS0, sp.hElems), BindUb<uint16_t>(bOut, sp.elems), BindUb<uint16_t>(mAux + 1056U, 240U),
        MASK_PLACEHOLDER, sp.rHalf, bDeint);
    And<uint16_t, false>(
        BindUb<uint16_t>(bS0 + sp.halfB, sp.hElems), BindUb<uint16_t>(bOut + 32U, sp.elems - 16U),
        BindUb<uint16_t>(mAux + 1536U, 256U), MASK_PLACEHOLDER, sp.rHalf, bDeint);
    And<uint16_t, false>(
        BindUb<uint16_t>(bS1P1, sp.hElems), BindUb<uint16_t>(bOut + 32U, sp.elems - 16U),
        BindUb<uint16_t>(mIn + 1024U, 256U), MASK_PLACEHOLDER, sp.rHalf, bDeint);
    And<uint16_t, false>(
        BindUb<uint16_t>(bS1P1 + sp.halfB, sp.hElems), BindUb<uint16_t>(bOut, sp.elems),
        BindUb<uint16_t>(mIn + 1568U, 240U), MASK_PLACEHOLDER, sp.rHalf, bDeint);
    PipeBarrier<PIPE_V>();
    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(bOut + 256U, sp.hElems), BindUb<uint16_t>(bS1P1, sp.hElems), 2U, MASK_PLACEHOLDER, sp.rHalf,
        u1);
    ShiftRight<uint16_t, false>(
        BindUb<uint16_t>(bOut + 256U + sp.halfB, sp.hElems), BindUb<uint16_t>(bS1P1 + sp.halfB, sp.hElems), 2U,
        MASK_PLACEHOLDER, sp.rHalf, u1);
    PipeBarrier<PIPE_V>();
    AddVecI16(bS1P1, bOut + 256U, bS0, sp.rS8);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void Stockham15FwdStage3(
    uint32_t bS0, uint32_t bOut, uint32_t bS1P1, uint32_t mIn, uint32_t mOut, const StockhamSpan& sp)
{
    const UnaryRepeatParams u1{1U, 1U, 8U, 8U};
    const BinaryRepeatParams bDeint{1U, 2U, 2U, 8U, 16U, 0U};

    And<uint16_t, false>(
        BindUb<uint16_t>(bS0, sp.hElems), BindUb<uint16_t>(bS1P1, sp.elems), BindUb<uint16_t>(mOut + 2080U, 240U),
        MASK_PLACEHOLDER, sp.rHalf, bDeint);
    And<uint16_t, false>(
        BindUb<uint16_t>(bS0 + sp.halfB, sp.hElems), BindUb<uint16_t>(bS1P1 + 32U, sp.elems - 16U),
        BindUb<uint16_t>(mOut + 2560U, 256U), MASK_PLACEHOLDER, sp.rHalf, bDeint);
    And<uint16_t, false>(
        BindUb<uint16_t>(bOut, sp.hElems), BindUb<uint16_t>(bS1P1 + 32U, sp.elems - 16U),
        BindUb<uint16_t>(mIn + 2048U, 256U), MASK_PLACEHOLDER, sp.rHalf, bDeint);
    And<uint16_t, false>(
        BindUb<uint16_t>(bOut + sp.halfB, sp.hElems), BindUb<uint16_t>(bS1P1, sp.elems),
        BindUb<uint16_t>(mIn + 2592U, 240U), MASK_PLACEHOLDER, sp.rHalf, bDeint);
    PipeBarrier<PIPE_V>();
    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(bS1P1, sp.hElems), BindUb<uint16_t>(bOut, sp.hElems), 4U, MASK_PLACEHOLDER, sp.rHalf, u1);
    ShiftRight<uint16_t, false>(
        BindUb<uint16_t>(bS1P1 + sp.halfB, sp.hElems), BindUb<uint16_t>(bOut + sp.halfB, sp.hElems), 4U,
        MASK_PLACEHOLDER, sp.rHalf, u1);
    PipeBarrier<PIPE_V>();
    AddVecI16(bOut, bS1P1, bS0, sp.rS8);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void Stockham15FwdStage4(
    uint32_t bS0, uint32_t bOut, uint32_t bS1P1, uint32_t mAux, const StockhamSpan& sp)
{
    const UnaryRepeatParams uDeint{1U, 2U, 8U, 16U};
    const BinaryRepeatParams bDeint{1U, 2U, 2U, 8U, 16U, 0U};

    And<uint16_t, false>(
        BindUb<uint16_t>(bS0, sp.hElems), BindUb<uint16_t>(bOut, sp.elems), BindUb<uint16_t>(mAux + 3104U, 240U),
        MASK_PLACEHOLDER, sp.rHalf, bDeint);
    And<uint16_t, false>(
        BindUb<uint16_t>(bS0 + sp.halfB, sp.hElems), BindUb<uint16_t>(bOut + 32U, sp.elems - 16U),
        BindUb<uint16_t>(mAux + 3584U, 256U), MASK_PLACEHOLDER, sp.rHalf, bDeint);
    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(bS1P1, sp.hElems), BindUb<uint16_t>(bOut + 32U, sp.elems - 16U), 8U, MASK_PLACEHOLDER,
        sp.rHalf, uDeint);
    ShiftRight<uint16_t, false>(
        BindUb<uint16_t>(bS1P1 + sp.halfB, sp.hElems), BindUb<uint16_t>(bOut, sp.elems), 8U, MASK_PLACEHOLDER, sp.rHalf,
        uDeint);
    PipeBarrier<PIPE_V>();
    AddVecI16(bOut, bS1P1, bS0, sp.rS8);
    PipeBarrier<PIPE_V>();
}

static __aicore__ __attribute__((noinline, unused)) void Stockham15Fwd(
    uint32_t srcIn, uint32_t bS0, uint32_t bOut, uint32_t bS1P1, uint32_t mIn, uint32_t mOut, uint32_t mAux,
    uint32_t rS)
{
    const StockhamSpan sp = MakeStockhamSpan(rS);
    SetFullMaskNorm();
    Stockham15FwdStage1(srcIn, bS0, bOut, bS1P1, mOut, mAux, sp);
    Stockham15FwdStage2(bS0, bOut, bS1P1, mIn, mAux, sp);
    Stockham15FwdStage3(bS0, bOut, bS1P1, mIn, mOut, sp);
    Stockham15FwdStage4(bS0, bOut, bS1P1, mAux, sp);
}

__aicore__ inline __attribute__((always_inline)) void AndOppIntl(
    uint32_t dstOff, uint32_t srcOff, uint32_t mask512, uint8_t numReps, bool srcIsP1)
{
    const BinaryRepeatParams bI2{2U, 1U, 1U, 32U, 16U, 0U};
    const uint8_t qReps = static_cast<uint8_t>(numReps >> 1U);
    const uint32_t sSpan = static_cast<uint32_t>(qReps) * 256U - 128U;
    const uint32_t dSpan = static_cast<uint32_t>(qReps) * 512U - 256U;
    const uint32_t mA = srcIsP1 ? mask512 : (mask512 + 256U);
    const uint32_t mB = srcIsP1 ? (mask512 + 256U) : mask512;
    And<uint16_t, false>(
        BindUb<uint16_t>(dstOff, dSpan), BindUb<uint16_t>(srcOff, sSpan), BindUb<uint16_t>(mA, 128U), MASK_PLACEHOLDER,
        qReps, bI2);
    And<uint16_t, false>(
        BindUb<uint16_t>(dstOff + 512U, dSpan), BindUb<uint16_t>(srcOff + 256U, sSpan), BindUb<uint16_t>(mB, 128U),
        MASK_PLACEHOLDER, qReps, bI2);
}

__aicore__ inline __attribute__((always_inline)) void Stockham15InvStage12(
    uint32_t inBuf, uint32_t outBuf, uint32_t tmpP1, uint32_t mOut, uint32_t mTmp, uint32_t rS)
{
    const uint32_t halfB = (rS >> 1U) << 8U;
    const uint32_t elems = rS << 7U;
    const uint32_t hElems = (rS >> 1U) << 7U;
    const uint8_t rS8 = static_cast<uint8_t>(rS);
    const uint8_t rHalf = static_cast<uint8_t>(rS >> 1U);
    const UnaryRepeatParams uIntl{2U, 1U, 16U, 8U};
    const UnaryRepeatParams uIntl2{2U, 2U, 16U, 16U};

    AndOppIntl(outBuf, inBuf, mTmp + 3072U, rHalf, false);
    AndOppIntl(outBuf + 32U, inBuf + halfB, mTmp + 3584U, rHalf, false);
    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(tmpP1, elems), BindUb<uint16_t>(inBuf + halfB, hElems), 8U, MASK_PLACEHOLDER, rHalf, uIntl);
    ShiftRight<uint16_t, false>(
        BindUb<uint16_t>(tmpP1 + 32U, elems - 16U), BindUb<uint16_t>(inBuf, hElems), 8U, MASK_PLACEHOLDER, rHalf,
        uIntl);
    PipeBarrier<PIPE_V>();
    AddVecI16(inBuf, outBuf, tmpP1, rS8);
    PipeBarrier<PIPE_V>();

    AndOppIntl(tmpP1, inBuf, mOut + 2048U, rHalf, false);
    AndOppIntl(tmpP1 + 32U, inBuf + halfB, mOut + 2560U, rHalf, false);
    AndOppIntl(outBuf, inBuf + halfB, mTmp + 2048U, rHalf, false);
    AndOppIntl(outBuf + 32U, inBuf, mTmp + 2560U, rHalf, false);
    PipeBarrier<PIPE_V>();
    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(inBuf, elems), BindUb<uint16_t>(outBuf, elems), 4U, MASK_PLACEHOLDER, rHalf, uIntl2);
    ShiftRight<uint16_t, false>(
        BindUb<uint16_t>(inBuf + 32U, elems - 16U), BindUb<uint16_t>(outBuf + 32U, elems - 16U), 4U, MASK_PLACEHOLDER,
        rHalf, uIntl2);
    PipeBarrier<PIPE_V>();
    AddVecI16(outBuf, inBuf, tmpP1, rS8);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void Stockham15InvStage34(
    uint32_t inBuf, uint32_t outBuf, uint32_t tmpP1, uint32_t mIn, uint32_t mOut, uint32_t mTmp, uint32_t rS)
{
    const uint32_t halfB = (rS >> 1U) << 8U;
    const uint32_t elems = rS << 7U;
    const uint8_t rS8 = static_cast<uint8_t>(rS);
    const uint8_t rHalf = static_cast<uint8_t>(rS >> 1U);
    const UnaryRepeatParams uIntl2{2U, 2U, 16U, 16U};

    AndOppIntl(inBuf, outBuf, mTmp + 1024U, rHalf, false);
    AndOppIntl(inBuf + 32U, outBuf + halfB, mTmp + 1536U, rHalf, false);
    AndOppIntl(tmpP1, outBuf + halfB, mIn + 1024U, rHalf, false);
    AndOppIntl(tmpP1 + 32U, outBuf, mIn + 1536U, rHalf, false);
    PipeBarrier<PIPE_V>();
    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(outBuf + 256U, elems), BindUb<uint16_t>(tmpP1, elems), 2U, MASK_PLACEHOLDER, rHalf, uIntl2);
    ShiftRight<uint16_t, false>(
        BindUb<uint16_t>(outBuf + 288U, elems - 16U), BindUb<uint16_t>(tmpP1 + 32U, elems - 16U), 2U, MASK_PLACEHOLDER,
        rHalf, uIntl2);
    PipeBarrier<PIPE_V>();
    AddVecI16(tmpP1, outBuf + 256U, inBuf, rS8);
    PipeBarrier<PIPE_V>();

    AndOppIntl(inBuf, tmpP1, mOut, rHalf, true);
    AndOppIntl(inBuf + 32U, tmpP1 + halfB, mOut + 512U, rHalf, true);
    AndOppIntl(outBuf, tmpP1 + halfB, mIn, rHalf, true);
    AndOppIntl(outBuf + 32U, tmpP1, mIn + 512U, rHalf, true);
    PipeBarrier<PIPE_V>();
    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(tmpP1, elems), BindUb<uint16_t>(outBuf, elems), 1U, MASK_PLACEHOLDER, rHalf, uIntl2);
    ShiftRight<uint16_t, false>(
        BindUb<uint16_t>(tmpP1 + 32U, elems - 16U), BindUb<uint16_t>(outBuf + 32U, elems - 16U), 1U, MASK_PLACEHOLDER,
        rHalf, uIntl2);
    PipeBarrier<PIPE_V>();
    AddVecI16(outBuf, tmpP1, inBuf, rS8);
    PipeBarrier<PIPE_V>();
}

static __aicore__ __attribute__((noinline, unused)) void Stockham15Inv(
    uint32_t inBuf, uint32_t outBuf, uint32_t tmpP1, uint32_t mIn, uint32_t mOut, uint32_t mTmp, uint32_t rS)
{
    SetFullMaskNorm();
    Stockham15InvStage12(inBuf, outBuf, tmpP1, mOut, mTmp, rS);
    Stockham15InvStage34(inBuf, outBuf, tmpP1, mIn, mOut, mTmp, rS);
}

#endif // !defined(__DAV_C220_CUBE__)

} // namespace Gf2kKernel

#endif
