/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GF2K_MUL_SQUARE_COMMON_HPP
#define GF2K_MUL_SQUARE_COMMON_HPP

#include <cstdint>

#include "gf2k_mul_square_tiling_data.h"
#include "kernel_operator.h"

namespace Gf2kKernel {

#if !defined(__DAV_C220_CUBE__)

using namespace AscendC;

__aicore__ inline __attribute__((always_inline)) uint32_t SafeDivU32(uint32_t num, uint32_t den)
{
    return (den == 0U) ? 0U : (num / den);
}

__aicore__ inline __attribute__((always_inline)) uint32_t SafeCeilDivU32(uint32_t num, uint32_t den)
{
    return (den == 0U) ? 0U : ((num + den - 1U) / den);
}

template <typename T>
__aicore__ inline __attribute__((always_inline)) LocalTensor<T> BindUb(uint32_t byteOff, uint32_t elemCount)
{
    return LocalTensor<T>(TPosition::VECCALC, byteOff, elemCount);
}

__aicore__ inline __attribute__((always_inline)) void SetFullMaskNorm()
{
    SetMaskNorm();
    ResetMask();
}

__aicore__ inline __attribute__((always_inline)) void SetFullMaskU16() { set_vector_mask(~0ULL, ~0ULL); }

template <HardEvent EV>
__aicore__ inline __attribute__((always_inline)) void SetFlagSlot(uint32_t slot)
{
    if (slot == 0U) {
        SetFlag<EV>(EVENT_ID0);
    } else {
        SetFlag<EV>(EVENT_ID1);
    }
}

template <HardEvent EV>
__aicore__ inline __attribute__((always_inline)) void WaitFlagSlot(uint32_t slot)
{
    if (slot == 0U) {
        WaitFlag<EV>(EVENT_ID0);
    } else {
        WaitFlag<EV>(EVENT_ID1);
    }
}

__aicore__ inline __attribute__((always_inline)) void LoadTilingPacked(
    GM_ADDR tiling, uint32_t& totalN, uint32_t& chunksPerCore, uint32_t& remChunks, uint32_t& alignRows)
{
    const uint64_t p0 = reinterpret_cast<const __gm__ uint64_t*>(tiling)[0];
    if (__builtin_expect((p0 >> 63U) != 0ULL, 1)) {
        totalN = static_cast<uint32_t>(p0 & 0xFFFFFFULL);
        chunksPerCore = static_cast<uint32_t>((p0 >> 24U) & 0xFFFFFULL);
        remChunks = static_cast<uint32_t>((p0 >> 44U) & 0x3FULL);
        alignRows = 1U << static_cast<uint32_t>((p0 >> 50U) & 0x1FULL);
    } else {
        const __gm__ uint32_t* td32 = reinterpret_cast<const __gm__ uint32_t*>(tiling);
        totalN = td32[2];
        chunksPerCore = td32[3];
        remChunks = td32[4];
        alignRows = td32[5];
    }
}

__aicore__ inline __attribute__((always_inline)) void ComputeCoreSlice(
    uint32_t totalN, uint32_t chunksPerCore, uint32_t remChunks, uint32_t alignRows, uint32_t& rowBegin,
    uint32_t& myRows)
{
    const uint32_t blkIdx = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t myChunks = chunksPerCore + ((blkIdx < remChunks) ? 1U : 0U);
    const uint32_t startChunk = blkIdx * chunksPerCore + ((blkIdx < remChunks) ? blkIdx : remChunks);
    rowBegin = startChunk * alignRows;
    if (__builtin_expect(myChunks == 0U || rowBegin >= totalN, 0)) {
        myRows = 0U;
        return;
    }
    const uint32_t remRows = totalN - rowBegin;
    const uint32_t maxRows = myChunks * alignRows;
    myRows = (maxRows < remRows) ? maxRows : remRows;
}

__aicore__ inline __attribute__((always_inline)) void CopyGmToUbSafe(
    uint32_t ubOff, uint32_t ubCap, GM_ADDR src, uint64_t gmOff, uint32_t nBytes)
{
    if (nBytes == 0U) {
        return;
    }
    GlobalTensor<uint8_t> srcGm;
    srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(src));
    if (__builtin_expect(((gmOff | static_cast<uint64_t>(nBytes)) & 31ULL) == 0ULL, 1)) {
        DataCopy(
            BindUb<uint8_t>(ubOff, ubCap), srcGm[gmOff],
            DataCopyParams{1U, static_cast<uint16_t>(nBytes >> 5U), 0U, 0U});
    } else {
        const uint8_t rPad = static_cast<uint8_t>((32U - (nBytes & 31U)) & 31U);
        DataCopyPad(
            BindUb<uint8_t>(ubOff, ubCap), srcGm[gmOff], DataCopyExtParams{1U, nBytes, 0U, 0U, 0U},
            DataCopyPadExtParams<uint8_t>{rPad > 0U, 0U, rPad, 0U});
    }
}

__aicore__ inline __attribute__((always_inline)) void CopyUbToGmSafe(
    GM_ADDR dst, uint64_t gmOff, uint32_t ubOff, uint32_t ubCap, uint32_t nBytes)
{
    if (nBytes == 0U) {
        return;
    }
    GlobalTensor<uint8_t> dstGm;
    dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(dst));
    if (__builtin_expect(((gmOff | static_cast<uint64_t>(nBytes)) & 31ULL) == 0ULL, 1)) {
        DataCopy(
            dstGm[gmOff], BindUb<uint8_t>(ubOff, ubCap),
            DataCopyParams{1U, static_cast<uint16_t>(nBytes >> 5U), 0U, 0U});
    } else {
        DataCopyPad(dstGm[gmOff], BindUb<uint8_t>(ubOff, ubCap), DataCopyExtParams{1U, nBytes, 0U, 0U, 0U});
    }
}

static __aicore__ __attribute__((noinline, cold, unused)) void CopyGmToUbPadCold(
    uint32_t ubOff, uint32_t ubCap, GM_ADDR src, uint64_t gmOff, uint32_t nBytes)
{
    GlobalTensor<uint8_t> srcGm;
    srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(src));
    const uint8_t rPad = static_cast<uint8_t>((32U - (nBytes & 31U)) & 31U);
    DataCopyPad(
        BindUb<uint8_t>(ubOff, ubCap), srcGm[gmOff], DataCopyExtParams{1U, nBytes, 0U, 0U, 0U},
        DataCopyPadExtParams<uint8_t>{rPad > 0U, 0U, rPad, 0U});
}

static __aicore__ __attribute__((noinline, cold, unused)) void CopyUbToGmPadCold(
    GM_ADDR dst, uint64_t gmOff, uint32_t ubOff, uint32_t ubCap, uint32_t nBytes)
{
    GlobalTensor<uint8_t> dstGm;
    dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(dst));
    DataCopyPad(dstGm[gmOff], BindUb<uint8_t>(ubOff, ubCap), DataCopyExtParams{1U, nBytes, 0U, 0U, 0U});
}

__aicore__ inline __attribute__((always_inline)) void CopyGmToUbFast(
    uint32_t ubOff, uint32_t ubCap, GM_ADDR src, uint64_t gmOff, uint32_t nBytes)
{
    if (__builtin_expect(((gmOff | static_cast<uint64_t>(nBytes)) & 31ULL) == 0ULL, 1)) {
        GlobalTensor<uint8_t> srcGm;
        srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(src));
        DataCopy(
            BindUb<uint8_t>(ubOff, ubCap), srcGm[gmOff],
            DataCopyParams{1U, static_cast<uint16_t>(nBytes >> 5U), 0U, 0U});
    } else {
        CopyGmToUbPadCold(ubOff, ubCap, src, gmOff, nBytes);
    }
}

__aicore__ inline __attribute__((always_inline)) void CopyGmToUbPairFast(
    uint32_t ubA, uint32_t ubB, uint32_t ubCap, GM_ADDR a, GM_ADDR b, uint64_t gmOff, uint32_t nBytes)
{
    CopyGmToUbFast(ubA, ubCap, a, gmOff, nBytes);
    CopyGmToUbFast(ubB, ubCap, b, gmOff, nBytes);
}

__aicore__ inline __attribute__((always_inline)) void CopyUbToGmFast(
    GM_ADDR dst, uint64_t gmOff, uint32_t ubOff, uint32_t ubCap, uint32_t nBytes)
{
    if (__builtin_expect(((gmOff | static_cast<uint64_t>(nBytes)) & 31ULL) == 0ULL, 1)) {
        GlobalTensor<uint8_t> dstGm;
        dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(dst));
        DataCopy(
            dstGm[gmOff], BindUb<uint8_t>(ubOff, ubCap),
            DataCopyParams{1U, static_cast<uint16_t>(nBytes >> 5U), 0U, 0U});
    } else {
        CopyUbToGmPadCold(dst, gmOff, ubOff, ubCap, nBytes);
    }
}

__aicore__ inline __attribute__((always_inline)) void CopyGmToUbSplitFast(
    uint32_t ubOff, const GlobalTensor<uint8_t>& gm, uint64_t gmOff, uint32_t bytes, uint32_t fallbackCap)
{
    if (__builtin_expect((gmOff & 31ULL) == 0ULL, 1)) {
        const uint32_t aligned = bytes & ~31U;
        const uint32_t rem = bytes & 31U;
        if (__builtin_expect(aligned > 0U, 1)) {
            DataCopy(
                BindUb<uint8_t>(ubOff, aligned), gm[gmOff],
                DataCopyParams{1U, static_cast<uint16_t>(aligned >> 5U), 0U, 0U});
        }
        if (__builtin_expect(rem > 0U, 0)) {
            const uint8_t rPad = static_cast<uint8_t>(32U - rem);
            DataCopyPad(
                BindUb<uint8_t>(ubOff + aligned, 32U), gm[gmOff + aligned], DataCopyExtParams{1U, rem, 0U, 0U, 0U},
                DataCopyPadExtParams<uint8_t>{true, 0U, rPad, static_cast<uint8_t>(0U)});
        }
    } else {
        const uint8_t rPad = static_cast<uint8_t>((32U - (bytes & 31U)) & 31U);
        DataCopyPad(
            BindUb<uint8_t>(ubOff, fallbackCap), gm[gmOff], DataCopyExtParams{1U, bytes, 0U, 0U, 0U},
            DataCopyPadExtParams<uint8_t>{rPad > 0U, 0U, rPad, static_cast<uint8_t>(0U)});
    }
}

__aicore__ inline __attribute__((always_inline)) void CopyUbToGmSplitFast(
    const GlobalTensor<uint8_t>& gm, uint64_t gmOff, uint32_t ubOff, uint32_t bytes, uint32_t fallbackCap)
{
    if (__builtin_expect((gmOff & 31ULL) == 0ULL, 1)) {
        const uint32_t aligned = bytes & ~31U;
        const uint32_t rem = bytes & 31U;
        if (__builtin_expect(aligned > 0U, 1)) {
            DataCopy(
                gm[gmOff], BindUb<uint8_t>(ubOff, aligned),
                DataCopyParams{1U, static_cast<uint16_t>(aligned >> 5U), 0U, 0U});
        }
        if (__builtin_expect(rem > 0U, 0)) {
            DataCopyPad(
                gm[gmOff + aligned], BindUb<uint8_t>(ubOff + aligned, 32U), DataCopyExtParams{1U, rem, 0U, 0U, 0U});
        }
    } else {
        DataCopyPad(gm[gmOff], BindUb<uint8_t>(ubOff, fallbackCap), DataCopyExtParams{1U, bytes, 0U, 0U, 0U});
    }
}

__aicore__ inline __attribute__((always_inline)) void VCopy1(
    uint32_t dst, uint32_t src, uint8_t reps, uint16_t dRepSt = 8U, uint16_t sRepSt = 8U)
{
    const uint32_t dE = (static_cast<uint32_t>(reps - 1U) * dRepSt + 8U) * 16U;
    const uint32_t sE = (static_cast<uint32_t>(reps - 1U) * sRepSt + 8U) * 16U;
    Copy<uint16_t, false>(
        BindUb<uint16_t>(dst, dE), BindUb<uint16_t>(src, sE), 128ULL, reps, CopyRepeatParams{1U, 1U, dRepSt, sRepSt});
}

__aicore__ inline __attribute__((always_inline)) void CopyUbBytesVec(uint32_t dst, uint32_t src, uint32_t bytes)
{
    VCopy1(dst, src, static_cast<uint8_t>(bytes >> 8U), 8U, 8U);
}

__aicore__ inline __attribute__((always_inline)) void CopyUbBytesDc(uint32_t dstOff, uint32_t srcOff, uint32_t bytes)
{
    if (bytes == 0U) {
        return;
    }
    DataCopy(BindUb<uint8_t>(dstOff, bytes), BindUb<uint8_t>(srcOff, bytes), bytes);
}

__aicore__ inline __attribute__((always_inline)) void OaVec(
    uint32_t p0, uint32_t p1, uint32_t a, uint32_t b, uint8_t reps)
{
    const uint32_t el = static_cast<uint32_t>(reps) << 7U;
    const BinaryRepeatParams b1{1U, 1U, 1U, 8U, 8U, 8U};
    Or<uint16_t, false>(
        BindUb<uint16_t>(p0, el), BindUb<uint16_t>(a, el), BindUb<uint16_t>(b, el), MASK_PLACEHOLDER, reps, b1);
    And<uint16_t, false>(
        BindUb<uint16_t>(p1, el), BindUb<uint16_t>(a, el), BindUb<uint16_t>(b, el), MASK_PLACEHOLDER, reps, b1);
}

__aicore__ inline __attribute__((always_inline)) void SubVec(uint32_t dst, uint32_t p0, uint32_t p1, uint8_t reps)
{
    const uint32_t el = static_cast<uint32_t>(reps) << 7U;
    const BinaryRepeatParams b1{1U, 1U, 1U, 8U, 8U, 8U};
    Sub<int16_t, false>(
        BindUb<int16_t>(dst, el), BindUb<int16_t>(p0, el), BindUb<int16_t>(p1, el), MASK_PLACEHOLDER, reps, b1);
}

__aicore__ inline __attribute__((always_inline)) void AddVecI16(uint32_t dst, uint32_t a, uint32_t b, uint8_t reps)
{
    const uint32_t el = static_cast<uint32_t>(reps) << 7U;
    const BinaryRepeatParams b1{1U, 1U, 1U, 8U, 8U, 8U};
    Add<int16_t, false>(
        BindUb<int16_t>(dst, el), BindUb<int16_t>(a, el), BindUb<int16_t>(b, el), MASK_PLACEHOLDER, reps, b1);
}

__aicore__ inline __attribute__((always_inline)) void AndVecU16(uint32_t dst, uint32_t a, uint32_t b, uint8_t reps)
{
    const uint32_t el = static_cast<uint32_t>(reps) << 7U;
    const BinaryRepeatParams b1{1U, 1U, 1U, 8U, 8U, 8U};
    And<uint16_t, false>(
        BindUb<uint16_t>(dst, el), BindUb<uint16_t>(a, el), BindUb<uint16_t>(b, el), MASK_PLACEHOLDER, reps, b1);
}

template <uint32_t SRC_PAR>
__aicore__ inline __attribute__((always_inline)) void And0rrEven(
    uint32_t dstOff, uint32_t srcOff, uint32_t maskBase512, uint32_t evSpan, uint8_t evU8)
{
    const BinaryRepeatParams b2{1U, 1U, 1U, 16U, 16U, 0U};
    And<uint16_t, false>(
        BindUb<uint16_t>(dstOff, evSpan), BindUb<uint16_t>(srcOff, evSpan),
        BindUb<uint16_t>(maskBase512 + (SRC_PAR ^ 256U), 128U), MASK_PLACEHOLDER, evU8, b2);
}

template <uint32_t SRC_PAR>
__aicore__ inline __attribute__((always_inline)) void And0rrOdd(
    uint32_t dstOff, uint32_t srcOff, uint32_t maskBase512, uint32_t odSpan, uint8_t odU8)
{
    const BinaryRepeatParams b2{1U, 1U, 1U, 16U, 16U, 0U};
    And<uint16_t, false>(
        BindUb<uint16_t>(dstOff + 256U, odSpan), BindUb<uint16_t>(srcOff + 256U, odSpan),
        BindUb<uint16_t>(maskBase512 + SRC_PAR, 128U), MASK_PLACEHOLDER, odU8, b2);
}

template <bool SRC_P0>
__aicore__ inline __attribute__((always_inline)) void AndOppMask512(
    uint32_t dstOff, uint32_t srcOff, uint32_t maskBase512, uint32_t halfSpan, uint8_t rHalf)
{
    const BinaryRepeatParams b2{1U, 1U, 1U, 16U, 16U, 0U};
    const uint32_t mEvenOff = maskBase512 + (SRC_P0 ? 256U : 0U);
    const uint32_t mOddOff = maskBase512 + (SRC_P0 ? 0U : 256U);
    And<uint16_t, false>(
        BindUb<uint16_t>(dstOff, halfSpan), BindUb<uint16_t>(srcOff, halfSpan), BindUb<uint16_t>(mEvenOff, 128U),
        MASK_PLACEHOLDER, rHalf, b2);
    And<uint16_t, false>(
        BindUb<uint16_t>(dstOff + 256U, halfSpan), BindUb<uint16_t>(srcOff + 256U, halfSpan),
        BindUb<uint16_t>(mOddOff, 128U), MASK_PLACEHOLDER, rHalf, b2);
}

#endif // !defined(__DAV_C220_CUBE__)

} // namespace Gf2kKernel

#endif
