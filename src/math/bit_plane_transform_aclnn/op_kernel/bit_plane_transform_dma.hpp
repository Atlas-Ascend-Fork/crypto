/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BIT_PLANE_TRANSFORM_DMA_HPP
#define BIT_PLANE_TRANSFORM_DMA_HPP

#include "bit_plane_transform_common.h"

#if !defined(__DAV_C220_CUBE__)

namespace NsBitPlaneTransform {

static BPT_COLD_NOINLINE __aicore__ inline void CopyGmToUbNoPadSplitCold(
    uint32_t ubOff, uint32_t ubBytes, const GlobalTensor<uint8_t>& srcGm, uint64_t gmOff, uint32_t validBytes)
{
    if (validBytes == 0U) {
        return;
    }
    const uint32_t alignedBytes = validBytes & ~31U;
    const uint32_t remBytes = validBytes & 31U;
    if (alignedBytes > 0U && ((gmOff & 31ULL) == 0ULL)) {
        LocalTensor<uint8_t> alignedUb = BindUb<uint8_t>(ubOff, alignedBytes);
        DataCopy(alignedUb, srcGm[gmOff], DataCopyParams{1U, static_cast<uint16_t>(alignedBytes >> 5U), 0U, 0U});
        if (remBytes > 0U) {
            LocalTensor<uint8_t> tailUb = BindUb<uint8_t>(ubOff + alignedBytes, 32U);
            DataCopyPad(
                tailUb, srcGm[gmOff + alignedBytes], DataCopyExtParams{1U, remBytes, 0U, 0U, 0U},
                DataCopyPadExtParams<uint8_t>{false, 0U, 0U, 0U});
        }
        return;
    }
    LocalTensor<uint8_t> dstUb = BindUb<uint8_t>(ubOff, ubBytes);
    DataCopyPad(
        dstUb, srcGm[gmOff], DataCopyExtParams{1U, validBytes, 0U, 0U, 0U},
        DataCopyPadExtParams<uint8_t>{false, 0U, 0U, 0U});
}

static BPT_COLD_NOINLINE __aicore__ inline void CopyUbToGmSplitCold(
    const GlobalTensor<uint8_t>& dstGm, uint64_t gmOff, uint32_t ubOff, uint32_t ubBytes, uint32_t validBytes)
{
    if (validBytes == 0U) {
        return;
    }
    const uint32_t alignedBytes = validBytes & ~31U;
    const uint32_t remBytes = validBytes & 31U;
    if (alignedBytes > 0U && ((gmOff & 31ULL) == 0ULL)) {
        LocalTensor<uint8_t> alignedUb = BindUb<uint8_t>(ubOff, alignedBytes);
        DataCopy(dstGm[gmOff], alignedUb, DataCopyParams{1U, static_cast<uint16_t>(alignedBytes >> 5U), 0U, 0U});
        if (remBytes > 0U) {
            LocalTensor<uint8_t> tailUb = BindUb<uint8_t>(ubOff + alignedBytes, 32U);
            DataCopyPad(dstGm[gmOff + alignedBytes], tailUb, DataCopyExtParams{1U, remBytes, 0U, 0U, 0U});
        }
        return;
    }
    LocalTensor<uint8_t> srcUb = BindUb<uint8_t>(ubOff, ubBytes);
    DataCopyPad(dstGm[gmOff], srcUb, DataCopyExtParams{1U, validBytes, 0U, 0U, 0U});
}

static BPT_COLD_NOINLINE __aicore__ inline void CopyGmToUbNoPadPipeCold(
    uint32_t ubOff, uint32_t ubBytes, const GlobalTensor<uint8_t>& srcGm, uint64_t gmOff, uint32_t validBytes)
{
    if (validBytes == 0U) {
        return;
    }
    LocalTensor<uint8_t> dstUb = BindUb<uint8_t>(ubOff, ubBytes);
    if (((gmOff | static_cast<uint64_t>(validBytes)) & 31ULL) == 0ULL) {
        DataCopy(dstUb, srcGm[gmOff], DataCopyParams{1U, static_cast<uint16_t>(validBytes >> 5U), 0U, 0U});
        return;
    }
    DataCopyExtParams ext{1U, validBytes, 0U, 0U, 0U};
    DataCopyPadExtParams<uint8_t> pad{false, 0U, 0U, 0U};
    DataCopyPad(dstUb, srcGm[gmOff], ext, pad);
}

static BPT_COLD_NOINLINE __aicore__ inline void CopyUbToGmPadCold(
    const GlobalTensor<uint8_t>& dstGm, uint64_t gmOff, uint32_t ubOff, uint32_t ubBytes, uint32_t validBytes)
{
    if (validBytes == 0U) {
        return;
    }
    LocalTensor<uint8_t> srcUb = BindUb<uint8_t>(ubOff, ubBytes);
    if (((gmOff | static_cast<uint64_t>(validBytes)) & 31ULL) == 0ULL) {
        DataCopy(dstGm[gmOff], srcUb, DataCopyParams{1U, static_cast<uint16_t>(validBytes >> 5U), 0U, 0U});
        return;
    }
    DataCopyExtParams ext{1U, validBytes, 0U, 0U, 0U};
    DataCopyPad(dstGm[gmOff], srcUb, ext);
}

static __aicore__ inline void ZeroTailSubBlock(uint64_t ubBase, uint32_t inOff, uint32_t& curOff, uint32_t fullBytes)
{
    if ((curOff & 31U) == 0U || curOff >= fullBytes) {
        return;
    }
    const uint32_t blkStart = curOff & ~31U;
    const uint32_t blkEnd = ((blkStart + 32U) < fullBytes) ? (blkStart + 32U) : fullBytes;
    const uint32_t startEl = (curOff - blkStart) >> 1U;
    const uint32_t cntEl = (blkEnd - curOff) >> 1U;
    const uint64_t mLo = ((1ULL << cntEl) - 1ULL) << startEl;
    set_vector_mask(0ULL, mLo);
    vector_dup(
        reinterpret_cast<__ubuf__ uint16_t*>(ubBase + static_cast<uint64_t>(inOff + blkStart)),
        static_cast<uint16_t>(0U), 1U, 1U, 1U, 8U, 0U);
    set_vector_mask(~0ULL, ~0ULL);
    curOff = blkEnd;
}

static __aicore__ inline void ZeroTailAlignedRange(uint64_t ubBase, uint32_t baseOff, uint32_t remZero)
{
    const uint32_t full256 = remZero >> 8U;
    const uint32_t tailRem = remZero & 255U;
    if (full256 > 0U) {
        vector_dup(
            reinterpret_cast<__ubuf__ uint16_t*>(ubBase + static_cast<uint64_t>(baseOff)), static_cast<uint16_t>(0U),
            static_cast<uint8_t>(full256), 1U, 1U, 8U, 0U);
    }
    if (tailRem > 0U) {
        const uint32_t elems = tailRem >> 1U;
        const uint64_t mLo = (elems >= 64U) ? ~0ULL : ((1ULL << elems) - 1ULL);
        const uint64_t mHi = (elems > 64U) ? ((1ULL << (elems - 64U)) - 1ULL) : 0ULL;
        set_vector_mask(mHi, mLo);
        vector_dup(
            reinterpret_cast<__ubuf__ uint16_t*>(ubBase + static_cast<uint64_t>(baseOff + full256 * 256U)),
            static_cast<uint16_t>(0U), 1U, 1U, 1U, 8U, 0U);
        set_vector_mask(~0ULL, ~0ULL);
    }
}

static BPT_COLD_NOINLINE __aicore__ inline void ZeroTailPaddingFullPipeCold(
    uint32_t inOff, uint32_t validBytes, uint32_t fullBytes)
{
    if (validBytes >= fullBytes) {
        return;
    }
    SetMaskNorm();
    set_vector_mask(~0ULL, ~0ULL);
    const uint64_t ubBase = UbPhyBase();
    uint32_t curOff = validBytes;
    if ((curOff & 1U) != 0U) {
        PipeBarrier<PIPE_ALL>();
        reinterpret_cast<__ubuf__ uint8_t*>(ubBase + static_cast<uint64_t>(inOff + curOff))[0] = 0U;
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        curOff += 1U;
    }
    ZeroTailSubBlock(ubBase, inOff, curOff, fullBytes);
    if (curOff < fullBytes) {
        ZeroTailAlignedRange(ubBase, inOff + curOff, fullBytes - curOff);
    }
    PipeBarrier<PIPE_V>();
}

static __aicore__ inline void LoadColdScalarChunk(
    const GlobalTensor<uint8_t>& xGm, __ubuf__ uint8_t* inPtr, uint32_t inOff, uint64_t gmOff, uint32_t fullBytes,
    uint32_t validBytes, bool partialFwd)
{
    if (partialFwd) {
        CopyGmToUbNoPadPipeCold(inOff, fullBytes, xGm, gmOff, validBytes);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        for (uint32_t i = validBytes; i < fullBytes; ++i) {
            inPtr[i] = 0U;
        }
        return;
    }
    LocalTensor<uint8_t> inUb = BindUb<uint8_t>(inOff, fullBytes);
    DataCopy(inUb, xGm[gmOff], DataCopyParams{1U, static_cast<uint16_t>(fullBytes >> 5U), 0U, 0U});
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
}

static BPT_COLD_NOINLINE __aicore__ inline void RunColdScalarGeneral(
    GM_ADDR x, GM_ADDR y, uint32_t gBegin, uint32_t myGroups, uint32_t validRows, uint32_t totalGroups, uint32_t cVal,
    bool isInv)
{
    const uint32_t groupBytes = 32U * cVal;
    const uint32_t maxChunkG = SafeDivU32Dev(29696U, groupBytes);
    const uint64_t ubBase = UbPhyBase();
    constexpr uint32_t kInOff = 256U;
    constexpr uint32_t kOutOff = 131072U;
    __ubuf__ uint8_t* inPtr = reinterpret_cast<__ubuf__ uint8_t*>(ubBase + static_cast<uint64_t>(kInOff));
    __ubuf__ uint8_t* outPtr = reinterpret_cast<__ubuf__ uint8_t*>(ubBase + static_cast<uint64_t>(kOutOff));

    GlobalTensor<uint8_t> xGm;
    GlobalTensor<uint8_t> yGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(x));
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(y));

    uint32_t done = 0U;
    while (done < myGroups) {
        const uint32_t rem = myGroups - done;
        const uint32_t curG = (rem > maxChunkG) ? maxChunkG : rem;
        const uint32_t curBegin = gBegin + done;
        const uint32_t fullBytes = curG * groupBytes;
        const uint64_t gmOff = static_cast<uint64_t>(curBegin) * static_cast<uint64_t>(groupBytes);
        const bool isPartialLast = ((validRows & 31U) != 0U) && (curBegin + curG == totalGroups);
        const uint32_t validBytes = isPartialLast ? ((validRows - curBegin * 32U) * cVal) : fullBytes;

        if (done > 0U) {
            PipeBarrier<PIPE_ALL>();
        }
        LoadColdScalarChunk(xGm, inPtr, kInOff, gmOff, fullBytes, validBytes, !isInv && isPartialLast);
        for (uint32_t g = 0U; g < curG; ++g) {
            TransformScalarGroup(outPtr, inPtr, g * groupBytes, cVal, isInv);
        }
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);

        if (isInv && isPartialLast) {
            CopyUbToGmPadCold(yGm, gmOff, kOutOff, fullBytes, validBytes);
        } else {
            LocalTensor<uint8_t> outUb = BindUb<uint8_t>(kOutOff, fullBytes);
            DataCopy(yGm[gmOff], outUb, DataCopyParams{1U, static_cast<uint16_t>(fullBytes >> 5U), 0U, 0U});
        }
        done += curG;
    }
}

} // namespace NsBitPlaneTransform

#endif // !defined(__DAV_C220_CUBE__)

#endif // BIT_PLANE_TRANSFORM_DMA_HPP
