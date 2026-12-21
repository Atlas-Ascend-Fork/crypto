/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BIT_PLANE_TRANSFORM_TINY_HPP
#define BIT_PLANE_TRANSFORM_TINY_HPP

#include "bit_plane_transform_common.h"

#if !defined(__DAV_C220_CUBE__)

namespace NsBitPlaneTransform {

static constexpr uint32_t kTinyC0UbOff = 16384U;

static __aicore__ inline void BindTinyGlobalPair(
    GM_ADDR x, GM_ADDR y, GlobalTensor<uint8_t>& xGm, GlobalTensor<uint8_t>& yGm)
{
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(x));
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(y));
}

static __aicore__ inline void PackTinyTransC1Group(__ubuf__ uint64_t* gU64)
{
    uint64_t t0 = gU64[0];
    uint64_t t1 = gU64[1];
    uint64_t t2 = gU64[2];
    uint64_t t3 = gU64[3];
    PackTinyC1Words(t0, t1, t2, t3);
    gU64[0] = t0;
    gU64[1] = t1;
    gU64[2] = t2;
    gU64[3] = t3;
}

static BPT_COLD_NOINLINE __aicore__ inline void RunTinyTransC1General(
    GM_ADDR x, GM_ADDR y, uint32_t validRows, uint32_t totalGroups)
{
    GlobalTensor<uint8_t> xGm;
    GlobalTensor<uint8_t> yGm;
    BindTinyGlobalPair(x, y, xGm, yGm);
    LocalTensor<uint8_t> ubBuf = BindUb<uint8_t>(0U, totalGroups * 32U);
    if (validRows > 0U) {
        DataCopyPad(
            ubBuf, xGm, DataCopyExtParams{1U, validRows, 0U, 0U, 0U}, DataCopyPadExtParams<uint8_t>{false, 0U, 0U, 0U});
    }
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    __ubuf__ uint8_t* ptr = reinterpret_cast<__ubuf__ uint8_t*>(ubBuf.GetPhyAddr());
    for (uint32_t g = 0U; g < totalGroups; ++g) {
        __ubuf__ uint64_t* gU64 = reinterpret_cast<__ubuf__ uint64_t*>(ptr + g * 32U);
        const uint32_t remRows = (validRows > g * 32U) ? (validRows - g * 32U) : 0U;
        for (uint32_t r = remRows; r < 32U; ++r) {
            ptr[g * 32U + r] = 0U;
        }
        PackTinyTransC1Group(gU64);
    }
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    DataCopy(yGm, ubBuf, DataCopyParams{1U, static_cast<uint16_t>(totalGroups), 0U, 0U});
}

static BPT_COLD_NOINLINE __aicore__ inline void PackTinyTransC1Group1Cold(__ubuf__ uint8_t* ptr, uint32_t rem1)
{
    for (uint32_t r = rem1; r < 32U; ++r) {
        ptr[32U + r] = 0U;
    }
    PackTinyTransC1Group(reinterpret_cast<__ubuf__ uint64_t*>(ptr + 32U));
}

static BPT_COLD_NOINLINE __aicore__ inline void RunTinyInvC1Multi(
    GM_ADDR x, GM_ADDR y, uint32_t validRows, uint32_t totalGroups)
{
    GlobalTensor<uint8_t> xGm;
    GlobalTensor<uint8_t> yGm;
    BindTinyGlobalPair(x, y, xGm, yGm);
    LocalTensor<uint8_t> inUb = BindUb<uint8_t>(0U, totalGroups * 32U);
    LocalTensor<uint8_t> outUb = BindUb<uint8_t>(256U, totalGroups * 32U);
    DataCopy(inUb, xGm, DataCopyParams{1U, static_cast<uint16_t>(totalGroups), 0U, 0U});
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    __ubuf__ uint8_t* inPtr = reinterpret_cast<__ubuf__ uint8_t*>(inUb.GetPhyAddr());
    __ubuf__ uint8_t* outPtr = reinterpret_cast<__ubuf__ uint8_t*>(outUb.GetPhyAddr());
    for (uint32_t g = 0U; g < totalGroups; ++g) {
        __ubuf__ uint32_t* gInU32 = reinterpret_cast<__ubuf__ uint32_t*>(inPtr + g * 32U);
        __ubuf__ uint64_t* gOutU64 = reinterpret_cast<__ubuf__ uint64_t*>(outPtr + g * 32U);
        for (uint32_t d = 0U; d < 4U; ++d) {
            gOutU64[d] = TransposeBit8x8U64(Pack8BytesFromU32(gInU32, d * 8U));
        }
    }
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    DataCopyPad(yGm, outUb, DataCopyExtParams{1U, validRows, 0U, 0U, 0U});
}

__aicore__ inline bool StartTinyTransC1(GM_ADDR x)
{
    const uint64_t xAddr = reinterpret_cast<uint64_t>(x);
    const bool c0Safe = ((xAddr & 31ULL) == 0ULL) && ((xAddr & 4095ULL) <= 4032ULL);
    if (__builtin_expect(c0Safe, 1)) {
        GlobalTensor<uint8_t> xGm;
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(x));
        LocalTensor<uint8_t> ubBuf = BindUb<uint8_t>(kTinyC0UbOff, 64U);
        DataCopy(ubBuf, xGm, DataCopyParams{1U, 2U, 0U, 0U});
        SetFlag<HardEvent::MTE2_S>(EVENT_ID3);
        ICachePreLoad(1);
    }
    return c0Safe;
}

__aicore__ inline void FinishTinyTransC1(GM_ADDR x, GM_ADDR y, bool c0Safe, uint32_t validRows, uint32_t totalGroups)
{
    GlobalTensor<uint8_t> yGm;
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(y));
    if (__builtin_expect(c0Safe, 1)) {
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID3);
    }
    if (__builtin_expect(totalGroups == 0U, 0)) {
        return;
    }
    if (__builtin_expect(!c0Safe || totalGroups != 2U, 0)) {
        RunTinyTransC1General(x, y, validRows, totalGroups);
        return;
    }

    LocalTensor<uint8_t> ubBuf = BindUb<uint8_t>(kTinyC0UbOff, 64U);
    __ubuf__ uint8_t* ptr = reinterpret_cast<__ubuf__ uint8_t*>(ubBuf.GetPhyAddr());
    PackTinyTransC1Group(reinterpret_cast<__ubuf__ uint64_t*>(ptr));

    const uint32_t rem1 = validRows - 32U;
    if (__builtin_expect(rem1 == 1U, 1)) {
        PackTinyC1SingleRowByte(reinterpret_cast<__ubuf__ uint64_t*>(ptr + 32U), ptr[32U]);
    } else {
        PackTinyTransC1Group1Cold(ptr, rem1);
    }

    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    DataCopy(yGm, ubBuf, DataCopyParams{1U, 2U, 0U, 0U});
}

template <typename TilingPtr>
__aicore__ inline void RunTinyInvC1Overlap(GM_ADDR x, GM_ADDR y, TilingPtr td)
{
#if defined(ASCENDC_CPU_DEBUG)
    const uint32_t validRows = td->validRows;
    const uint32_t totalGroups = td->totalGroups;
    if (totalGroups == 0U || validRows == 0U) {
        return;
    }
#endif
    GlobalTensor<uint8_t> xGm;
    GlobalTensor<uint8_t> yGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(x));
    LocalTensor<uint8_t> ubBuf = BindUb<uint8_t>(0U, 32U);
    DataCopy(ubBuf, xGm, DataCopyParams{1U, 1U, 0U, 0U});
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    ICachePreLoad(1);
#if !defined(ASCENDC_CPU_DEBUG)
    const uint32_t validRows = td->validRows;
    const uint32_t totalGroups = td->totalGroups;
#endif
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(y));
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

    if (__builtin_expect(totalGroups == 0U || validRows == 0U, 0)) {
        return;
    }
    if (__builtin_expect(validRows != 1U, 0)) {
        RunTinyInvC1Multi(x, y, validRows, totalGroups);
        return;
    }

    __ubuf__ uint8_t* ptr = reinterpret_cast<__ubuf__ uint8_t*>(ubBuf.GetPhyAddr());
    __ubuf__ uint64_t* qIn = reinterpret_cast<__ubuf__ uint64_t*>(ptr);
    ptr[0] = UnpackTinyC1Row0Words(qIn[0], qIn[1], qIn[2], qIn[3]);

    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    DataCopyPad(yGm, ubBuf, DataCopyExtParams{1U, 1U, 0U, 0U, 0U});
}

template <typename TilingPtr>
__aicore__ inline void RunTinyInvC4Overlap(GM_ADDR x, GM_ADDR y, TilingPtr td)
{
#if defined(ASCENDC_CPU_DEBUG)
    const uint32_t validRows = td->validRows;
    if (validRows == 0U) {
        return;
    }
#endif
    GlobalTensor<uint8_t> xGm;
    GlobalTensor<uint8_t> yGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(x));
    LocalTensor<uint8_t> ubBuf = BindUb<uint8_t>(0U, 128U);
    DataCopy(ubBuf, xGm, DataCopyParams{1U, 4U, 0U, 0U});
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    ICachePreLoad(1);
#if !defined(ASCENDC_CPU_DEBUG)
    const uint32_t validRows = td->validRows;
#endif
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(y));
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

    __ubuf__ uint64_t* u64Ptr = reinterpret_cast<__ubuf__ uint64_t*>(ubBuf.GetPhyAddr());
    Transpose32x32U64(u64Ptr, u64Ptr);

    if (__builtin_expect(validRows == 0U, 0)) {
        return;
    }

    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    DataCopyPad(yGm, ubBuf, DataCopyExtParams{1U, validRows * 4U, 0U, 0U, 0U});
}

} // namespace NsBitPlaneTransform

#endif // !defined(__DAV_C220_CUBE__)

#endif // BIT_PLANE_TRANSFORM_TINY_HPP
