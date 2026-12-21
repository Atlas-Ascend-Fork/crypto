/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GF2K_MUL_SQUARE_MUL128_SB8_REC_HPP
#define GF2K_MUL_SQUARE_MUL128_SB8_REC_HPP

#include "gf2k_mul_square_mul128_sb8_kara32.hpp"

namespace Gf2kKernel {

#if !defined(__DAV_C220_CUBE__)

static __aicore__ __attribute__((noinline, unused)) void Rec64(
    uint32_t p0Lo, uint32_t p0Hi, uint32_t p2Lo, uint32_t p2Hi, uint32_t dstMode)
{
    constexpr uint32_t kMB0 = Layout2048::kMB0;
    constexpr uint32_t kMB1 = Layout2048::kMB1;
    constexpr uint32_t kMB2 = Layout2048::kMB2;
    const uint32_t p1Lo = kMB1 + ((dstMode == 2U) ? 256U : 0U);
    const uint32_t p1Hi = kMB1 + ((dstMode == 2U) ? 8704U : 8448U);
    const uint32_t tDst = (dstMode == 2U) ? (kMB2 + 17152U) : p0Hi;

    OaVec(kMB2, kMB2 + 8448U, p0Lo, p1Lo, 32U);
    OaVec(kMB0, kMB0 + 8448U, p2Hi, p1Hi, 32U);
    OaVec(kMB1 + 17152U, kMB1 + 25600U, p2Lo, p0Hi, 32U);
    PipeBarrier<PIPE_V>();

    SubVec(kMB1 + 34816U, kMB2, kMB2 + 8448U, 32U);
    SubVec(kMB1 + 43008U, kMB0, kMB0 + 8448U, 32U);
    SubVec(tDst, kMB1 + 17152U, kMB1 + 25600U, 32U);
    CopyUbBytesVec(kMB1, p0Lo, 8192U);
    PipeBarrier<PIPE_V>();

    OaVec(kMB0, kMB0 + 8448U, kMB1 + 34816U, tDst, 32U);
    OaVec(kMB0 + 16896U, kMB0 + 25344U, kMB1 + 43008U, tDst, 32U);
    CopyUbBytesVec(kMB1 + 24576U, p2Hi, 8192U);
    PipeBarrier<PIPE_V>();

    SubVec(kMB1 + 8192U, kMB0, kMB0 + 8448U, 32U);
    SubVec(kMB1 + 16384U, kMB0 + 16896U, kMB0 + 25344U, 32U);
    PipeBarrier<PIPE_V>();

    if (dstMode == 1U) {
        CopyUbBytesVec(kMB0, kMB1, 4096U);
        CopyUbBytesVec(Layout2048::kB2, kMB1 + 4096U, 8192U);
        CopyUbBytesVec(Layout2048::kB3Lo, kMB1 + 12288U, 4096U);
        CopyUbBytesVec(kMB2, kMB1 + 16384U, 4096U);
        CopyUbBytesVec(Layout2048::kA2, kMB1 + 20480U, 8192U);
        CopyUbBytesVec(Layout2048::kA3Lo, kMB1 + 28672U, 4096U);
        PipeBarrier<PIPE_V>();
        CopyUbBytesVec(Layout2048::kB3Hi, kMB0, 4096U);
        CopyUbBytesVec(Layout2048::kA3Hi, kMB2, 4096U);
        PipeBarrier<PIPE_V>();
    }
}

struct L0RecSlots {
    static constexpr uint32_t kP0Lo = Layout2048::kMB0;
    static constexpr uint32_t kP0Hi = Layout2048::kMB0 + 16384U;
    static constexpr uint32_t kP2Hi = Layout2048::kMB0 + 32768U;
    static constexpr uint32_t kP1Lo = Layout2048::kMB2 + 256U;
    static constexpr uint32_t kP1Hi = Layout2048::kMB2 + 16640U;
    static constexpr uint32_t kP2Lo = Layout2048::kMB2 + 33024U;
    static constexpr uint32_t kH121 = Layout2048::kH0 + 121U * 256U;
    static constexpr uint32_t kH126 = Layout2048::kH0 + 126U * 256U;
    static constexpr uint32_t kSA = Layout2048::kMB1 + 32768U;
    static constexpr uint32_t kSB = Layout2048::kMB1 + 35072U;
    static constexpr uint32_t kP01 = Layout2048::kMB1 + 37376U;
    static constexpr uint32_t kSC = Layout2048::kMB1 + 39680U;
    static constexpr uint32_t kDel = Layout2048::kMB1 + 41216U;
};

__aicore__ inline __attribute__((always_inline)) void L0RecGatherAndCombine(
    GM_ADDR cGm, uint64_t tileCByteOff, uint32_t doRed87, uint32_t fromUb)
{
    using S = L0RecSlots;
    constexpr uint32_t kMB0 = Layout2048::kMB0;
    constexpr uint32_t kMB1 = Layout2048::kMB1;

    if (fromUb == 0U) {
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        Sb8CopyGmToUb(kMB0, cGm, tileCByteOff, 32768U);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if ((doRed87 & 2U) != 0U) {
            ICachePreLoad(2);
        }
        CopyUbBytesVec(S::kP1Lo, kMB1, 16384U);
        CopyUbBytesVec(S::kP1Hi, kMB1 + 16384U, 16384U);
        CopyUbBytesVec(S::kP2Lo, Layout2048::kB3Hi, 4096U);
        CopyUbBytesVec(S::kP2Lo + 4096U, Layout2048::kB2, 8192U);
        CopyUbBytesVec(S::kP2Lo + 12288U, Layout2048::kB3Lo, 4096U);
        CopyUbBytesVec(S::kP2Hi, Layout2048::kA3Hi, 4096U);
        CopyUbBytesVec(S::kP2Hi + 4096U, Layout2048::kA2, 8192U);
        CopyUbBytesVec(S::kP2Hi + 12288U, Layout2048::kA3Lo, 4096U);
        PipeBarrier<PIPE_V>();
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }

    for (uint32_t c = 0U; c < 2U; ++c) {
        const uint32_t off = c * 8192U;
        OaVec(kMB1, kMB1 + 8448U, S::kP0Lo + off, S::kP1Lo + off, 32U);
        OaVec(kMB1 + 16896U, kMB1 + 25344U, S::kP2Hi + off, S::kP1Hi + off, 32U);
        OaVec(kMB1 + 33792U, kMB1 + 42240U, S::kP2Lo + off, S::kP0Hi + off, 32U);
        PipeBarrier<PIPE_V>();
        SubVec(S::kP1Lo + off, kMB1, kMB1 + 8448U, 32U);
        SubVec(S::kP1Hi + off, kMB1 + 16896U, kMB1 + 25344U, 32U);
        SubVec(S::kP0Hi + off, kMB1 + 33792U, kMB1 + 42240U, 32U);
        PipeBarrier<PIPE_V>();
    }
}

__aicore__ inline __attribute__((always_inline)) void L0RecFinalizeLoHi()
{
    using S = L0RecSlots;
    constexpr uint32_t kMB0 = Layout2048::kMB0;
    constexpr uint32_t kMB1 = Layout2048::kMB1;

    OaVec(kMB1 + 16384U, kMB1 + 24832U, S::kP1Lo, S::kP0Hi, 32U);
    OaVec(kMB1 + 33280U, kMB1 + 41728U, S::kP1Hi, S::kP0Hi, 32U);
    CopyUbBytesVec(Layout2048::kDLo, S::kP0Lo, 16384U);
    PipeBarrier<PIPE_V>();
    SubVec(kMB0, kMB1 + 16384U, kMB1 + 24832U, 32U);
    SubVec(kMB0 + 8192U, kMB1 + 33280U, kMB1 + 41728U, 32U);
    PipeBarrier<PIPE_V>();

    OaVec(kMB1 + 16384U, kMB1 + 24832U, S::kP1Lo + 8192U, S::kP0Hi + 8192U, 32U);
    OaVec(kMB1 + 33280U, kMB1 + 41728U, S::kP1Hi + 8192U, S::kP0Hi + 8192U, 32U);
    PipeBarrier<PIPE_V>();
    SubVec(kMB0 + 16384U, kMB1 + 16384U, kMB1 + 24832U, 32U);
    SubVec(Layout2048::kH0 + 8192U, kMB1 + 33280U, kMB1 + 41728U, 32U);
    CopyUbBytesVec(Layout2048::kH0, kMB0 + 8192U, 8192U);
    CopyUbBytesVec(Layout2048::kH0 + 16384U, S::kP2Hi, 16384U);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(Layout2048::kHPad, 1024U), 0U, MASK_PLACEHOLDER, 8U, 1U, 8U);
    PipeBarrier<PIPE_V>();

    CopyUbBytesVec(Layout2048::kDLo + 16384U, kMB0, 8192U);
    CopyUbBytesVec(Layout2048::kDLo + 24576U, kMB0 + 16384U, 8192U);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void Red87HalfHiPrep()
{
    using S = L0RecSlots;
    constexpr uint32_t kMB0 = Layout2048::kMB0;
    constexpr uint32_t kMB1 = Layout2048::kMB1;

    Duplicate<uint16_t, false>(BindUb<uint16_t>(S::kSA + 1536U, 256U), 0U, MASK_PLACEHOLDER, 2U, 1U, 8U);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(S::kSB, 128U), 0U, MASK_PLACEHOLDER, 1U, 1U, 8U);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(S::kSB + 1792U, 128U), 0U, MASK_PLACEHOLDER, 1U, 1U, 8U);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(S::kP01 + 1792U, 128U), 0U, MASK_PLACEHOLDER, 1U, 1U, 8U);
    Duplicate<uint16_t, false>(BindUb<uint16_t>(S::kDel + 3328U, 128U), 0U, MASK_PLACEHOLDER, 1U, 1U, 8U);
    CopyUbBytesVec(S::kSA + 256U, S::kH121 + 256U, 1280U);
    CopyUbBytesVec(S::kSB + 512U, S::kH121 + 256U, 1280U);
    CopyUbBytesVec(S::kSC + 256U, S::kH121 + 256U, 1024U);
    CopyUbBytesVec(S::kSC + 1280U, S::kH121, 256U);
    CopyUbBytesVec(S::kDel + 2048U, S::kH121 + 256U, 1280U);
    OaVec(kMB0 + 50176U, kMB0 + 50432U, S::kH121, S::kH126, 1U);
    OaVec(kMB0, kMB0 + 16640U, Layout2048::kDLo + 16384U, Layout2048::kH0 - 256U + 16384U, 64U);
    OaVec(kMB0 + 33280U, kMB0 + 41728U, Layout2048::kH0 + 16384U, Layout2048::kH0 - 1792U + 16384U, 32U);
    OaVec(kMB1 + 45056U, kMB1 + 53504U, Layout2048::kH0 + 24576U, Layout2048::kH0 - 1792U + 24576U, 32U);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void Red87HalfHiCombine()
{
    using S = L0RecSlots;
    constexpr uint32_t kMB0 = Layout2048::kMB0;
    constexpr uint32_t kMB1 = Layout2048::kMB1;
    constexpr uint32_t kMB2 = Layout2048::kMB2;

    SubVec(S::kSA, kMB0 + 50176U, kMB0 + 50432U, 1U);
    SubVec(S::kSB + 256U, kMB0 + 50176U, kMB0 + 50432U, 1U);
    SubVec(S::kSC, kMB0 + 50176U, kMB0 + 50432U, 1U);
    SubVec(Layout2048::kDLo + 16384U, kMB0, kMB0 + 16640U, 64U);
    SubVec(kMB2 + 35072U, kMB0 + 33280U, kMB0 + 41728U, 32U);
    SubVec(kMB2 + 43264U, kMB1 + 45056U, kMB1 + 53504U, 32U);
    PipeBarrier<PIPE_V>();

    OaVec(kMB0 + 50176U, kMB0 + 51968U, S::kSA, S::kSB, 7U);
    OaVec(kMB0, kMB0 + 16640U, kMB2 + 35072U, Layout2048::kH0 - 512U + 16384U, 64U);
    PipeBarrier<PIPE_V>();
    SubVec(S::kDel, kMB0 + 50176U, kMB0 + 51968U, 2U);
    SubVec(S::kP01 + 512U, kMB0 + 50688U, kMB0 + 52480U, 5U);
    SubVec(kMB2 + 35072U, kMB0, kMB0 + 16640U, 64U);
    PipeBarrier<PIPE_V>();

    OaVec(kMB0 + 50176U, kMB0 + 51968U, S::kP01 + 512U, S::kSC, 6U);
    OaVec(kMB0, kMB0 + 16640U, Layout2048::kDLo + 16384U, kMB2 + 35072U, 64U);
    PipeBarrier<PIPE_V>();
    SubVec(S::kDel + 512U, kMB0 + 50176U, kMB0 + 51968U, 6U);
    SubVec(Layout2048::kDLo + 16384U, kMB0, kMB0 + 16640U, 64U);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void Red87HalfHi()
{
    Red87HalfHiPrep();
    Red87HalfHiCombine();
}

__aicore__ inline __attribute__((always_inline)) void Red87HalfLo()
{
    constexpr uint32_t kMB0 = Layout2048::kMB0;
    constexpr uint32_t kMB1 = Layout2048::kMB1;
    constexpr uint32_t kMB2 = Layout2048::kMB2;
    constexpr uint32_t kDel = kMB1 + 41216U;

    OaVec(kMB0 + 50176U, kMB0 + 54016U, Layout2048::kH0 - 512U, kDel, 14U);
    OaVec(kMB0, kMB0 + 16640U, Layout2048::kDLo, Layout2048::kH0 - 256U, 64U);
    OaVec(kMB0 + 33280U, kMB0 + 41728U, Layout2048::kH0, Layout2048::kH0 - 1792U, 32U);
    OaVec(kMB1 + 45056U, kMB1 + 53504U, Layout2048::kH0 + 8192U, Layout2048::kH0 - 1792U + 8192U, 32U);
    PipeBarrier<PIPE_V>();

    SubVec(Layout2048::kH0 - 512U, kMB0 + 50176U, kMB0 + 54016U, 14U);
    SubVec(Layout2048::kDLo, kMB0, kMB0 + 16640U, 64U);
    SubVec(kMB2 + 35072U, kMB0 + 33280U, kMB0 + 41728U, 32U);
    SubVec(kMB2 + 43264U, kMB1 + 45056U, kMB1 + 53504U, 32U);
    DupMasksMb(Layout2048::kMaskM0);
    PipeBarrier<PIPE_V>();

    OaVec(kMB0, kMB0 + 16640U, kMB2 + 35072U, Layout2048::kH0 - 512U, 64U);
    DupMasksMb(Layout2048::kMaskM1);
    DupMasksMb(Layout2048::kMaskM2);
    PipeBarrier<PIPE_V>();

    SubVec(kMB2 + 35072U, kMB0, kMB0 + 16640U, 64U);
    PipeBarrier<PIPE_V>();
    OaVec(kMB0, kMB0 + 16640U, Layout2048::kDLo, kMB2 + 35072U, 64U);
    PipeBarrier<PIPE_V>();
    SubVec(Layout2048::kDLo, kMB0, kMB0 + 16640U, 64U);
    PipeBarrier<PIPE_V>();
}

static __aicore__ __attribute__((noinline, unused)) void L0RecAndRed87(
    GM_ADDR cGm, uint64_t tileCByteOff, uint32_t doRed87, uint32_t fromUb)
{
    SetFullMaskNorm();
    L0RecGatherAndCombine(cGm, tileCByteOff, doRed87, fromUb);
    L0RecFinalizeLoHi();
    if (__builtin_expect((doRed87 & 1U) == 0U, 0)) {
        return;
    }
    Red87HalfHi();
    Red87HalfLo();
}

static __aicore__ __attribute__((noinline, unused)) void ConvIn2048(uint32_t waitPriorMte3)
{
    constexpr uint32_t kMB0 = Layout2048::kMB0;
    constexpr uint32_t kMB1 = Layout2048::kMB1;
    constexpr uint32_t kMB2 = Layout2048::kMB2;
    SetFullMaskNorm();

    Stockham15Fwd(
        Layout2048::kRawA, kMB2, kMB1, kMB0 + 256U, Layout2048::kMaskM2, Layout2048::kMaskM1, Layout2048::kMaskM0, 64U);
    if (waitPriorMte3 != 0U) {
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    }
    Stockham15Fwd(
        Layout2048::kRawA + 16384U, kMB2, Layout2048::kOutCHi, kMB0 + 256U, Layout2048::kMaskM2, Layout2048::kMaskM1,
        Layout2048::kMaskM0, 64U);

    Td16In64(kMB1, 0U, 1U, kMB1 + 53248U, kMB2);
    Td16In64(Layout2048::kOutCHi, 128U, 1U, kMB1 + 53248U, kMB2);

    Stockham15Fwd(
        Layout2048::kRawB, kMB0, kMB1, kMB2 + 4352U, Layout2048::kMaskM0, Layout2048::kMaskM1, Layout2048::kMaskM2,
        64U);
    Stockham15Fwd(
        Layout2048::kRawB + 16384U, kMB0, Layout2048::kOutCHi, kMB2 + 4352U, Layout2048::kMaskM0, Layout2048::kMaskM1,
        Layout2048::kMaskM2, 64U);

    CopyUbBytesVec(Layout2048::kA3Lo, kMB1 + 53248U, 4096U);
    CopyUbBytesVec(Layout2048::kA3Hi, kMB2, 4096U);
    PipeBarrier<PIPE_V>();

    Td16In64(kMB1, 0U, 0U, Layout2048::kB3Lo, Layout2048::kB3Hi);
    Td16In64(Layout2048::kOutCHi, 128U, 0U, Layout2048::kB3Lo, Layout2048::kB3Hi);
}

__aicore__ inline __attribute__((always_inline)) void Sb8PrefetchNextPair(
    GM_ADDR aGm, GM_ADDR bGm, uint64_t nxtByteOff, uint32_t nxtRows)
{
    if (nxtRows > 0U) {
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        Sb8CopyGmToUb(Layout2048::kRawA, aGm, nxtByteOff, nxtRows * 16U);
        Sb8CopyGmToUb(Layout2048::kRawB, bGm, nxtByteOff, nxtRows * 16U);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }
}

static __aicore__ __attribute__((noinline, unused)) void ConvOut2048(
    GM_ADDR cGm, uint64_t gByteOff, uint32_t curRows, GM_ADDR aGm, GM_ADDR bGm, uint64_t nxtByteOff, uint32_t nxtRows,
    bool signalFinalMte3)
{
    constexpr uint32_t kMB0 = Layout2048::kMB0;
    constexpr uint32_t kMB2 = Layout2048::kMB2;
    SetFullMaskNorm();
    Sb8PrefetchNextPair(aGm, bGm, nxtByteOff, nxtRows);

    const uint32_t loRows = (curRows < 1024U) ? curRows : 1024U;
    const uint32_t hiRows = (curRows > 1024U) ? (curRows - 1024U) : 0U;
    const bool emitMte3Flag = (nxtRows > 0U) || signalFinalMte3;

    Td16Out64(Layout2048::kDLo, kMB0, 0U);
    Stockham15Inv(
        kMB0, Layout2048::kOutCLo, kMB2 + 256U, Layout2048::kMaskM0, Layout2048::kMaskM1, Layout2048::kMaskM2, 64U);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    Sb8CopyUbToGm(cGm, gByteOff, Layout2048::kOutCLo, loRows * 16U);
    if (emitMte3Flag) {
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }

    if (hiRows > 0U) {
        Td16Out64(Layout2048::kDLo, kMB0, 128U);
        Stockham15Inv(
            kMB0, Layout2048::kOutCHi, kMB2 + 256U, Layout2048::kMaskM0, Layout2048::kMaskM1, Layout2048::kMaskM2, 64U);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
        Sb8CopyUbToGm(cGm, gByteOff + 16384ULL, Layout2048::kOutCHi, hiRows * 16U);
        if (emitMte3Flag) {
            SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        }
    } else if (emitMte3Flag) {
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
    }
}

#endif // !defined(__DAV_C220_CUBE__)

} // namespace Gf2kKernel

#endif
