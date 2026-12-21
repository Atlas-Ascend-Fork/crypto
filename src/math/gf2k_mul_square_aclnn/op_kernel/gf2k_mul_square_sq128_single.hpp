/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GF2K_MUL_SQUARE_SQ128_SINGLE_HPP
#define GF2K_MUL_SQUARE_SQ128_SINGLE_HPP

#include "gf2k_mul_square_sq128_layout.hpp"

namespace Gf2kKernel {

#if !defined(__DAV_C220_CUBE__)

struct Sq128TileParams {
    uint32_t n32;
    uint32_t wReps;
    uint32_t wordB;
    uint32_t wU16;
    uint32_t hU16;
    uint32_t halfSpan;
    uint8_t rW;
    uint8_t r3W;
    uint8_t rH;
    uint8_t rHalf;
};

__aicore__ inline __attribute__((always_inline)) Sq128TileParams MakeSq128Params(uint32_t curRows)
{
    const uint32_t wReps = (curRows + 127U) >> 7U;
    const uint32_t hReps = wReps << 2U;
    const uint32_t halfReps = wReps << 1U;
    Sq128TileParams p{};
    p.n32 = (curRows + 31U) >> 5U;
    p.wReps = wReps;
    p.wordB = wReps << 8U;
    p.wU16 = wReps << 7U;
    p.hU16 = hReps << 7U;
    p.halfSpan = (halfReps << 8U) - 128U;
    p.rW = static_cast<uint8_t>(wReps);
    p.r3W = static_cast<uint8_t>(wReps * 3U);
    p.rH = static_cast<uint8_t>(hReps);
    p.rHalf = static_cast<uint8_t>(halfReps);
    return p;
}

template <uint32_t DST_OFF, uint32_t SRC_OFF, uint32_t MASK_BASE_512>
__aicore__ inline __attribute__((always_inline)) void AndMaskSingleSq128(uint32_t halfSpan, uint8_t rHalf)
{
    static constexpr bool kSrcP0 = ((SRC_OFF & 256U) == 0U);
    AndOppMask512<kSrcP0>(DST_OFF, SRC_OFF, MASK_BASE_512, halfSpan, rHalf);
}

__aicore__ inline __attribute__((always_inline)) void Sq128SingleReducePart1(
    const Sq128TileParams& p, uint32_t sUR15, uint32_t sA127, uint32_t sUR13, uint32_t sT)
{
    using L = Sq128Layout;
    const UnaryRepeatParams un256{1U, 1U, 8U, 8U};

    OaVec(L::kIn0, L::kIn0Half1, L::kB1A, L::kOut0, p.rH);
    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(L::kIn1, p.hU16), BindUb<uint16_t>(L::kOut0, p.hU16), static_cast<uint16_t>(1U),
        MASK_PLACEHOLDER, p.rH, un256);
    ShiftRight<uint16_t, false>(
        BindUb<uint16_t>(sUR15, p.hU16), BindUb<uint16_t>(L::kOut0, p.hU16), static_cast<uint16_t>(15U),
        MASK_PLACEHOLDER, p.rH, un256);
    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(L::kIn1Half1, p.hU16), BindUb<uint16_t>(L::kOut0, p.hU16), static_cast<uint16_t>(3U),
        MASK_PLACEHOLDER, p.rH, un256);
    ShiftRight<uint16_t, false>(
        BindUb<uint16_t>(sUR13, p.hU16), BindUb<uint16_t>(L::kOut0, p.hU16), static_cast<uint16_t>(13U),
        MASK_PLACEHOLDER, p.rH, un256);
    PipeBarrier<PIPE_V>();

    SubVec(L::kB1AHalf1, L::kIn0, L::kIn0Half1, p.rH);
    AddVecI16(L::kOut0Half1, L::kIn1, sA127, p.rW);
    AddVecI16(L::kOut0Half1 + p.wordB, L::kIn1 + p.wordB, sUR15, p.r3W);
    AddVecI16(L::kOut1, L::kIn1Half1, sT, p.rW);
    AddVecI16(L::kOut1 + p.wordB, L::kIn1Half1 + p.wordB, sUR13, p.r3W);
    Muls<int16_t, false>(
        BindUb<int16_t>(L::kB1A, p.hU16), BindUb<int16_t>(L::kOut0, p.hU16), static_cast<int16_t>(1), MASK_PLACEHOLDER,
        p.rH, un256);
    Muls<int16_t, false>(
        BindUb<int16_t>(L::kW0B, p.wU16), BindUb<int16_t>(sT, p.wU16), static_cast<int16_t>(18), MASK_PLACEHOLDER, p.rW,
        un256);
    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(L::kW2A, p.wU16), BindUb<uint16_t>(sA127, p.wU16), static_cast<uint16_t>(1U), MASK_PLACEHOLDER,
        p.rW, un256);
    ShiftRight<uint16_t, false>(
        BindUb<uint16_t>(L::kW2B, p.wU16), BindUb<uint16_t>(L::kIn1 + 3U * p.wordB, p.wU16), static_cast<uint16_t>(14U),
        MASK_PLACEHOLDER, p.rW, un256);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void Sq128SingleReducePart2(const Sq128TileParams& p, uint32_t sA127)
{
    using L = Sq128Layout;
    const UnaryRepeatParams un256{1U, 1U, 8U, 8U};

    OaVec(L::kIn0, L::kIn0Half1, L::kB1AHalf1, L::kOut0Half1, p.rH);
    OaVec(L::kIn1, L::kIn1Half1, L::kB1A, L::kOut1, p.rH);
    OaVec(L::kW1A, L::kW1B, L::kW0B, L::kW2A, p.rW);
    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(L::kW0A, p.wU16), BindUb<uint16_t>(L::kW2B, p.wU16), static_cast<uint16_t>(1U),
        MASK_PLACEHOLDER, p.rW, un256);
    PipeBarrier<PIPE_V>();

    SubVec(L::kB1A, L::kIn0, L::kIn0Half1, p.rH);
    SubVec(L::kB1AHalf1, L::kIn1, L::kIn1Half1, p.rH);
    SubVec(L::kW2A, L::kW1A, L::kW1B, p.rW);
    AddVecI16(L::kW2B, L::kW0A, sA127, p.rW);
    PipeBarrier<PIPE_V>();

    OaVec(L::kIn0, L::kIn0Half1, L::kB1A, L::kW2A, p.rW);
    OaVec(L::kIn1, L::kIn1Half1, L::kB1AHalf1, L::kW2B, p.rW);
    PipeBarrier<PIPE_V>();

    SubVec(L::kB1A, L::kIn0, L::kIn0Half1, p.rW);
    SubVec(L::kB1AHalf1, L::kIn1, L::kIn1Half1, p.rW);
    PipeBarrier<PIPE_V>();
}

template <
    uint16_t SHIFT, uint32_t OUT0, uint32_t OUT1, uint32_t KEEP0, uint32_t KEEP1, uint32_t SH0, uint32_t SH1,
    uint32_t SRC0, uint32_t SRC1, uint32_t M_LO, uint32_t M_HI>
__aicore__ inline __attribute__((always_inline)) void Sq128SingleBitZip3Bar(const Sq128TileParams& p)
{
    const UnaryRepeatParams un256{1U, 1U, 8U, 8U};
    AndMaskSingleSq128<KEEP0, SRC0, M_LO>(p.halfSpan, p.rHalf);
    AndMaskSingleSq128<KEEP1, SRC1, M_HI>(p.halfSpan, p.rHalf);
    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(SH0, p.hU16), BindUb<uint16_t>(SRC1, p.hU16), SHIFT, MASK_PLACEHOLDER, p.rH, un256);
    ShiftRight<uint16_t, false>(
        BindUb<uint16_t>(SH1, p.hU16), BindUb<uint16_t>(SRC0, p.hU16), SHIFT, MASK_PLACEHOLDER, p.rH, un256);
    PipeBarrier<PIPE_V>();

    AndMaskSingleSq128<SRC0, SH0, M_HI>(p.halfSpan, p.rHalf);
    AndMaskSingleSq128<SRC1, SH1, M_LO>(p.halfSpan, p.rHalf);
    PipeBarrier<PIPE_V>();

    AddVecI16(OUT0, KEEP0, SRC0, p.rH);
    AddVecI16(OUT1, KEEP1, SRC1, p.rH);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void Sq128SingleBitZipAll(const Sq128TileParams& p)
{
    using L = Sq128Layout;
    const UnaryRepeatParams un256{1U, 1U, 8U, 8U};

    Sq128SingleBitZip3Bar<
        1U, L::kOut0, L::kOut0Half1, L::kIn0, L::kIn0Half1, L::kIn1, L::kIn1Half1, L::kB1A, L::kB1AHalf1, L::kM2,
        L::kM2 + 512U>(p);
    Sq128SingleBitZip3Bar<
        2U, L::kIn0, L::kIn0Half1, L::kB1A, L::kB1AHalf1, L::kB1B, L::kB1BHalf1, L::kOut0, L::kOut0Half1, L::kM0,
        L::kM0 + 512U>(p);
    Sq128SingleBitZip3Bar<
        4U, L::kB1A, L::kB1AHalf1, L::kOut0Half1, L::kOut0, L::kOut1, L::kOut1Half1, L::kIn0, L::kIn0Half1, L::kM1,
        L::kM1 + 512U>(p);

    AndMaskSingleSq128<L::kOut0, L::kB1A, L::kM0 + 1024U>(p.halfSpan, p.rHalf);
    AndMaskSingleSq128<L::kOut0Half1, L::kB1AHalf1, L::kM0 + 1536U>(p.halfSpan, p.rHalf);
    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(L::kIn0Half1, p.hU16), BindUb<uint16_t>(L::kB1AHalf1, p.hU16), static_cast<uint16_t>(8U),
        MASK_PLACEHOLDER, p.rH, un256);
    ShiftRight<uint16_t, false>(
        BindUb<uint16_t>(L::kIn0, p.hU16), BindUb<uint16_t>(L::kB1A, p.hU16), static_cast<uint16_t>(8U),
        MASK_PLACEHOLDER, p.rH, un256);
    PipeBarrier<PIPE_V>();
    AddVecI16(L::kB1A, L::kOut0, L::kIn0Half1, p.rH);
    AddVecI16(L::kB1AHalf1, L::kOut0Half1, L::kIn0, p.rH);
    PipeBarrier<PIPE_V>();
}

static __aicore__ __attribute__((noinline, unused, aligned(64))) void ComputeTileSq128Single6Bar(
    uint32_t curRows, GM_ADDR c, uint64_t gmOff, uint32_t bytes)
{
    using L = Sq128Layout;
    InitSq128Masks();
    const Sq128TileParams p = MakeSq128Params(curRows);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    Sq128WordTransposeIn(L::kIn0, L::kB1A, L::kOut0, p.wordB, p.n32);

    const uint32_t parityPad = ((p.wReps & 1U) != 0U) ? 0U : 256U;
    const uint32_t sUR15 = L::kB1B + parityPad;
    const uint32_t sA127 = sUR15 + 3U * p.wordB;
    const uint32_t sUR13 = L::kB1BHalf1 + parityPad;
    const uint32_t sT = sUR13 + 3U * p.wordB;
    Sq128SingleReducePart1(p, sUR15, sA127, sUR13, sT);
    Sq128SingleReducePart2(p, sA127);

    Sq128SingleBitZipAll(p);
    Sq128WordTransposeOut(L::kB1A, L::kB1AHalf1, L::kOut0, p.wordB, p.n32);

    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    GlobalTensor<uint8_t> cGm;
    cGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(c));
    DataCopy(
        cGm[gmOff], BindUb<uint8_t>(L::kOut0, L::kTileBytes),
        DataCopyParams{1U, static_cast<uint16_t>(bytes >> 5U), 0U, 0U});
}

__aicore__ inline __attribute__((always_inline)) void RunSq128SingleEntry(
    GM_ADDR a, GM_ADDR c, uint32_t totalN, uint32_t chunksPerCore, uint32_t remChunks, uint32_t alignRows)
{
    uint32_t rowBegin = 0U;
    uint32_t myRows = 0U;
    ComputeCoreSlice(totalN, chunksPerCore, remChunks, alignRows, rowBegin, myRows);
    if (myRows == 0U) {
        return;
    }
    using L = Sq128Layout;
    const uint64_t gmOff = static_cast<uint64_t>(rowBegin) << 4U;
    const uint32_t bytes = myRows << 4U;
    GlobalTensor<uint8_t> aGm;
    aGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(a));
    DataCopy(
        BindUb<uint8_t>(L::kIn0, L::kTileBytes), aGm[gmOff],
        DataCopyParams{1U, static_cast<uint16_t>(bytes >> 5U), 0U, 0U});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    ICachePreLoad(1);
    ComputeTileSq128Single6Bar(myRows, c, gmOff, bytes);
}

#endif // !defined(__DAV_C220_CUBE__)

} // namespace Gf2kKernel

#endif
