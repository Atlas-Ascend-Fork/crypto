/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GF2K_MUL_SQUARE_SQ128_MULTI_HPP
#define GF2K_MUL_SQUARE_SQ128_MULTI_HPP

#include "gf2k_mul_square_sq128_single.hpp"

namespace Gf2kKernel {

#if !defined(__DAV_C220_CUBE__)

struct Sq128MultiSlots {
    uint32_t in0;
    uint32_t in1;
    uint32_t in1Opp;
    uint32_t b1A0;
    uint32_t b1A1;
    uint32_t out0;
    uint32_t out1;
};

__aicore__ inline __attribute__((always_inline)) void Sq128MultiReducePart1(
    const Sq128TileParams& p, const Sq128MultiSlots& s)
{
    using L = Sq128Layout;
    const UnaryRepeatParams un256{1U, 1U, 8U, 8U};
    const uint32_t parityPad = ((p.wReps & 1U) != 0U) ? 0U : 256U;
    const uint32_t sUR15 = L::kB1B + parityPad;
    const uint32_t sA127 = sUR15 + 3U * p.wordB;

    OaVec(s.in0, s.in1, s.b1A0, s.out0, p.rH);
    ShiftRight<uint16_t, false>(
        BindUb<uint16_t>(sUR15, p.hU16), BindUb<uint16_t>(s.out0, p.hU16), static_cast<uint16_t>(15U), MASK_PLACEHOLDER,
        p.rH, un256);
    ShiftRight<uint16_t, false>(
        BindUb<uint16_t>(L::kW1A, p.wU16), BindUb<uint16_t>(s.out0 + 3U * p.wordB, p.wU16), static_cast<uint16_t>(13U),
        MASK_PLACEHOLDER, p.rW, un256);
    PipeBarrier<PIPE_V>();

    SubVec(s.b1A1, s.in0, s.in1, p.rH);
    Muls<int16_t, false>(
        BindUb<int16_t>(L::kW0B, p.wU16), BindUb<int16_t>(L::kW1A, p.wU16), static_cast<int16_t>(274), MASK_PLACEHOLDER,
        p.rW, un256);
    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(L::kW0A, p.wU16), BindUb<uint16_t>(L::kW1A, p.wU16), static_cast<uint16_t>(9U),
        MASK_PLACEHOLDER, p.rW, un256);
    Muls<int16_t, false>(
        BindUb<int16_t>(L::kW2B, p.wU16), BindUb<int16_t>(sA127, p.wU16), static_cast<int16_t>(1790), MASK_PLACEHOLDER,
        p.rW, un256);
    PipeBarrier<PIPE_V>();

    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(s.in0, p.hU16), BindUb<uint16_t>(s.out0, p.hU16), static_cast<uint16_t>(1U), MASK_PLACEHOLDER,
        p.rH, un256);
    SubVec(L::kW1A, L::kW0A, L::kW2B, p.rW);
    PipeBarrier<PIPE_V>();

    AddVecI16(s.out1, s.in0, sA127, p.rW);
    AddVecI16(s.out1 + p.wordB, s.in0 + p.wordB, sUR15, p.r3W);
    OaVec(L::kW2A, L::kW2B, L::kW0B, L::kW1A, p.rW);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void Sq128MultiReducePart2(
    const Sq128TileParams& p, const Sq128MultiSlots& s)
{
    using L = Sq128Layout;
    const UnaryRepeatParams un256{1U, 1U, 8U, 8U};

    OaVec(s.in0, s.in1, s.b1A1, s.out1, p.rH);
    SubVec(L::kW1A, L::kW2A, L::kW2B, p.rW);
    PipeBarrier<PIPE_V>();

    SubVec(s.b1A0, s.in0, s.in1, p.rH);
    ShiftRight<uint16_t, false>(
        BindUb<uint16_t>(L::kW2B, p.wU16), BindUb<uint16_t>(L::kW1A, p.wU16), static_cast<uint16_t>(8U),
        MASK_PLACEHOLDER, p.rW, un256);
    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(L::kW0A, p.wU16), BindUb<uint16_t>(L::kW1A, p.wU16), static_cast<uint16_t>(8U),
        MASK_PLACEHOLDER, p.rW, un256);
    PipeBarrier<PIPE_V>();

    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(s.in0, p.hU16), BindUb<uint16_t>(s.out0, p.hU16), static_cast<uint16_t>(3U), MASK_PLACEHOLDER,
        p.rH, un256);
    ShiftRight<uint16_t, false>(
        BindUb<uint16_t>(s.in1Opp, (p.wReps * 3U) << 7U), BindUb<uint16_t>(s.out0, (p.wReps * 3U) << 7U),
        static_cast<uint16_t>(13U), MASK_PLACEHOLDER, p.r3W, un256);
    ShiftRight<uint16_t, false>(
        BindUb<uint16_t>(L::kW2A, p.wU16), BindUb<uint16_t>(L::kW0A, p.wU16), static_cast<uint16_t>(8U),
        MASK_PLACEHOLDER, p.rW, un256);
    PipeBarrier<PIPE_V>();

    AddVecI16(L::kB1BHalf1, s.in0, L::kW2B, p.rW);
    AddVecI16(L::kB1BHalf1 + p.wordB, s.in0 + p.wordB, s.in1Opp, p.r3W);
    OaVec(L::kW0A, L::kW0B, s.b1A0, L::kW2A, p.rW);
    PipeBarrier<PIPE_V>();

    SubVec(s.b1A0, L::kW0A, L::kW0B, p.rW);
    OaVec(s.in0, s.in1, s.out0, L::kB1BHalf1, p.rH);
    PipeBarrier<PIPE_V>();

    SubVec(s.b1A1, s.in0, s.in1, p.rH);
    PipeBarrier<PIPE_V>();
}

template <uint16_t SHIFT, bool SRC0_P0, bool SRC1_P0>
__aicore__ inline __attribute__((always_inline)) void Sq128MultiBitZip4Bar(
    const Sq128TileParams& p, uint32_t src0, uint32_t src1, uint32_t keep0, uint32_t keep1, uint32_t dst0,
    uint32_t dst1, uint32_t mask0, uint32_t mask1)
{
    const UnaryRepeatParams un256{1U, 1U, 8U, 8U};
    AndOppMask512<SRC0_P0>(keep0, src0, mask0, p.halfSpan, p.rHalf);
    AndOppMask512<SRC1_P0>(keep1, src1, mask1, p.halfSpan, p.rHalf);
    PipeBarrier<PIPE_V>();

    SubVec(dst0, src0, keep0, p.rH);
    SubVec(dst1, src1, keep1, p.rH);
    PipeBarrier<PIPE_V>();

    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(src0, p.hU16), BindUb<uint16_t>(dst1, p.hU16), SHIFT, MASK_PLACEHOLDER, p.rH, un256);
    ShiftRight<uint16_t, false>(
        BindUb<uint16_t>(src1, p.hU16), BindUb<uint16_t>(dst0, p.hU16), SHIFT, MASK_PLACEHOLDER, p.rH, un256);
    PipeBarrier<PIPE_V>();

    AddVecI16(dst0, src0, keep0, p.rH);
    AddVecI16(dst1, src1, keep1, p.rH);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void Sq128MultiBitZipAll(
    const Sq128TileParams& p, const Sq128MultiSlots& s)
{
    using L = Sq128Layout;
    const UnaryRepeatParams un256{1U, 1U, 8U, 8U};
    Sq128MultiBitZip4Bar<1U, false, true>(p, s.b1A0, s.b1A1, s.in0, s.in1, s.out0, s.out1, L::kM2, L::kM2 + 512U);
    Sq128MultiBitZip4Bar<2U, true, false>(p, s.out0, s.out1, s.b1A0, s.b1A1, s.in0, s.in1, L::kM0, L::kM0 + 512U);
    Sq128MultiBitZip4Bar<4U, true, false>(p, s.in0, s.in1, s.out1, s.out0, s.b1A0, s.b1A1, L::kM1, L::kM1 + 512U);

    AndOppMask512<false>(s.out0, s.b1A0, L::kM0 + 1024U, p.halfSpan, p.rHalf);
    AndOppMask512<true>(s.out1, s.b1A1, L::kM0 + 1536U, p.halfSpan, p.rHalf);
    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(s.in1, p.hU16), BindUb<uint16_t>(s.b1A1, p.hU16), static_cast<uint16_t>(8U), MASK_PLACEHOLDER,
        p.rH, un256);
    ShiftRight<uint16_t, false>(
        BindUb<uint16_t>(s.in0, p.hU16), BindUb<uint16_t>(s.b1A0, p.hU16), static_cast<uint16_t>(8U), MASK_PLACEHOLDER,
        p.rH, un256);
    PipeBarrier<PIPE_V>();
    AddVecI16(s.b1A0, s.out0, s.in1, p.rH);
    AddVecI16(s.b1A1, s.out1, s.in0, p.rH);
    PipeBarrier<PIPE_V>();
}

static __aicore__ __attribute__((noinline, unused)) void ComputeTileSq128Multi10(
    uint32_t slot, uint32_t curRows, bool releaseEarly, bool isFirstTile)
{
    using L = Sq128Layout;
    if (isFirstTile) {
        InitSq128Masks();
    }
    const Sq128TileParams p = MakeSq128Params(curRows);
    const uint32_t inS = (slot == 0U) ? L::kIn0 : L::kIn1;
    const uint32_t outS = (slot == 0U) ? L::kOut0 : L::kOut1;
    const Sq128MultiSlots s{inS,
                            inS + L::kHalfP1Off,
                            inS + (((p.wReps & 1U) != 0U) ? L::kHalfP0Max : L::kHalfP1Off),
                            L::kB1A,
                            L::kB1AHalf1,
                            outS,
                            outS + L::kHalfP1Off};

    WaitFlagSlot<HardEvent::MTE2_V>(slot);
    WaitFlagSlot<HardEvent::MTE3_V>(slot);
    if (!isFirstTile) {
        PipeBarrier<PIPE_V>();
    }

    Sq128WordTransposeIn(inS, s.b1A0, s.out0, p.wordB, p.n32);
    Sq128MultiReducePart1(p, s);
    Sq128MultiReducePart2(p, s);
    Sq128MultiBitZipAll(p, s);
    if (releaseEarly) {
        SetFlagSlot<HardEvent::V_MTE2>(slot);
    }
    Sq128WordTransposeOut(s.b1A0, s.b1A1, outS, p.wordB, p.n32);
}

static __aicore__ __attribute__((noinline, unused, aligned(512))) void RunSq128MultiCore(
    GM_ADDR a, GM_ADDR c, uint32_t rowBegin, uint32_t myRows)
{
    if (myRows == 0U) {
        return;
    }
    using L = Sq128Layout;
    GlobalTensor<uint8_t> aGm;
    GlobalTensor<uint8_t> cGm;
    aGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(a));
    cGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(c));

    const uint32_t numTiles = SafeCeilDivU32(myRows, L::kTileRows);
    const uint32_t rows0 = (myRows < L::kTileRows) ? myRows : L::kTileRows;
    CopyGmToUbSplitFast(L::kIn0, aGm, static_cast<uint64_t>(rowBegin) << 4U, rows0 << 4U, L::kTileBytes);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    ICachePreLoad(2);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);

    for (uint32_t t = 0U; t < numTiles; ++t) {
        const uint32_t slot = t & 1U;
        const uint32_t nextSlot = slot ^ 1U;
        const uint32_t offCur = t * L::kTileRows;
        const uint32_t curRows = ((myRows - offCur) < L::kTileRows) ? (myRows - offCur) : L::kTileRows;
        if (t + 1U < numTiles) {
            const uint32_t offNext = (t + 1U) * L::kTileRows;
            const uint32_t nextRows = ((myRows - offNext) < L::kTileRows) ? (myRows - offNext) : L::kTileRows;
            WaitFlagSlot<HardEvent::V_MTE2>(nextSlot);
            CopyGmToUbSplitFast(
                (nextSlot == 0U) ? L::kIn0 : L::kIn1, aGm, static_cast<uint64_t>(rowBegin + offNext) << 4U,
                nextRows << 4U, L::kTileBytes);
            SetFlagSlot<HardEvent::MTE2_V>(nextSlot);
        }
        ComputeTileSq128Multi10(slot, curRows, true, t == 0U);
        SetFlagSlot<HardEvent::V_MTE3>(slot);
        WaitFlagSlot<HardEvent::V_MTE3>(slot);
        CopyUbToGmSplitFast(
            cGm, static_cast<uint64_t>(rowBegin + offCur) << 4U, (slot == 0U) ? L::kOut0 : L::kOut1, curRows << 4U,
            L::kTileBytes);
        SetFlagSlot<HardEvent::MTE3_V>(slot);
    }

    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
}

__aicore__ inline __attribute__((always_inline)) void RunSq128MultiEntry(
    GM_ADDR a, GM_ADDR c, uint32_t totalN, uint32_t chunksPerCore, uint32_t remChunks, uint32_t alignRows)
{
    uint32_t rowBegin = 0U;
    uint32_t myRows = 0U;
    ComputeCoreSlice(totalN, chunksPerCore, remChunks, alignRows, rowBegin, myRows);
    if (myRows == 0U) {
        return;
    }
    RunSq128MultiCore(a, c, rowBegin, myRows);
}

#endif // !defined(__DAV_C220_CUBE__)

} // namespace Gf2kKernel

#endif
