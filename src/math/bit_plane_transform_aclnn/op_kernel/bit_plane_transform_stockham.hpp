/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BIT_PLANE_TRANSFORM_STOCKHAM_HPP
#define BIT_PLANE_TRANSFORM_STOCKHAM_HPP

#include "bit_plane_transform_stockham_stages.hpp"

#if !defined(__DAV_C220_CUBE__)

namespace NsBitPlaneTransform {

template <uint32_t C_VAL, bool IS_INVERSE, bool IS_S56, bool EMIT_LAST_BAR>
__attribute__((always_inline)) __aicore__ inline void RunStockham135Triad(
    uint32_t inOff, uint32_t outOff, uint32_t hiOff, uint32_t hiElems, uint32_t loElems,
    const BinaryRepeatParams& bPack, const StockhamGeom& g)
{
    using Cfg = BitPlaneArenaConfig<C_VAL, IS_INVERSE>;
    using M = BitPlaneMaskOffsets;
    constexpr uint32_t bufP0 = IS_S56 ? Cfg::kS56Buf0 : Cfg::kBufP0;
    constexpr uint32_t m0 = IS_S56 ? Cfg::kS56MasksMb0 : Cfg::kMasksMb0;
    constexpr uint32_t m1 = IS_S56 ? Cfg::kS56MasksMb1 : Cfg::kMasksMb1;
    constexpr uint32_t m2 = IS_S56 ? Cfg::kS56MasksMb2 : Cfg::kMasksMb2;

    if constexpr (Cfg::kUseMb1ScrS135 || Cfg::kUseC16InvZeroPhc) {
        Stockham135Stage<true>(
            inOff, outOff, bufP0, m0 + M::kMS0_5555, m2 + M::kM2_5555, 1U, hiOff, hiElems, loElems, g.elems, g.rHalf,
            bPack);
        Stockham135Stage<true>(
            outOff, inOff, bufP0, m2 + M::kM2_3333, m0 + M::kMS0_3333, 2U, hiOff, hiElems, loElems, g.elems, g.rHalf,
            bPack);
        Stockham135Stage<EMIT_LAST_BAR>(
            inOff, outOff, bufP0, m0 + M::kMS0_0F0F, m2 + M::kM2_0F0F, 4U, hiOff, hiElems, loElems, g.elems, g.rHalf,
            bPack);
    } else {
        Stockham135Stage<true>(
            bufP0, outOff, inOff, m1 + M::kM1_5555, m2 + M::kM2_5555, 1U, hiOff, hiElems, loElems, g.elems, g.rHalf,
            bPack);
        Stockham135Stage<true>(
            outOff, bufP0, inOff, m2 + M::kM2_3333, m1 + M::kM1_3333, 2U, hiOff, hiElems, loElems, g.elems, g.rHalf,
            bPack);
        Stockham135Stage<EMIT_LAST_BAR>(
            bufP0, outOff, inOff, m1 + M::kM1_0F0F, m2 + M::kM2_0F0F, 4U, hiOff, hiElems, loElems, g.elems, g.rHalf,
            bPack);
    }
}

template <uint32_t C_VAL, bool IS_INVERSE, bool IS_S56 = false>
__attribute__((always_inline)) __aicore__ inline void BitTransposeStockham12BT8(
    uint32_t inOff, uint32_t outOff, uint32_t effUnits)
{
    const StockhamGeom g = MakeStockhamGeom(effUnits);
    const BinaryRepeatParams bOutPack{1, 2, 2, 8, 16, 16};
    RunStockham135Triad<C_VAL, IS_INVERSE, IS_S56, false>(inOff, outOff, g.halfB, g.hElems, g.hElems, bOutPack, g);
}

__attribute__((always_inline)) __aicore__ inline void Stage4C8Interleaved(
    uint32_t dstOff, uint32_t srcOff, uint32_t shDst, uint32_t andDst, uint32_t m00FF, uint32_t mFF00,
    uint32_t effUnits)
{
    const StockhamGeom g = MakeStockhamGeom(effUnits);
    const UnaryRepeatParams uInter{2, 2, 16, 16};
    const BinaryRepeatParams bInterM{2, 2, 2, 16, 16, 0};
    const BinaryRepeatParams b1{1, 1, 1, 8, 8, 8};
    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(shDst, g.elems), BindUb<uint16_t>(srcOff + 32U, g.elems - 16U), static_cast<uint16_t>(8U),
        128ULL, g.rHalf, uInter);
    ShiftRight<uint16_t, false>(
        BindUb<uint16_t>(shDst + 32U, g.elems - 16U), BindUb<uint16_t>(srcOff, g.elems), static_cast<uint16_t>(8U),
        128ULL, g.rHalf, uInter);
    And<uint16_t, false>(
        BindUb<uint16_t>(andDst, g.elems), BindUb<uint16_t>(srcOff, g.elems), BindUb<uint16_t>(m00FF + 32U, 240U),
        128ULL, g.rHalf, bInterM);
    And<uint16_t, false>(
        BindUb<uint16_t>(andDst + 32U, g.elems - 16U), BindUb<uint16_t>(srcOff + 32U, g.elems - 16U),
        BindUb<uint16_t>(mFF00, 256U), 128ULL, g.rHalf, bInterM);
    PipeBarrier<PIPE_V>();
    Add<int16_t, false>(
        BindUb<int16_t>(dstOff, g.elems), BindUb<int16_t>(andDst, g.elems), BindUb<int16_t>(shDst, g.elems), 128ULL,
        g.rS, b1);
}

template <uint32_t C_VAL, bool IS_INVERSE, bool IS_S56 = false>
__attribute__((always_inline)) __aicore__ inline void BitTransposeStockham15Fwd(
    uint32_t inOff, uint32_t outOff, uint32_t effUnits)
{
    using Cfg = BitPlaneArenaConfig<C_VAL, IS_INVERSE>;
    using M = BitPlaneMaskOffsets;
    constexpr uint32_t bufP0 = IS_S56 ? Cfg::kS56Buf0 : Cfg::kBufP0;
    constexpr uint32_t m0 = IS_S56 ? Cfg::kS56MasksMb0 : Cfg::kMasksMb0;
    constexpr uint32_t m1 = IS_S56 ? Cfg::kS56MasksMb1 : Cfg::kMasksMb1;
    const StockhamGeom g = MakeStockhamGeom(effUnits);
    constexpr bool kUseLocal1K = Cfg::kUseC16InvZeroPhc || Cfg::kUseC4InvZeroPhc;
    const BinaryRepeatParams bPack =
        kUseLocal1K ? BinaryRepeatParams{1, 2, 2, 16, 16, 16} : BinaryRepeatParams{1, 2, 2, 8, 16, 16};
    const uint32_t hiOff = kUseLocal1K ? 256U : g.halfB;
    const uint32_t hiElems = kUseLocal1K ? (g.elems - 128U) : g.hElems;
    const uint32_t loElems = kUseLocal1K ? g.elems : g.hElems;

    RunStockham135Triad<C_VAL, IS_INVERSE, IS_S56, true>(inOff, outOff, hiOff, hiElems, loElems, bPack, g);
    if constexpr (kUseLocal1K) {
        StockhamStage4Local1K(inOff, outOff, bufP0 + 256U, m1, g);
    } else if constexpr (Cfg::kUseMb1ScrS135) {
        StockhamStage4Deint(inOff, inOff, bufP0 + 256U, outOff, m1 + M::kM1_00FF, m1 + M::kM1_FF00, g);
    } else {
        StockhamStage4Deint(bufP0, bufP0, inOff, outOff, m0 + M::kM0_00FF, m0 + M::kM0_FF00, g);
    }
}

template <int32_t CONST_SL = -1>
__attribute__((always_inline)) __aicore__ inline void BitTransposeStockham15C32Fwd(
    uint32_t inOff, uint32_t outOff, uint32_t effUnits, uint32_t slot)
{
    using Cfg = BitPlaneArenaConfig<32U, false>;
    using M = BitPlaneMaskOffsets;
    const StockhamGeom g = MakeStockhamGeom(effUnits);
    const BinaryRepeatParams b1{1, 1, 1, 8, 8, 8};
    const BinaryRepeatParams bDeint{1, 2, 2, 8, 16, 0};

    And<uint16_t, false>(
        BindUb<uint16_t>(Cfg::kBufP0, g.hElems), BindUb<uint16_t>(inOff + 32U, g.elems - 16U),
        BindUb<uint16_t>(Cfg::kMasksMb2 + M::kP2_55_AA, 256U), 128ULL, g.rHalf, bDeint);
    And<uint16_t, false>(
        BindUb<uint16_t>(Cfg::kBufP0 + g.halfB, g.hElems), BindUb<uint16_t>(inOff, g.elems),
        BindUb<uint16_t>(Cfg::kMasksMb2 + M::kP2_55_AA + 32U, 240U), 128ULL, g.rHalf, bDeint);
    if constexpr (CONST_SL >= 0) {
        WaitFlag<HardEvent::MTE3_V>(SlotEventId<static_cast<uint32_t>(CONST_SL)>());
    } else {
        WaitOutputSlotFree(slot);
    }
    And<uint16_t, false>(
        BindUb<uint16_t>(outOff, g.hElems), BindUb<uint16_t>(inOff, g.elems),
        BindUb<uint16_t>(Cfg::kMasksMb1 + M::kP1_AA_55 + 32U, 240U), 128ULL, g.rHalf, bDeint);
    And<uint16_t, false>(
        BindUb<uint16_t>(outOff + g.halfB, g.hElems), BindUb<uint16_t>(inOff + 32U, g.elems - 16U),
        BindUb<uint16_t>(Cfg::kMasksMb1 + M::kP1_AA_55, 256U), 128ULL, g.rHalf, bDeint);
    ShiftHalfPair(inOff, Cfg::kBufP0, 1U, g);
    Add<int16_t, false>(
        BindUb<int16_t>(Cfg::kBufP0, g.elems), BindUb<int16_t>(inOff, g.elems), BindUb<int16_t>(outOff, g.elems),
        128ULL, g.rS, b1);
    PipeBarrier<PIPE_V>();

    Stockham15DeintStage(
        outOff, Cfg::kBufP0, inOff, Cfg::kMasksMb2 + M::kP2_CC_33, Cfg::kMasksMb0 + M::kP0_33_CC, 2U, g);
    Stockham15DeintStage(
        Cfg::kBufP0, outOff, inOff, Cfg::kMasksMb1 + M::kP1_F0_0F, Cfg::kMasksMb0 + M::kP0_0F_F0, 4U, g);
    StockhamStage4Deint(
        Cfg::kBufP0, Cfg::kBufP0, inOff, outOff, Cfg::kMasksMb0 + M::kP0_FF_00, Cfg::kMasksMb0 + M::kP0_FF_00, g);
}

template <int32_t CONST_SL = -1>
__attribute__((always_inline)) __aicore__ inline void BitTransposeStockham15C32Inv(
    uint32_t inOff, uint32_t outOff, uint32_t effUnits, uint32_t slot)
{
    using Cfg = BitPlaneArenaConfig<32U, true>;
    using M = BitPlaneMaskOffsets;
    const StockhamGeom g = MakeStockhamGeom(effUnits);
    const UnaryRepeatParams u1{1, 1, 8, 8};
    const BinaryRepeatParams bInter{2, 1, 1, 16, 8, 8};

    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(inOff, g.hElems), BindUb<uint16_t>(Cfg::kBufP0 + g.halfB, g.hElems), static_cast<uint16_t>(8U),
        128ULL, g.rHalf, u1);
    ShiftRight<uint16_t, false>(
        BindUb<uint16_t>(inOff + g.halfB, g.hElems), BindUb<uint16_t>(Cfg::kBufP0, g.hElems), static_cast<uint16_t>(8U),
        128ULL, g.rHalf, u1);
    if constexpr (CONST_SL >= 0) {
        WaitFlag<HardEvent::MTE3_V>(SlotEventId<static_cast<uint32_t>(CONST_SL)>());
    } else {
        WaitOutputSlotFree(slot);
    }
    AndOppP0(outOff, Cfg::kBufP0, Cfg::kMasksMb0 + M::kS_00FF, g.rQ);
    AndOppP0(outOff + g.halfB, Cfg::kBufP0 + g.halfB, Cfg::kMasksMb0 + M::kS_FF00, g.rQ);
    PipeBarrier<PIPE_V>();
    Add<int16_t, false>(
        BindUb<int16_t>(Cfg::kBufP0, g.elems), BindUb<int16_t>(outOff, g.hElems), BindUb<int16_t>(inOff, g.hElems),
        128ULL, g.rHalf, bInter);
    Add<int16_t, false>(
        BindUb<int16_t>(Cfg::kBufP0 + 32U, g.elems - 16U), BindUb<int16_t>(outOff + g.halfB, g.hElems),
        BindUb<int16_t>(inOff + g.halfB, g.hElems), 128ULL, g.rHalf, bInter);
    PipeBarrier<PIPE_V>();

    Stockham15OppStage<true>(
        outOff, Cfg::kBufP0, inOff, Cfg::kMasksMb2 + M::kS_0F0F, Cfg::kMasksMb2 + M::kS_F0F0,
        Cfg::kMasksMb0 + M::kS_0F0F, Cfg::kMasksMb0 + M::kS_F0F0, 4U, g);
    Stockham15OppStage<true>(
        Cfg::kBufP0, outOff, inOff, Cfg::kMasksMb1 + M::kS_3333, Cfg::kMasksMb1 + M::kS_CCCC,
        Cfg::kMasksMb0 + M::kS_3333, Cfg::kMasksMb0 + M::kS_CCCC, 2U, g);
    Stockham15OppStage<false>(
        outOff, Cfg::kBufP0, inOff, Cfg::kMasksMb2 + M::kS_5555, Cfg::kMasksMb2 + M::kS_AAAA,
        Cfg::kMasksMb0 + M::kS_5555, Cfg::kMasksMb0 + M::kS_AAAA, 1U, g);
}

__attribute__((always_inline)) __aicore__ inline void C1FwdStage4Pad(
    uint32_t inOff, uint32_t outOff, uint32_t padHalfB, const StockhamGeom& g)
{
    using Cfg = BitPlaneArenaConfig<1U, false>;
    using M = BitPlaneMaskOffsets;
    const UnaryRepeatParams uDeint{1, 2, 8, 16};
    const BinaryRepeatParams b1{1, 1, 1, 8, 8, 8};
    const BinaryRepeatParams bDeint{1, 2, 2, 8, 16, 0};

    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(inOff, g.hElems), BindUb<uint16_t>(outOff + 32U, g.elems - 16U), static_cast<uint16_t>(8U),
        128ULL, g.rHalf, uDeint);
    ShiftRight<uint16_t, false>(
        BindUb<uint16_t>(inOff + g.halfB, g.hElems), BindUb<uint16_t>(outOff, g.elems), static_cast<uint16_t>(8U),
        128ULL, g.rHalf, uDeint);
    And<uint16_t, false>(
        BindUb<uint16_t>(Cfg::kBufP0, g.hElems), BindUb<uint16_t>(outOff, g.elems),
        BindUb<uint16_t>(Cfg::kMasksMb0 + M::kM0_00FF + 32U, 240U), 128ULL, g.rHalf, bDeint);
    And<uint16_t, false>(
        BindUb<uint16_t>(Cfg::kBufP0 + g.halfB, g.hElems), BindUb<uint16_t>(outOff + 32U, g.elems - 16U),
        BindUb<uint16_t>(Cfg::kMasksMb0 + M::kM0_FF00, 256U), 128ULL, g.rHalf, bDeint);
    PipeBarrier<PIPE_V>();
    Add<int16_t, false>(
        BindUb<int16_t>(outOff, g.hElems), BindUb<int16_t>(Cfg::kBufP0, g.hElems), BindUb<int16_t>(inOff, g.hElems),
        128ULL, g.rHalf, b1);
    Add<int16_t, false>(
        BindUb<int16_t>(outOff + padHalfB, g.hElems), BindUb<int16_t>(Cfg::kBufP0 + g.halfB, g.hElems),
        BindUb<int16_t>(inOff + g.halfB, g.hElems), 128ULL, g.rHalf, b1);
    PipeBarrier<PIPE_V>();
}

__attribute__((always_inline)) __aicore__ inline void C1FwdStage1Pad(
    uint32_t inOff, uint32_t outOff, uint32_t padHalfB, const StockhamGeom& g)
{
    using Cfg = BitPlaneArenaConfig<1U, false>;
    using M = BitPlaneMaskOffsets;
    const uint32_t qSpan = g.hElems - 128U;
    const UnaryRepeatParams u1{1, 1, 8, 8};
    const UnaryRepeatParams uStr2{1, 1, 16, 16};
    const BinaryRepeatParams b1{1, 1, 1, 8, 8, 8};
    const BinaryRepeatParams bStr2M{1, 1, 1, 16, 16, 0};
    const BinaryRepeatParams bStr2B{1, 1, 1, 16, 16, 16};

    ShiftRight<uint16_t, false>(
        BindUb<uint16_t>(inOff, g.hElems), BindUb<uint16_t>(outOff, g.hElems), static_cast<uint16_t>(1U), 128ULL,
        g.rHalf, u1);
    And<uint16_t, false>(
        BindUb<uint16_t>(inOff + padHalfB + 256U, qSpan), BindUb<uint16_t>(outOff + padHalfB, qSpan),
        BindUb<uint16_t>(Cfg::kMasksMb1 + M::kM1_5555, 128U), 128ULL, g.rQ, bStr2M);
    And<uint16_t, false>(
        BindUb<uint16_t>(inOff + padHalfB, qSpan), BindUb<uint16_t>(outOff + padHalfB + 256U, qSpan),
        BindUb<uint16_t>(Cfg::kMasksMb1 + M::kM1_5555 + 256U, 128U), 128ULL, g.rQ, bStr2M);
    PipeBarrier<PIPE_V>();
    AndOppP1(Cfg::kBufP0, inOff, Cfg::kMasksMb2 + M::kM2_5555, g.rQ);
    PipeBarrier<PIPE_V>();
    Sub<int16_t, false>(
        BindUb<int16_t>(inOff + 256U, qSpan), BindUb<int16_t>(Cfg::kBufP0, qSpan),
        BindUb<int16_t>(inOff + padHalfB + 256U, qSpan), 128ULL, g.rQ, bStr2B);
    Sub<int16_t, false>(
        BindUb<int16_t>(inOff + 512U, qSpan), BindUb<int16_t>(Cfg::kBufP0 + 256U, qSpan),
        BindUb<int16_t>(inOff + padHalfB, qSpan), 128ULL, g.rQ, bStr2B);
    PipeBarrier<PIPE_V>();
    Add<int16_t, false>(
        BindUb<int16_t>(Cfg::kBufP0 + g.halfB, g.hElems), BindUb<int16_t>(outOff + padHalfB, g.hElems),
        BindUb<int16_t>(inOff + 256U, g.hElems), 128ULL, g.rHalf, b1);
    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(inOff + padHalfB + 256U, qSpan), BindUb<uint16_t>(inOff + 256U, qSpan),
        static_cast<uint16_t>(1U), 128ULL, g.rQ, uStr2);
    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(inOff + padHalfB + 512U, qSpan), BindUb<uint16_t>(inOff + 512U, qSpan),
        static_cast<uint16_t>(1U), 128ULL, g.rQ, uStr2);
    PipeBarrier<PIPE_V>();
    Sub<int16_t, false>(
        BindUb<int16_t>(Cfg::kBufP0, g.hElems), BindUb<int16_t>(outOff, g.hElems),
        BindUb<int16_t>(inOff + padHalfB + 256U, g.hElems), 128ULL, g.rHalf, b1);
    PipeBarrier<PIPE_V>();
}

__attribute__((always_inline)) __aicore__ inline void BitTransposeStockham15C1Fwd(
    uint32_t inOff, uint32_t outOff, uint32_t effUnits)
{
    using Cfg = BitPlaneArenaConfig<1U, false>;
    using M = BitPlaneMaskOffsets;
    const StockhamGeom g = MakeStockhamGeom(effUnits);
    const uint32_t padHalfB = g.halfB + 256U;
    const BinaryRepeatParams bOutPack{1, 2, 2, 8, 16, 16};
    C1FwdStage4Pad(inOff, outOff, padHalfB, g);
    C1FwdStage1Pad(inOff, outOff, padHalfB, g);
    Stockham135Stage<true>(
        outOff, Cfg::kBufP0, inOff, Cfg::kMasksMb2 + M::kM2_3333, Cfg::kMasksMb1 + M::kM1_3333, 2U, g.halfB, g.hElems,
        g.hElems, g.elems, g.rHalf, bOutPack);
    Stockham135Stage<false>(
        Cfg::kBufP0, outOff, inOff, Cfg::kMasksMb1 + M::kM1_0F0F, Cfg::kMasksMb2 + M::kM2_0F0F, 4U, g.halfB, g.hElems,
        g.hElems, g.elems, g.rHalf, bOutPack);
}

__attribute__((always_inline)) __aicore__ inline void BitTransposeStockham15C1Inv(
    uint32_t inOff, uint32_t outOff, uint32_t effUnits)
{
    using Cfg = BitPlaneArenaConfig<1U, true>;
    using M = BitPlaneMaskOffsets;
    const StockhamGeom g = MakeStockhamGeom(effUnits);
    const UnaryRepeatParams uLocal{1, 1, 16, 16};
    const BinaryRepeatParams b1{1, 1, 1, 8, 8, 8};
    const BinaryRepeatParams bLocalM{1, 1, 1, 16, 16, 0};

    Stockham15LocalStage(
        Cfg::kBufP0, outOff, inOff, Cfg::kMasksMb1 + M::kS_3333, Cfg::kMasksMb1 + M::kS_CCCC,
        Cfg::kMasksMb0 + M::kS_3333, Cfg::kMasksMb0 + M::kS_CCCC, 2U, g);
    Stockham15LocalStage(
        outOff, Cfg::kBufP0, inOff, Cfg::kMasksMb2 + M::kS_0F0F, Cfg::kMasksMb2 + M::kS_F0F0,
        Cfg::kMasksMb0 + M::kS_0F0F, Cfg::kMasksMb0 + M::kS_F0F0, 4U, g);
    Stockham15LocalStage(
        Cfg::kBufP0, outOff, inOff, Cfg::kMasksMb1 + M::kS_5555, Cfg::kMasksMb1 + M::kS_AAAA,
        Cfg::kMasksMb0 + M::kS_5555, Cfg::kMasksMb0 + M::kS_AAAA, 1U, g);

    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(inOff, g.elems), BindUb<uint16_t>(Cfg::kBufP0 + 256U, g.elems - 128U),
        static_cast<uint16_t>(8U), 128ULL, g.rHalf, uLocal);
    ShiftRight<uint16_t, false>(
        BindUb<uint16_t>(inOff + 256U, g.elems - 128U), BindUb<uint16_t>(Cfg::kBufP0, g.elems),
        static_cast<uint16_t>(8U), 128ULL, g.rHalf, uLocal);
    And<uint16_t, false>(
        BindUb<uint16_t>(outOff, g.elems), BindUb<uint16_t>(Cfg::kBufP0, g.elems),
        BindUb<uint16_t>(Cfg::kMasksMb0 + M::kS_00FF + 256U, 128U), 128ULL, g.rHalf, bLocalM);
    And<uint16_t, false>(
        BindUb<uint16_t>(outOff + 256U, g.elems - 128U), BindUb<uint16_t>(Cfg::kBufP0 + 256U, g.elems - 128U),
        BindUb<uint16_t>(Cfg::kMasksMb0 + M::kS_FF00, 128U), 128ULL, g.rHalf, bLocalM);
    PipeBarrier<PIPE_V>();
    Add<int16_t, false>(
        BindUb<int16_t>(Cfg::kBufP0, g.elems), BindUb<int16_t>(outOff, g.elems), BindUb<int16_t>(inOff, g.elems),
        128ULL, g.rS, b1);
}

} // namespace NsBitPlaneTransform

#endif // !defined(__DAV_C220_CUBE__)

#endif // BIT_PLANE_TRANSFORM_STOCKHAM_HPP
