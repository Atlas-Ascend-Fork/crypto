/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BIT_PLANE_TRANSFORM_STOCKHAM_STAGES_HPP
#define BIT_PLANE_TRANSFORM_STOCKHAM_STAGES_HPP

#include "bit_plane_transform_common.h"

#if !defined(__DAV_C220_CUBE__)

namespace NsBitPlaneTransform {

struct StockhamGeom {
    uint32_t s;
    uint32_t halfS;
    uint32_t halfB;
    uint32_t elems;
    uint32_t hElems;
    uint8_t rS;
    uint8_t rHalf;
    uint8_t rQ;
};

__attribute__((always_inline)) __aicore__ inline StockhamGeom MakeStockhamGeom(uint32_t effUnits)
{
    const uint32_t s = effUnits << 2U;
    const uint32_t halfS = effUnits << 1U;
    return StockhamGeom{
        s,
        halfS,
        halfS << 8U,
        s << 7U,
        halfS << 7U,
        static_cast<uint8_t>(s),
        static_cast<uint8_t>(halfS),
        static_cast<uint8_t>(effUnits),
    };
}

__attribute__((always_inline)) __aicore__ inline void ShiftHalfPair(
    uint32_t dstOff, uint32_t srcOff, uint16_t shift, const StockhamGeom& g)
{
    const UnaryRepeatParams u1{1, 1, 8, 8};
    PipeBarrier<PIPE_V>();
    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(dstOff, g.hElems), BindUb<uint16_t>(srcOff, g.hElems), shift, 128ULL, g.rHalf, u1);
    ShiftRight<uint16_t, false>(
        BindUb<uint16_t>(dstOff + g.halfB, g.hElems), BindUb<uint16_t>(srcOff + g.halfB, g.hElems), shift, 128ULL,
        g.rHalf, u1);
    PipeBarrier<PIPE_V>();
}

template <bool EMIT_BAR = true>
__attribute__((always_inline)) __aicore__ inline void Stockham135Stage(
    uint32_t dstOff, uint32_t srcOff, uint32_t scrOff, uint32_t maskOddOff, uint32_t maskEvenOff, uint16_t shift,
    uint32_t hiOff, uint32_t hiElems, uint32_t loElems, uint32_t elems, uint8_t rHalf, const BinaryRepeatParams& bPack)
{
    const UnaryRepeatParams uInter{2, 2, 16, 16};
    const BinaryRepeatParams bInterM{2, 2, 2, 16, 16, 0};
    const BinaryRepeatParams bInter2{2, 2, 2, 16, 16, 16};
    ShiftRight<uint16_t, false>(
        BindUb<uint16_t>(scrOff, elems), BindUb<uint16_t>(srcOff, elems), shift, 128ULL, rHalf, uInter);
    And<uint16_t, false>(
        BindUb<uint16_t>(scrOff + 32U, elems - 16U), BindUb<uint16_t>(srcOff + 32U, elems - 16U),
        BindUb<uint16_t>(maskOddOff, 256U), 128ULL, rHalf, bInterM);
    PipeBarrier<PIPE_V>();
    And<uint16_t, false>(
        BindUb<uint16_t>(dstOff, elems), BindUb<uint16_t>(scrOff, elems), BindUb<uint16_t>(maskEvenOff + 32U, 240U),
        128ULL, rHalf, bInterM);
    PipeBarrier<PIPE_V>();
    Sub<int16_t, false>(
        BindUb<int16_t>(scrOff, elems), BindUb<int16_t>(dstOff, elems), BindUb<int16_t>(scrOff + 32U, elems - 16U),
        128ULL, rHalf, bInter2);
    PipeBarrier<PIPE_V>();
    Add<int16_t, false>(
        BindUb<int16_t>(dstOff + hiOff, hiElems), BindUb<int16_t>(srcOff + 32U, elems - 16U),
        BindUb<int16_t>(scrOff, elems), 128ULL, rHalf, bPack);
    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(scrOff + 32U, elems - 16U), BindUb<uint16_t>(scrOff, elems), shift, 128ULL, rHalf, uInter);
    PipeBarrier<PIPE_V>();
    Sub<int16_t, false>(
        BindUb<int16_t>(dstOff, loElems), BindUb<int16_t>(srcOff, elems), BindUb<int16_t>(scrOff + 32U, elems - 16U),
        128ULL, rHalf, bPack);
    if constexpr (EMIT_BAR) {
        PipeBarrier<PIPE_V>();
    }
}

__attribute__((always_inline)) __aicore__ inline void Stockham15DeintStage(
    uint32_t dstOff, uint32_t srcOff, uint32_t keepOff, uint32_t maskKeep, uint32_t maskShift, uint16_t shift,
    const StockhamGeom& g)
{
    const BinaryRepeatParams b1{1, 1, 1, 8, 8, 8};
    const BinaryRepeatParams bDeint{1, 2, 2, 8, 16, 0};
    And<uint16_t, false>(
        BindUb<uint16_t>(keepOff, g.hElems), BindUb<uint16_t>(srcOff, g.elems), BindUb<uint16_t>(maskKeep + 32U, 240U),
        128ULL, g.rHalf, bDeint);
    And<uint16_t, false>(
        BindUb<uint16_t>(keepOff + g.halfB, g.hElems), BindUb<uint16_t>(srcOff + 32U, g.elems - 16U),
        BindUb<uint16_t>(maskKeep, 256U), 128ULL, g.rHalf, bDeint);
    And<uint16_t, false>(
        BindUb<uint16_t>(dstOff, g.hElems), BindUb<uint16_t>(srcOff + 32U, g.elems - 16U),
        BindUb<uint16_t>(maskShift, 256U), 128ULL, g.rHalf, bDeint);
    And<uint16_t, false>(
        BindUb<uint16_t>(dstOff + g.halfB, g.hElems), BindUb<uint16_t>(srcOff, g.elems),
        BindUb<uint16_t>(maskShift + 32U, 240U), 128ULL, g.rHalf, bDeint);
    ShiftHalfPair(srcOff, dstOff, shift, g);
    Add<int16_t, false>(
        BindUb<int16_t>(dstOff, g.elems), BindUb<int16_t>(srcOff, g.elems), BindUb<int16_t>(keepOff, g.elems), 128ULL,
        g.rS, b1);
    PipeBarrier<PIPE_V>();
}

template <bool EMIT_BAR = true>
__attribute__((always_inline)) __aicore__ inline void Stockham15OppStage(
    uint32_t dstOff, uint32_t srcOff, uint32_t keepOff, uint32_t mKeepLo, uint32_t mKeepHi, uint32_t mShLo,
    uint32_t mShHi, uint16_t shift, const StockhamGeom& g)
{
    const BinaryRepeatParams bInter{2, 1, 1, 16, 8, 8};
    AndOppP0(keepOff, srcOff, mKeepLo, g.rQ);
    AndOppP0(keepOff + g.halfB, srcOff + g.halfB, mKeepHi, g.rQ);
    AndOppP0(dstOff, srcOff + g.halfB, mShLo, g.rQ);
    AndOppP0(dstOff + g.halfB, srcOff, mShHi, g.rQ);
    ShiftHalfPair(srcOff, dstOff, shift, g);
    Add<int16_t, false>(
        BindUb<int16_t>(dstOff, g.elems), BindUb<int16_t>(srcOff, g.hElems), BindUb<int16_t>(keepOff, g.hElems), 128ULL,
        g.rHalf, bInter);
    Add<int16_t, false>(
        BindUb<int16_t>(dstOff + 32U, g.elems - 16U), BindUb<int16_t>(srcOff + g.halfB, g.hElems),
        BindUb<int16_t>(keepOff + g.halfB, g.hElems), 128ULL, g.rHalf, bInter);
    if constexpr (EMIT_BAR) {
        PipeBarrier<PIPE_V>();
    }
}

__attribute__((always_inline)) __aicore__ inline void Stockham15LocalStage(
    uint32_t dstOff, uint32_t srcOff, uint32_t keepOff, uint32_t mKeepLo, uint32_t mKeepHi, uint32_t mShLo,
    uint32_t mShHi, uint16_t shift, const StockhamGeom& g)
{
    const UnaryRepeatParams uLocal{1, 1, 16, 16};
    const BinaryRepeatParams b1{1, 1, 1, 8, 8, 8};
    const BinaryRepeatParams bLocalDeint{1, 2, 2, 16, 16, 0};
    And<uint16_t, false>(
        BindUb<uint16_t>(keepOff, g.elems), BindUb<uint16_t>(srcOff, g.elems), BindUb<uint16_t>(mKeepLo + 32U, 240U),
        128ULL, g.rHalf, bLocalDeint);
    And<uint16_t, false>(
        BindUb<uint16_t>(keepOff + 256U, g.elems - 128U), BindUb<uint16_t>(srcOff + 32U, g.elems - 16U),
        BindUb<uint16_t>(mKeepHi, 256U), 128ULL, g.rHalf, bLocalDeint);
    And<uint16_t, false>(
        BindUb<uint16_t>(dstOff, g.elems), BindUb<uint16_t>(srcOff + 32U, g.elems - 16U), BindUb<uint16_t>(mShLo, 256U),
        128ULL, g.rHalf, bLocalDeint);
    And<uint16_t, false>(
        BindUb<uint16_t>(dstOff + 256U, g.elems - 128U), BindUb<uint16_t>(srcOff, g.elems),
        BindUb<uint16_t>(mShHi + 32U, 240U), 128ULL, g.rHalf, bLocalDeint);
    PipeBarrier<PIPE_V>();
    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(srcOff, g.elems), BindUb<uint16_t>(dstOff, g.elems), shift, 128ULL, g.rHalf, uLocal);
    ShiftRight<uint16_t, false>(
        BindUb<uint16_t>(srcOff + 256U, g.elems - 128U), BindUb<uint16_t>(dstOff + 256U, g.elems - 128U), shift, 128ULL,
        g.rHalf, uLocal);
    PipeBarrier<PIPE_V>();
    Add<int16_t, false>(
        BindUb<int16_t>(dstOff, g.elems), BindUb<int16_t>(srcOff, g.elems), BindUb<int16_t>(keepOff, g.elems), 128ULL,
        g.rS, b1);
    PipeBarrier<PIPE_V>();
}

__attribute__((always_inline)) __aicore__ inline void StockhamStage4Deint(
    uint32_t finalDst, uint32_t srcOff, uint32_t shDst, uint32_t andDst, uint32_t m00Off, uint32_t mFFOff,
    const StockhamGeom& g)
{
    const UnaryRepeatParams uDeint{1, 2, 8, 16};
    const BinaryRepeatParams bDeint{1, 2, 2, 8, 16, 0};
    const BinaryRepeatParams b1{1, 1, 1, 8, 8, 8};
    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(shDst, g.hElems), BindUb<uint16_t>(srcOff + 32U, g.elems - 16U), static_cast<uint16_t>(8U),
        128ULL, g.rHalf, uDeint);
    ShiftRight<uint16_t, false>(
        BindUb<uint16_t>(shDst + g.halfB, g.hElems), BindUb<uint16_t>(srcOff, g.elems), static_cast<uint16_t>(8U),
        128ULL, g.rHalf, uDeint);
    And<uint16_t, false>(
        BindUb<uint16_t>(andDst, g.hElems), BindUb<uint16_t>(srcOff, g.elems), BindUb<uint16_t>(m00Off + 32U, 240U),
        128ULL, g.rHalf, bDeint);
    And<uint16_t, false>(
        BindUb<uint16_t>(andDst + g.halfB, g.hElems), BindUb<uint16_t>(srcOff + 32U, g.elems - 16U),
        BindUb<uint16_t>(mFFOff, 256U), 128ULL, g.rHalf, bDeint);
    PipeBarrier<PIPE_V>();
    Add<int16_t, false>(
        BindUb<int16_t>(finalDst, g.elems), BindUb<int16_t>(andDst, g.elems), BindUb<int16_t>(shDst, g.elems), 128ULL,
        g.rS, b1);
}

__attribute__((always_inline)) __aicore__ inline void StockhamStage4Local1K(
    uint32_t inOff, uint32_t outOff, uint32_t bufP1, uint32_t m1, const StockhamGeom& g)
{
    using M = BitPlaneMaskOffsets;
    const UnaryRepeatParams u1K{1, 2, 32, 32};
    const BinaryRepeatParams b1K{1, 2, 2, 32, 32, 0};
    const BinaryRepeatParams b1{1, 1, 1, 8, 8, 8};
    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(bufP1 + 0U, g.elems), BindUb<uint16_t>(inOff + 512U, g.elems - 256U),
        static_cast<uint16_t>(8U), 128ULL, g.rQ, u1K);
    ShiftRight<uint16_t, false>(
        BindUb<uint16_t>(bufP1 + 256U, g.elems - 128U), BindUb<uint16_t>(inOff + 0U, g.elems),
        static_cast<uint16_t>(8U), 128ULL, g.rQ, u1K);
    ShiftLeft<uint16_t, false>(
        BindUb<uint16_t>(bufP1 + 512U, g.elems - 256U), BindUb<uint16_t>(inOff + 544U, g.elems - 272U),
        static_cast<uint16_t>(8U), 128ULL, g.rQ, u1K);
    ShiftRight<uint16_t, false>(
        BindUb<uint16_t>(bufP1 + 768U, g.elems - 384U), BindUb<uint16_t>(inOff + 32U, g.elems - 16U),
        static_cast<uint16_t>(8U), 128ULL, g.rQ, u1K);
    And<uint16_t, false>(
        BindUb<uint16_t>(outOff + 0U, g.elems), BindUb<uint16_t>(inOff + 0U, g.elems),
        BindUb<uint16_t>(m1 + M::kM1_00FF + 32U, 240U), 128ULL, g.rQ, b1K);
    And<uint16_t, false>(
        BindUb<uint16_t>(outOff + 256U, g.elems - 128U), BindUb<uint16_t>(inOff + 512U, g.elems - 256U),
        BindUb<uint16_t>(m1 + M::kM1_FF00 + 32U, 240U), 128ULL, g.rQ, b1K);
    And<uint16_t, false>(
        BindUb<uint16_t>(outOff + 512U, g.elems - 256U), BindUb<uint16_t>(inOff + 32U, g.elems - 16U),
        BindUb<uint16_t>(m1 + M::kM1_00FF, 256U), 128ULL, g.rQ, b1K);
    And<uint16_t, false>(
        BindUb<uint16_t>(outOff + 768U, g.elems - 384U), BindUb<uint16_t>(inOff + 544U, g.elems - 272U),
        BindUb<uint16_t>(m1 + M::kM1_FF00, 256U), 128ULL, g.rQ, b1K);
    PipeBarrier<PIPE_V>();
    Add<int16_t, false>(
        BindUb<int16_t>(inOff, g.elems), BindUb<int16_t>(outOff, g.elems), BindUb<int16_t>(bufP1, g.elems), 128ULL,
        g.rS, b1);
}

} // namespace NsBitPlaneTransform

#endif // !defined(__DAV_C220_CUBE__)

#endif // BIT_PLANE_TRANSFORM_STOCKHAM_STAGES_HPP
