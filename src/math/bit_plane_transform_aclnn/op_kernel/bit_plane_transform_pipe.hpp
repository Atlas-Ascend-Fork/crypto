/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BIT_PLANE_TRANSFORM_PIPE_HPP
#define BIT_PLANE_TRANSFORM_PIPE_HPP

#include "bit_plane_transform_pipe_steps.hpp"

#if !defined(__DAV_C220_CUBE__)

namespace NsBitPlaneTransform {

template <uint32_t C_VAL, bool IS_INVERSE>
class BitPlanePipeEngine : public BitPlanePipeSteps<C_VAL, IS_INVERSE> {
public:
    using Cfg = BitPlaneArenaConfig<C_VAL, IS_INVERSE>;

    __attribute__((noinline)) __aicore__ void RunPipelined(
        uint32_t gBegin, uint32_t myGroups, uint32_t validRows, uint32_t totalGroups)
    {
        constexpr uint32_t tileMaxGroups = Cfg::kMaxTileGroups;
        FireFirstTileLoad(gBegin, myGroups, validRows, totalGroups);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        ICachePreLoad(Cfg::kHasUnrolledPipe ? 3 : 2);
        SetMaskNorm();

        const uint32_t numTiles = SafeCeilDivU32Dev(myGroups, tileMaxGroups);
        const uint32_t tailGroups = myGroups - (numTiles - 1U) * tileMaxGroups;
        const bool hasPartialTail = ((validRows & 31U) != 0U) && (gBegin + myGroups == totalGroups);

        const uint32_t tailUnits = SafeCeilDivU32Dev(tailGroups, Cfg::kGrpPerUnit);
        InitVaAndMasksPipe<C_VAL, IS_INVERSE>(UbPhyBase(), tailUnits | 1U);

        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);

        const uint32_t tAfterFast = RunUnrolledFullTiles(gBegin, numTiles);
        RunTailTiles(gBegin, tAfterFast, numTiles, tailGroups, hasPartialTail, validRows);

        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    }

private:
    __attribute__((always_inline)) __aicore__ inline void FireFirstTileLoad(
        uint32_t gBegin, uint32_t myGroups, uint32_t validRows, uint32_t totalGroups)
    {
        if constexpr (Cfg::kDualHotKey) {
            this->LoadTileFast(Cfg::kInUb0, gBegin, Cfg::kMaxTileGroups);
            return;
        }
        if (__builtin_expect(myGroups > Cfg::kMaxTileGroups, 1)) {
            this->LoadTileFast(Cfg::kInUb0, gBegin, Cfg::kMaxTileGroups);
        } else {
            LoadTile0SmallCold(gBegin, myGroups, validRows, totalGroups);
        }
    }

    BPT_COLD_NOINLINE __aicore__ void LoadTile0SmallCold(
        uint32_t gBegin, uint32_t myGroups, uint32_t validRows, uint32_t totalGroups)
    {
        if constexpr (!IS_INVERSE) {
            if (((validRows & 31U) != 0U) && (gBegin + myGroups == totalGroups)) {
                const uint32_t validTileRows = validRows - gBegin * 32U;
                if (validTileRows < myGroups * 32U) {
                    CopyGmToUbNoPadPipeCold(
                        Cfg::kInUb0, myGroups * Cfg::kGroupBytes, this->xGm_,
                        static_cast<uint64_t>(gBegin) * Cfg::kGroupBytes, validTileRows * C_VAL);
                    return;
                }
            }
        }
        this->LoadTileFast(Cfg::kInUb0, gBegin, myGroups);
    }

    __attribute__((always_inline)) __aicore__ inline uint32_t RunUnrolledFullTiles(uint32_t gBegin, uint32_t numTiles)
    {
        const uint32_t fastEnd = (numTiles > 2U) ? (numTiles - 2U) : 0U;
        uint32_t t = 0U;
        uint32_t gOff = gBegin;
        constexpr uint32_t step = Cfg::kMaxTileGroups;

        for (; t + 2U <= fastEnd; t += 2U) {
            if constexpr (C_VAL == 32U) {
                this->template StepFullSlotC32<0U>(gOff, gOff + step, t);
                gOff += step;
                this->template StepFullSlotC32<1U>(gOff, gOff + step, t + 1U);
            } else if constexpr (C_VAL == 16U) {
                this->template StepFullSlotC16<0U>(gOff, t);
                gOff += step;
                this->template StepFullSlotC16<1U>(gOff, t + 1U);
            } else {
                this->template StepFullSlotC8Inv<0U>(gOff, t);
                gOff += step;
                this->template StepFullSlotC8Inv<1U>(gOff, t + 1U);
            }
            gOff += step;
        }
        if (t < fastEnd) {
            if constexpr (C_VAL == 32U && !IS_INVERSE) {
                this->template StepFullSlotC32<0U>(gOff, gOff + step, t);
                ++t;
            } else if constexpr (C_VAL == 16U) {
                this->template StepFullSlotC16<0U>(gOff, t);
                ++t;
            } else if constexpr (Cfg::kUseC8Inv17S) {
                this->template StepFullSlotC8Inv<0U>(gOff, t);
                ++t;
            }
        }
        return t;
    }

    BPT_COLD_NOINLINE __aicore__ void ComputeTileStockham15Cold(
        uint32_t slot, uint32_t curGroups, bool hasNext, uint32_t gNext, uint32_t nextGroups, bool nextPTail,
        uint32_t validRows)
    {
        const uint32_t inOff = (slot == 0U) ? Cfg::kInUb0 : Cfg::kInUb1;
        const uint32_t outOff = (slot == 0U) ? Cfg::kOutUb0 : Cfg::kOutUb1;
        if constexpr (C_VAL == 32U) {
            (void)hasNext;
            (void)gNext;
            (void)nextGroups;
            (void)nextPTail;
            (void)validRows;
            this->ComputeTileC32(slot, inOff, outOff, curGroups);
        } else if constexpr (C_VAL == 16U && !IS_INVERSE) {
            this->ComputeTileC16Fwd(slot, inOff, outOff, curGroups, hasNext, gNext, nextGroups, nextPTail, validRows);
        } else if constexpr (C_VAL == 16U && IS_INVERSE) {
            this->ComputeTileC16Inv(slot, inOff, outOff, curGroups, hasNext, gNext, nextGroups, nextPTail, validRows);
        } else {
            this->ComputeTileC8Inv(slot, inOff, outOff, curGroups, hasNext, gNext, nextGroups, nextPTail, validRows);
        }
    }

    __attribute__((always_inline)) __aicore__ inline void StoreTailTile(
        uint32_t slot, uint32_t gOff, uint32_t curGroups, bool isPartialInv, uint32_t validRows)
    {
        const uint32_t curOutOff = (slot == 0U) ? Cfg::kOutUb0 : Cfg::kOutUb1;
        const auto evId = (slot == 0U) ? EVENT_ID0 : EVENT_ID1;
        SetFlag<HardEvent::V_MTE3>(evId);
        WaitFlag<HardEvent::V_MTE3>(evId);
        if (isPartialInv) {
            CopyUbToGmPadCold(
                this->yGm_, static_cast<uint64_t>(gOff) * Cfg::kGroupBytes, curOutOff, curGroups * Cfg::kGroupBytes,
                (validRows - gOff * 32U) * C_VAL);
        } else {
            this->StoreTileFast(curOutOff, gOff, curGroups);
        }
        SetFlag<HardEvent::MTE3_V>(evId);
    }

    __attribute__((always_inline)) __aicore__ inline void PrepareTailTileInput(
        uint32_t t, uint32_t slot, uint32_t gOff, uint32_t curGroups, bool isPartialFwd, uint32_t validRows) const
    {
        WaitFlag<HardEvent::MTE2_V>((slot == 0U) ? EVENT_ID0 : EVENT_ID1);
        if (t > 0U) {
            PipeBarrier<PIPE_V>();
        }
        if (isPartialFwd) {
            const uint32_t inOff = (slot == 0U) ? Cfg::kInUb0 : Cfg::kInUb1;
            ZeroTailPaddingFullPipeCold(inOff, (validRows - gOff * 32U) * C_VAL, curGroups * Cfg::kGroupBytes);
        }
    }

    __attribute__((always_inline)) __aicore__ inline void RunTailTiles(
        uint32_t gBegin, uint32_t tStart, uint32_t numTiles, uint32_t tailGroups, bool hasPartialTail,
        uint32_t validRows)
    {
        constexpr uint32_t tileMaxGroups = Cfg::kMaxTileGroups;
        uint32_t gOff = gBegin + tStart * tileMaxGroups;
        for (uint32_t t = tStart; t < numTiles; ++t, gOff += tileMaxGroups) {
            const uint32_t slot = t & 1U;
            const bool isLast = (t + 1U == numTiles);
            const uint32_t curGroups = isLast ? tailGroups : tileMaxGroups;
            const bool hasNext = !isLast;
            const uint32_t gNext = gOff + tileMaxGroups;
            const uint32_t nextGrps = (t + 2U == numTiles) ? tailGroups : tileMaxGroups;
            const bool nextPTail = hasPartialTail && (t + 2U == numTiles);

            if constexpr (Cfg::kEarlyMte2) {
                if (hasNext) {
                    this->IssueNextLoad(slot ^ 1U, gNext, nextGrps, nextPTail, validRows);
                }
            }
            PrepareTailTileInput(t, slot, gOff, curGroups, !IS_INVERSE && hasPartialTail && isLast, validRows);
            ComputeTileStockham15Cold(slot, curGroups, hasNext, gNext, nextGrps, nextPTail, validRows);
            StoreTailTile(slot, gOff, curGroups, IS_INVERSE && hasPartialTail && isLast, validRows);
        }
    }
};

} // namespace NsBitPlaneTransform

#endif // !defined(__DAV_C220_CUBE__)

#endif // BIT_PLANE_TRANSFORM_PIPE_HPP
