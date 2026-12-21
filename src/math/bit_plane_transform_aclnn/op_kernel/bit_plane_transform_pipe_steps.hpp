/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BIT_PLANE_TRANSFORM_PIPE_STEPS_HPP
#define BIT_PLANE_TRANSFORM_PIPE_STEPS_HPP

#include "bit_plane_transform_single.hpp"

#if !defined(__DAV_C220_CUBE__)

namespace NsBitPlaneTransform {

template <uint32_t C_VAL, bool IS_INVERSE>
class BitPlanePipeSteps : public BitPlaneSingleEngine<C_VAL, IS_INVERSE> {
public:
    using Cfg = BitPlaneArenaConfig<C_VAL, IS_INVERSE>;
    using M = BitPlaneMaskOffsets;

protected:
    __attribute__((always_inline)) __aicore__ inline void IssueNextLoad(
        uint32_t nextSlot, uint32_t gNext, uint32_t nextGroups, bool nextIsPartialTail, uint32_t validRows)
    {
        const uint32_t nextInOff = (nextSlot == 0U) ? Cfg::kInUb0 : Cfg::kInUb1;
        WaitFlag<HardEvent::V_MTE2>((nextSlot == 0U) ? EVENT_ID0 : EVENT_ID1);
        if constexpr (!IS_INVERSE) {
            if (nextIsPartialTail) {
                const uint64_t gmOff = static_cast<uint64_t>(gNext) * Cfg::kGroupBytes;
                const uint32_t validTileRows = validRows - gNext * 32U;
                if (validTileRows < nextGroups * 32U) {
                    CopyGmToUbNoPadPipeCold(
                        nextInOff, nextGroups * Cfg::kGroupBytes, this->xGm_, gmOff, validTileRows * C_VAL);
                } else {
                    this->LoadTileFast(nextInOff, gNext, nextGroups);
                }
            } else {
                this->LoadTileFast(nextInOff, gNext, nextGroups);
            }
        } else {
            (void)nextIsPartialTail;
            (void)validRows;
            this->LoadTileFast(nextInOff, gNext, nextGroups);
        }
        SetFlag<HardEvent::MTE2_V>((nextSlot == 0U) ? EVENT_ID0 : EVENT_ID1);
    }

    template <uint32_t SL>
    __attribute__((always_inline)) __aicore__ inline void WaitSlotReady(uint32_t t) const
    {
        WaitFlag<HardEvent::MTE2_V>(SlotEventId<SL>());
        if constexpr (SL == 0U) {
            if (t > 0U) {
                PipeBarrier<PIPE_V>();
            }
        } else {
            (void)t;
            PipeBarrier<PIPE_V>();
        }
    }

    template <uint32_t SL>
    __attribute__((always_inline)) __aicore__ inline void CommitSlotOutput(uint32_t gOff)
    {
        constexpr decltype(EVENT_ID0) kEvCur = SlotEventId<SL>();
        SetFlag<HardEvent::V_MTE3>(kEvCur);
        WaitFlag<HardEvent::V_MTE3>(kEvCur);
        this->StoreTileFast(Cfg::template SlotOutOff<SL>(), gOff, Cfg::kMaxTileGroups);
        SetFlag<HardEvent::MTE3_V>(kEvCur);
    }

    template <uint32_t SL>
    __attribute__((always_inline)) __aicore__ inline void IssueNextFastLoad(uint32_t gNext)
    {
        constexpr uint32_t NEXT_SL = SL ^ 1U;
        constexpr decltype(EVENT_ID0) kEvNext = SlotEventId<NEXT_SL>();
        WaitFlag<HardEvent::V_MTE2>(kEvNext);
        this->LoadTileFast(Cfg::template SlotInOff<NEXT_SL>(), gNext, Cfg::kMaxTileGroups);
        SetFlag<HardEvent::MTE2_V>(kEvNext);
    }

    template <uint32_t SL>
    __attribute__((always_inline)) __aicore__ inline void StepFullSlotC8Inv(uint32_t gOff, uint32_t t)
    {
        constexpr decltype(EVENT_ID0) kEvCur = SlotEventId<SL>();
        constexpr uint32_t inOff = Cfg::template SlotInOff<SL>();
        constexpr uint32_t outOff = Cfg::template SlotOutOff<SL>();
        constexpr uint8_t kQuadRep = static_cast<uint8_t>(Cfg::kFullTileUnits);
        constexpr uint32_t sb = 2U + SL * 6U;

        WaitSlotReady<SL>(t);
        WaitFlag<HardEvent::MTE3_V>(kEvCur);
        Stage4C8Interleaved(
            inOff, inOff, Cfg::kBufP0 + 256U, outOff, Cfg::kMasksMb1 + M::kM1_00FF, Cfg::kMasksMb1 + M::kM1_FF00,
            Cfg::kFullTileUnits);
        LoadVaSrc0(Cfg::kVaMeta + (sb + 0U) * 32U);
        LoadVaDst0(Cfg::kVaMeta + (sb + 2U) * 32U);
        LoadVaSrc1(Cfg::kVaMeta + (sb + 1U) * 32U);
        LoadVaDst1(Cfg::kVaMeta + (sb + 3U) * 32U);
        PipeBarrier<PIPE_V>();

        FireB16Bank0(kQuadRep, 32U, 32U);
        FireB16Bank1(kQuadRep, 32U, 32U);
        PipeBarrier<PIPE_V>();
        IssueNextFastLoad<SL>(gOff + Cfg::kMaxTileGroups);

        BitTransposeStockham12BT8<8U, true, false>(inOff, outOff, Cfg::kFullTileUnits);
        LoadVaSrc0(Cfg::kVaMeta + (14U + SL * 2U + 0U) * 32U);
        LoadVaDst0(Cfg::kVaMeta + (sb + 4U) * 32U);
        LoadVaSrc1(Cfg::kVaMeta + (14U + SL * 2U + 1U) * 32U);
        LoadVaDst1(Cfg::kVaMeta + (sb + 5U) * 32U);
        PipeBarrier<PIPE_V>();

        FireB32Bank0(kQuadRep, 32U, 4U);
        FireB32Bank1(kQuadRep, 32U, 4U);
        SetFlag<HardEvent::V_MTE2>(kEvCur);
        CommitSlotOutput<SL>(gOff);
    }

    template <uint32_t SL>
    __attribute__((always_inline)) __aicore__ inline void StepFullSlotC32(uint32_t gCur, uint32_t gNext, uint32_t t)
    {
        constexpr decltype(EVENT_ID0) kEvCur = SlotEventId<SL>();
        constexpr uint32_t inOff = Cfg::template SlotInOff<SL>();
        constexpr uint32_t outOff = Cfg::template SlotOutOff<SL>();
        constexpr uint8_t kTrRep = static_cast<uint8_t>(Cfg::kMaxTileGroups);
        constexpr uint32_t kEffUnits = Cfg::kMaxTileGroups | 1U;
        constexpr uint32_t mIoE = Cfg::kVaMeta + (2U + SL * 2U + 0U) * 32U;
        constexpr uint32_t mIoO = Cfg::kVaMeta + (2U + SL * 2U + 1U) * 32U;

        IssueNextFastLoad<SL>(gNext);
        WaitSlotReady<SL>(t);

        if constexpr (!IS_INVERSE) {
            BitTransposeStockham15C32Fwd<static_cast<int32_t>(SL)>(inOff, outOff, kEffUnits, SL);
            LoadVaDst0(mIoE);
            LoadVaDst1(mIoO);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(kEvCur);
            FireB16Bank0(kTrRep, 32U, 2U);
            FireB16Bank1(kTrRep, 32U, 2U);
        } else {
            LoadVaSrc0(mIoE);
            LoadVaSrc1(mIoO);
            FireB16Bank0(kTrRep, 2U, 32U);
            FireB16Bank1(kTrRep, 2U, 32U);
            PipeBarrier<PIPE_V>();
            BitTransposeStockham15C32Inv<static_cast<int32_t>(SL)>(inOff, outOff, kEffUnits, SL);
            SetFlag<HardEvent::V_MTE2>(kEvCur);
        }
        CommitSlotOutput<SL>(gCur);
    }

    template <uint32_t SL>
    __attribute__((always_inline)) __aicore__ inline void StepFullSlotC16Fwd(uint32_t gOff)
    {
        constexpr decltype(EVENT_ID0) kEvCur = SlotEventId<SL>();
        constexpr uint8_t kGrpRep = static_cast<uint8_t>(Cfg::kMaxTileGroups);
        constexpr uint8_t kPairRep = static_cast<uint8_t>(Cfg::kFullTileUnits);
        constexpr uint32_t sb = 5U + SL * 3U;

        LoadVaSrc0(Cfg::kVaMeta + (sb + 0U) * 32U);
        LoadVaDst0(Cfg::kVaMeta + 2U * 32U);
        FireB16Bank0(kGrpRep, 16U, 16U);
        LoadVaSrc1(Cfg::kVaMeta + 4U * 32U);
        LoadVaDst1(Cfg::kVaMeta + (sb + 2U) * 32U);
        PipeBarrier<PIPE_V>();

        IssueNextFastLoad<SL>(gOff + Cfg::kMaxTileGroups);
        WaitFlag<HardEvent::MTE3_V>(kEvCur);

        LoadVaSrc0(Cfg::kVaMeta + 3U * 32U);
        LoadVaDst0(Cfg::kVaMeta + (sb + 1U) * 32U);
        FireB16Bank0(kPairRep, 32U, 32U);
        FireB16Bank1(kPairRep, 32U, 32U);
        PipeBarrier<PIPE_V>();

        BitTransposeStockham15Fwd<16U, false, false>(
            Cfg::template SlotInOff<SL>(), Cfg::template SlotOutOff<SL>(), Cfg::kFullTileUnits);
        LoadVaSrc0(Cfg::kVaMeta + Cfg::kVaFullBufEIdx * 32U);
        LoadVaDst0(Cfg::kVaMeta + (sb + 1U) * 32U);
        LoadVaSrc1(Cfg::kVaMeta + Cfg::kVaFullBufOIdx * 32U);
        LoadVaDst1(Cfg::kVaMeta + (sb + 2U) * 32U);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(kEvCur);

        FireB16Bank0(kPairRep, 32U, 2U);
        FireB16Bank1(kPairRep, 32U, 2U);
    }

    template <uint32_t SL>
    __attribute__((always_inline)) __aicore__ inline void StepFullSlotC16Inv(uint32_t gOff)
    {
        constexpr decltype(EVENT_ID0) kEvCur = SlotEventId<SL>();
        constexpr uint8_t kGrpRep = static_cast<uint8_t>(Cfg::kMaxTileGroups);
        constexpr uint8_t kPairRep = static_cast<uint8_t>(Cfg::kFullTileUnits);
        constexpr uint32_t sb = 5U + SL * 5U;
        constexpr uint32_t mIoE = Cfg::kVaMeta + (sb + 0U) * 32U;
        constexpr uint32_t mIoO = Cfg::kVaMeta + (sb + 1U) * 32U;

        WaitFlag<HardEvent::MTE3_V>(kEvCur);
        LoadVaSrc0(mIoE);
        LoadVaDst0(Cfg::kVaMeta + (sb + 2U) * 32U);
        LoadVaSrc1(mIoO);
        LoadVaDst1(Cfg::kVaMeta + (sb + 3U) * 32U);
        FireB16Bank0(kPairRep, 32U, 32U);
        FireB16Bank1(kPairRep, 32U, 32U);
        PipeBarrier<PIPE_V>();

        IssueNextFastLoad<SL>(gOff + Cfg::kMaxTileGroups);

        BitTransposeStockham15Fwd<16U, true, false>(
            Cfg::template SlotInOff<SL>(), Cfg::template SlotOutOff<SL>(), Cfg::kFullTileUnits);
        LoadVaSrc0(mIoE);
        LoadVaDst0(Cfg::kVaMeta + 3U * 32U);
        LoadVaSrc1(mIoO);
        LoadVaDst1(Cfg::kVaMeta + 4U * 32U);
        PipeBarrier<PIPE_V>();

        FireB16Bank0(kPairRep, 32U, 32U);
        FireB16Bank1(kPairRep, 32U, 32U);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(kEvCur);

        LoadVaSrc0(Cfg::kVaMeta + 2U * 32U);
        LoadVaDst0(Cfg::kVaMeta + (sb + 4U) * 32U);
        FireB16Bank0(kGrpRep, 16U, 16U);
    }

    template <uint32_t SL>
    __attribute__((always_inline)) __aicore__ inline void StepFullSlotC16(uint32_t gOff, uint32_t t)
    {
        WaitSlotReady<SL>(t);
        if constexpr (!IS_INVERSE) {
            StepFullSlotC16Fwd<SL>(gOff);
        } else {
            StepFullSlotC16Inv<SL>(gOff);
        }
        CommitSlotOutput<SL>(gOff);
    }

    __aicore__ inline void ComputeTileC32(uint32_t slot, uint32_t inOff, uint32_t outOff, uint32_t curGroups) const
    {
        const uint8_t trRep = static_cast<uint8_t>(curGroups);
        const uint32_t effUnits = curGroups | 1U;
        const uint32_t mIoE = Cfg::kVaMeta + (2U + slot * 2U + 0U) * 32U;
        const uint32_t mIoO = Cfg::kVaMeta + (2U + slot * 2U + 1U) * 32U;

        if constexpr (!IS_INVERSE) {
            BitTransposeStockham15C32Fwd<-1>(inOff, outOff, effUnits, slot);
            LoadVaDst0(mIoE);
            LoadVaDst1(mIoO);
            if (effUnits != Cfg::kFullTileUnits) {
                LoadVaSrc0(Cfg::kVaMeta + Cfg::kVaTailBufEIdx * 32U);
                LoadVaSrc1(Cfg::kVaMeta + Cfg::kVaTailBufOIdx * 32U);
            }
            PipeBarrier<PIPE_V>();
            ReleaseInputSlot(slot, true);
            FireB16Bank0(trRep, 32U, 2U);
            FireB16Bank1(trRep, 32U, 2U);
        } else {
            LoadVaSrc0(mIoE);
            LoadVaSrc1(mIoO);
            if (effUnits != Cfg::kFullTileUnits) {
                LoadVaDst0(Cfg::kVaMeta + Cfg::kVaTailBufEIdx * 32U);
                LoadVaDst1(Cfg::kVaMeta + Cfg::kVaTailBufOIdx * 32U);
            }
            FireB16Bank0(trRep, 2U, 32U);
            FireB16Bank1(trRep, 2U, 32U);
            PipeBarrier<PIPE_V>();
            BitTransposeStockham15C32Inv<-1>(inOff, outOff, effUnits, slot);
            ReleaseInputSlot(slot, true);
        }
    }

    __aicore__ inline void ComputeTileC16Fwd(
        uint32_t slot, uint32_t inOff, uint32_t outOff, uint32_t curGroups, bool hasNext, uint32_t gNext,
        uint32_t nextGroups, bool nextPTail, uint32_t validRows)
    {
        const uint8_t grpRep = static_cast<uint8_t>(curGroups);
        const uint8_t pairRep = static_cast<uint8_t>((curGroups + 1U) >> 1U);
        const uint32_t effUnits = static_cast<uint32_t>(pairRep) | 1U;
        const uint32_t mBufE =
            Cfg::kVaMeta + ((effUnits != Cfg::kFullTileUnits) ? Cfg::kVaTailBufEIdx : Cfg::kVaFullBufEIdx) * 32U;
        const uint32_t mBufO =
            Cfg::kVaMeta + ((effUnits != Cfg::kFullTileUnits) ? Cfg::kVaTailBufOIdx : Cfg::kVaFullBufOIdx) * 32U;
        const uint32_t sb = 5U + slot * 3U;

        LoadVaSrc0(Cfg::kVaMeta + sb * 32U);
        LoadVaDst0(Cfg::kVaMeta + 2U * 32U);
        FireB16Bank0(grpRep, 16U, 16U);
        LoadVaSrc1(Cfg::kVaMeta + 4U * 32U);
        LoadVaDst1(Cfg::kVaMeta + (sb + 2U) * 32U);
        PipeBarrier<PIPE_V>();
        if (hasNext) {
            IssueNextLoad(slot ^ 1U, gNext, nextGroups, nextPTail, validRows);
        }
        WaitOutputSlotFree(slot);

        LoadVaSrc0(Cfg::kVaMeta + 3U * 32U);
        LoadVaDst0(Cfg::kVaMeta + (sb + 1U) * 32U);
        FireB16Bank0(pairRep, 32U, 32U);
        FireB16Bank1(pairRep, 32U, 32U);
        PipeBarrier<PIPE_V>();

        BitTransposeStockham15Fwd<16U, false, false>(inOff, outOff, effUnits);
        LoadVaSrc0(mBufE);
        LoadVaDst0(Cfg::kVaMeta + (sb + 1U) * 32U);
        LoadVaSrc1(mBufO);
        LoadVaDst1(Cfg::kVaMeta + (sb + 2U) * 32U);
        PipeBarrier<PIPE_V>();
        ReleaseInputSlot(slot, true);
        FireB16Bank0(pairRep, 32U, 2U);
        FireB16Bank1(pairRep, 32U, 2U);
    }

    __aicore__ inline void ComputeTileC16Inv(
        uint32_t slot, uint32_t inOff, uint32_t outOff, uint32_t curGroups, bool hasNext, uint32_t gNext,
        uint32_t nextGroups, bool nextPTail, uint32_t validRows)
    {
        const uint8_t grpRep = static_cast<uint8_t>(curGroups);
        const uint8_t pairRep = static_cast<uint8_t>((curGroups + 1U) >> 1U);
        const uint32_t sb = 5U + slot * 5U;
        const uint32_t mIoE = Cfg::kVaMeta + sb * 32U;
        const uint32_t mIoO = Cfg::kVaMeta + (sb + 1U) * 32U;

        WaitOutputSlotFree(slot);
        LoadVaSrc0(mIoE);
        LoadVaDst0(Cfg::kVaMeta + (sb + 2U) * 32U);
        LoadVaSrc1(mIoO);
        LoadVaDst1(Cfg::kVaMeta + (sb + 3U) * 32U);
        FireB16Bank0(pairRep, 32U, 32U);
        FireB16Bank1(pairRep, 32U, 32U);
        PipeBarrier<PIPE_V>();
        if (hasNext) {
            IssueNextLoad(slot ^ 1U, gNext, nextGroups, nextPTail, validRows);
        }

        BitTransposeStockham15Fwd<16U, true, false>(inOff, outOff, static_cast<uint32_t>(pairRep));
        LoadVaSrc0(mIoE);
        LoadVaDst0(Cfg::kVaMeta + 3U * 32U);
        LoadVaSrc1(mIoO);
        LoadVaDst1(Cfg::kVaMeta + 4U * 32U);
        PipeBarrier<PIPE_V>();

        FireB16Bank0(pairRep, 32U, 32U);
        FireB16Bank1(pairRep, 32U, 32U);
        PipeBarrier<PIPE_V>();
        ReleaseInputSlot(slot, true);

        LoadVaSrc0(Cfg::kVaMeta + 2U * 32U);
        LoadVaDst0(Cfg::kVaMeta + (sb + 4U) * 32U);
        FireB16Bank0(grpRep, 16U, 16U);
    }

    __aicore__ inline void ComputeTileC8Inv(
        uint32_t slot, uint32_t inOff, uint32_t outOff, uint32_t curGroups, bool hasNext, uint32_t gNext,
        uint32_t nextGroups, bool nextPTail, uint32_t validRows)
    {
        const uint8_t quadRep = static_cast<uint8_t>((curGroups + 3U) >> 2U);
        const uint32_t effUnits = static_cast<uint32_t>(quadRep) | 1U;
        const uint32_t bufBase = (effUnits != Cfg::kFullTileUnits) ? (20U + slot * 2U) : (14U + slot * 2U);
        const uint32_t sb = 2U + slot * 6U;

        WaitOutputSlotFree(slot);
        Stage4C8Interleaved(
            inOff, inOff, Cfg::kBufP0 + 256U, outOff, Cfg::kMasksMb1 + M::kM1_00FF, Cfg::kMasksMb1 + M::kM1_FF00,
            effUnits);
        LoadVaSrc0(Cfg::kVaMeta + (sb + 0U) * 32U);
        LoadVaDst0(Cfg::kVaMeta + (sb + 2U) * 32U);
        LoadVaSrc1(Cfg::kVaMeta + (sb + 1U) * 32U);
        LoadVaDst1(Cfg::kVaMeta + (sb + 3U) * 32U);
        PipeBarrier<PIPE_V>();

        FireB16Bank0(quadRep, 32U, 32U);
        FireB16Bank1(quadRep, 32U, 32U);
        PipeBarrier<PIPE_V>();
        if (hasNext) {
            IssueNextLoad(slot ^ 1U, gNext, nextGroups, nextPTail, validRows);
        }

        BitTransposeStockham12BT8<8U, true, false>(inOff, outOff, effUnits);
        LoadVaSrc0(Cfg::kVaMeta + (bufBase + 0U) * 32U);
        LoadVaDst0(Cfg::kVaMeta + (sb + 4U) * 32U);
        LoadVaSrc1(Cfg::kVaMeta + (bufBase + 1U) * 32U);
        LoadVaDst1(Cfg::kVaMeta + (sb + 5U) * 32U);
        PipeBarrier<PIPE_V>();

        FireB32Bank0(quadRep, 32U, 4U);
        FireB32Bank1(quadRep, 32U, 4U);
        ReleaseInputSlot(slot, true);
    }
};

} // namespace NsBitPlaneTransform

#endif // !defined(__DAV_C220_CUBE__)

#endif // BIT_PLANE_TRANSFORM_PIPE_STEPS_HPP
