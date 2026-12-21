/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BIT_PLANE_TRANSFORM_SINGLE_HPP
#define BIT_PLANE_TRANSFORM_SINGLE_HPP

#include "bit_plane_transform_dma.hpp"
#include "bit_plane_transform_stockham.hpp"
#include "bit_plane_transform_va.hpp"

#if !defined(__DAV_C220_CUBE__)

namespace NsBitPlaneTransform {

template <uint32_t C_VAL, bool IS_INVERSE>
class BitPlaneSingleEngine {
public:
    using Cfg = BitPlaneArenaConfig<C_VAL, IS_INVERSE>;
    using M = BitPlaneMaskOffsets;

    GlobalTensor<uint8_t> xGm_;
    GlobalTensor<uint8_t> yGm_;

    __attribute__((always_inline)) __aicore__ inline void LoadTileFast(
        uint32_t inOff, uint32_t gOff, uint32_t curGroups)
    {
        LocalTensor<uint8_t> inUb = BindUb<uint8_t>(inOff, curGroups * Cfg::kGroupBytes);
        DataCopy(
            inUb, xGm_[static_cast<uint64_t>(gOff) * Cfg::kGroupBytes],
            DataCopyParams{1U, static_cast<uint16_t>(curGroups * Cfg::kGroupBlocks), 0U, 0U});
    }

    __attribute__((always_inline)) __aicore__ inline void StoreTileFast(
        uint32_t outOff, uint32_t gOff, uint32_t curGroups)
    {
        LocalTensor<uint8_t> outUb = BindUb<uint8_t>(outOff, curGroups * Cfg::kGroupBytes);
        DataCopy(
            yGm_[static_cast<uint64_t>(gOff) * Cfg::kGroupBytes], outUb,
            DataCopyParams{1U, static_cast<uint16_t>(curGroups * Cfg::kGroupBlocks), 0U, 0U});
    }

    __attribute__((always_inline)) __aicore__ inline void LoadTileAt(
        uint32_t inOff, uint32_t gOff, uint32_t curGroups, uint32_t validRows, uint32_t totalGroups)
    {
        const uint64_t gmOff = static_cast<uint64_t>(gOff) * Cfg::kGroupBytes;
        if constexpr (!IS_INVERSE) {
            if (__builtin_expect(((validRows & 31U) != 0U) && (gOff + curGroups == totalGroups), 0)) {
                LoadTilePartialFwd(inOff, gmOff, gOff, curGroups, validRows);
                return;
            }
        }
        LoadTileFast(inOff, gOff, curGroups);
    }

    __attribute__((always_inline)) __aicore__ inline void StoreTileAt(
        uint32_t outOff, uint32_t gOff, uint32_t curGroups, uint32_t validRows, uint32_t totalGroups)
    {
        const uint64_t gmOff = static_cast<uint64_t>(gOff) * Cfg::kGroupBytes;
        if constexpr (IS_INVERSE) {
            if (__builtin_expect(((validRows & 31U) != 0U) && (gOff + curGroups == totalGroups), 0)) {
                const uint32_t validTileRows = validRows - gOff * 32U;
                if (validTileRows < curGroups * 32U) {
                    CopyUbToGmSplitCold(yGm_, gmOff, outOff, curGroups * Cfg::kGroupBytes, validTileRows * C_VAL);
                    return;
                }
            }
        }
        StoreTileFast(outOff, gOff, curGroups);
    }

    __attribute__((always_inline)) __aicore__ inline void ZeroTailPaddingIfNeeded(
        uint32_t inOff, uint32_t gOff, uint32_t curGroups, uint32_t validRows, uint32_t totalGroups) const
    {
        if constexpr (!IS_INVERSE) {
            if (__builtin_expect(((validRows & 31U) != 0U) && (gOff + curGroups == totalGroups), 0)) {
                const uint32_t validTileRows = validRows - gOff * 32U;
                const uint32_t fullBytes = curGroups * Cfg::kGroupBytes;
                const uint32_t validBytes = validTileRows * C_VAL;
                ZeroTailPaddingBody(inOff, validBytes, fullBytes);
            }
        }
    }

    __attribute__((noinline)) __aicore__ void RunSingleTile(
        uint32_t gBegin, uint32_t myGroups, uint32_t validRows, uint32_t totalGroups)
    {
        constexpr uint32_t kInOff = Cfg::kUseS56Single ? Cfg::kS56In : Cfg::kInUb0;
        constexpr uint32_t kOutOff = Cfg::kUseS56Single ? Cfg::kS56Out : Cfg::kOutUb0;

        LoadTileAt(kInOff, gBegin, myGroups, validRows, totalGroups);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        ICachePreLoad(2);
        SetMaskNorm();

        const uint64_t ubBase = UbPhyBase();
        if constexpr (Cfg::kUseC8Fwd64B) {
            RunSingleC8Fwd(ubBase, gBegin, myGroups, validRows, totalGroups);
        } else if constexpr (C_VAL == 4U && IS_INVERSE) {
            RunSingleC4Inv(ubBase, myGroups);
        } else if constexpr (C_VAL == 4U && !IS_INVERSE) {
            RunSingleC4Fwd(ubBase, gBegin, myGroups, validRows, totalGroups);
        } else if constexpr (C_VAL == 1U) {
            RunSingleC1(ubBase, gBegin, myGroups, validRows, totalGroups);
        } else {
            RunSingleC16Inv(ubBase, myGroups);
        }

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        StoreTileAt(kOutOff, gBegin, myGroups, validRows, totalGroups);
    }

private:
    __attribute__((always_inline)) __aicore__ inline void LoadTilePartialFwd(
        uint32_t inOff, uint64_t gmOff, uint32_t gOff, uint32_t curGroups, uint32_t validRows)
    {
        const uint32_t validTileRows = validRows - gOff * 32U;
        if (validTileRows >= curGroups * 32U) {
            LoadTileFast(inOff, gOff, curGroups);
            return;
        }
        if constexpr (C_VAL == 8U) {
            const uint32_t validBytes = validTileRows * C_VAL;
            const uint32_t alignedBytes = validBytes & ~31U;
            const uint32_t remBytes = validBytes & 31U;
            if (alignedBytes > 0U) {
                LocalTensor<uint8_t> alignedUb = BindUb<uint8_t>(inOff, alignedBytes);
                DataCopy(alignedUb, xGm_[gmOff], DataCopyParams{1U, static_cast<uint16_t>(alignedBytes >> 5U), 0U, 0U});
            }
            if (remBytes > 0U) {
                LocalTensor<uint8_t> tailUb = BindUb<uint8_t>(inOff + alignedBytes, 32U);
                DataCopyPad(
                    tailUb, xGm_[gmOff + alignedBytes], DataCopyExtParams{1U, remBytes, 0U, 0U, 0U},
                    DataCopyPadExtParams<uint8_t>{false, 0U, 0U, 0U});
            }
            return;
        }
        CopyGmToUbNoPadSplitCold(inOff, curGroups * Cfg::kGroupBytes, xGm_, gmOff, validTileRows * C_VAL);
    }

    __attribute__((always_inline)) __aicore__ inline void ZeroTailPaddingBody(
        uint32_t inOff, uint32_t validBytes, uint32_t fullBytes) const
    {
        if constexpr (C_VAL == 8U) {
            if (validBytes >= fullBytes) {
                return;
            }
            const uint32_t winStart = fullBytes - 256U;
            const uint32_t startEl = (validBytes - winStart) >> 1U;
            const uint64_t mLo = (startEl < 64U) ? (~0ULL << startEl) : 0ULL;
            const uint64_t mHi = (startEl < 64U) ? ~0ULL : (~0ULL << (startEl - 64U));
            set_vector_mask(mHi, mLo);
            vector_dup(
                reinterpret_cast<__ubuf__ uint16_t*>(UbPhyBase() + static_cast<uint64_t>(inOff + winStart)),
                static_cast<uint16_t>(0U), 1U, 1U, 1U, 8U, 0U);
            set_vector_mask(~0ULL, ~0ULL);
            PipeBarrier<PIPE_V>();
            return;
        }
        ZeroTailPaddingFullPipeCold(inOff, validBytes, fullBytes);
    }

    __attribute__((always_inline)) __aicore__ inline void RunSingleC8Fwd(
        uint64_t ubBase, uint32_t gBegin, uint32_t myGroups, uint32_t validRows, uint32_t totalGroups) const
    {
        const uint8_t quadRep = static_cast<uint8_t>((myGroups + 3U) >> 2U);
        const uint32_t effUnits = static_cast<uint32_t>(quadRep) | 1U;
        InitVaAndMasksSingleC8Fwd(ubBase);

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        ZeroTailPaddingIfNeeded(Cfg::kS56In, gBegin, myGroups, validRows, totalGroups);

        FireB32Bank0(quadRep, 32U, 32U);
        FireB32Bank1(quadRep, 32U, 32U);
        PipeBarrier<PIPE_V>();
        WriteSingleC8FwdPass2Vas(ubBase, effUnits);
        BitTransposeStockham12BT8<8U, false, true>(Cfg::kS56In, Cfg::kS56Out, effUnits);
        WaitFlag<HardEvent::S_V>(EVENT_ID1);
        LoadVaSrc0(Cfg::kS56VaMeta + 0U * 32U);
        LoadVaDst0(Cfg::kS56VaMeta + 6U * 32U);
        LoadVaSrc1(Cfg::kS56VaMeta + 1U * 32U);
        LoadVaDst1(Cfg::kS56VaMeta + 7U * 32U);
        PipeBarrier<PIPE_V>();

        FireB16Bank0(quadRep, 32U, 4U);
        FireB16Bank1(quadRep, 32U, 4U);
        PipeBarrier<PIPE_V>();

        Stage4C8Interleaved(
            Cfg::kS56Out, Cfg::kS56Out, Cfg::kS56In, Cfg::kS56Buf0, Cfg::kS56MasksMb0 + M::kM0_00FF,
            Cfg::kS56MasksMb0 + M::kM0_FF00, effUnits);
    }

    __attribute__((always_inline)) __aicore__ inline void RunSingleC4Inv(uint64_t ubBase, uint32_t myGroups) const
    {
        const uint8_t octRep = static_cast<uint8_t>((myGroups + 7U) >> 3U);
        const uint32_t effUnits = static_cast<uint32_t>(octRep);
        InitVaAndMasksS56C4I(ubBase);

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        FireB16Bank0(octRep, 32U, 32U);
        FireB16Bank1(octRep, 32U, 32U);
        PipeBarrier<PIPE_V>();
        WriteS56C4IPass2Vas(ubBase);
        BitTransposeStockham15Fwd<4U, true, true>(Cfg::kS56In, Cfg::kS56Out, effUnits);
        WaitFlag<HardEvent::S_V>(EVENT_ID1);
        LoadVaSrc0(Cfg::kS56VaMeta + 0U * 32U);
        LoadVaDst0(Cfg::kS56VaMeta + 4U * 32U);
        LoadVaSrc1(Cfg::kS56VaMeta + 1U * 32U);
        LoadVaDst1(Cfg::kS56VaMeta + 5U * 32U);
        PipeBarrier<PIPE_V>();

        FireB32Bank0(octRep, 32U, 32U);
        FireB32Bank1(octRep, 32U, 32U);
    }

    __attribute__((always_inline)) __aicore__ inline void RunSingleC4Fwd(
        uint64_t ubBase, uint32_t gBegin, uint32_t myGroups, uint32_t validRows, uint32_t totalGroups) const
    {
        const uint8_t octRep = static_cast<uint8_t>((myGroups + 7U) >> 3U);
        const uint32_t effUnits = static_cast<uint32_t>(octRep) | 1U;
        InitVaAndMasksSingleC4F(ubBase);

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        ZeroTailPaddingIfNeeded(Cfg::kInUb0, gBegin, myGroups, validRows, totalGroups);

        FireB32Bank0(octRep, 32U, 32U);
        FireB32Bank1(octRep, 32U, 32U);
        PipeBarrier<PIPE_V>();
        WriteSingleC4FPass2Vas(ubBase, effUnits);
        BitTransposeStockham15Fwd<4U, false, false>(Cfg::kInUb0, Cfg::kOutUb0, effUnits);
        WaitFlag<HardEvent::S_V>(EVENT_ID1);
        LoadVaSrc0(Cfg::kVaMeta + 0U * 32U);
        LoadVaDst0(Cfg::kVaMeta + 2U * 32U);
        LoadVaSrc1(Cfg::kVaMeta + 1U * 32U);
        LoadVaDst1(Cfg::kVaMeta + 3U * 32U);
        PipeBarrier<PIPE_V>();

        FireB16Bank0(octRep, 32U, 2U);
        FireB16Bank1(octRep, 32U, 2U);
    }

    __attribute__((always_inline)) __aicore__ inline void RunSingleC1(
        uint64_t ubBase, uint32_t gBegin, uint32_t myGroups, uint32_t validRows, uint32_t totalGroups) const
    {
        const uint8_t unitRep = static_cast<uint8_t>((myGroups + 31U) >> 5U);
        const uint32_t effUnits = IS_INVERSE ? static_cast<uint32_t>(unitRep) : (static_cast<uint32_t>(unitRep) | 1U);
        InitVaAndMasksSingleC1<IS_INVERSE>(ubBase);

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        ZeroTailPaddingIfNeeded(Cfg::kInUb0, gBegin, myGroups, validRows, totalGroups);

        FireB16Bank0(unitRep, 32U, 32U);
        FireB16Bank1(unitRep, 32U, 32U);
        PipeBarrier<PIPE_V>();
        WriteSingleC1Pass2Vas<IS_INVERSE>(ubBase, effUnits);
        if constexpr (!IS_INVERSE) {
            BitTransposeStockham15C1Fwd(Cfg::kInUb0, Cfg::kOutUb0, effUnits);
        } else {
            BitTransposeStockham15C1Inv(Cfg::kInUb0, Cfg::kOutUb0, effUnits);
        }
        WaitFlag<HardEvent::S_V>(EVENT_ID1);
        LoadVaSrc0(Cfg::kVaMeta + 0U * 32U);
        LoadVaDst0(Cfg::kVaMeta + 6U * 32U);
        LoadVaSrc1(Cfg::kVaMeta + 1U * 32U);
        LoadVaDst1(Cfg::kVaMeta + 7U * 32U);
        PipeBarrier<PIPE_V>();

        constexpr uint16_t kC1P2SrcStride = IS_INVERSE ? 32U : 4U;
        FireB16Bank0(unitRep, 32U, kC1P2SrcStride);
        FireB16Bank1(unitRep, 32U, kC1P2SrcStride);
    }

    __attribute__((always_inline)) __aicore__ inline void RunSingleC16Inv(uint64_t ubBase, uint32_t myGroups) const
    {
        const uint8_t grpRep = static_cast<uint8_t>(myGroups);
        const uint8_t pairRep = static_cast<uint8_t>((myGroups + 1U) >> 1U);
        const uint32_t effUnits = static_cast<uint32_t>(pairRep);
        InitVaAndMasksSingleC16Inv(ubBase);

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        FireB16Bank0(pairRep, 32U, 32U);
        FireB16Bank1(pairRep, 32U, 32U);
        PipeBarrier<PIPE_V>();
        WriteSingleC16InvPass2Vas(ubBase);
        BitTransposeStockham15Fwd<16U, true, false>(Cfg::kInUb0, Cfg::kOutUb0, effUnits);
        WaitFlag<HardEvent::S_V>(EVENT_ID1);
        LoadVaDst0(Cfg::kVaMeta + 3U * 32U);
        LoadVaDst1(Cfg::kVaMeta + 4U * 32U);
        PipeBarrier<PIPE_V>();

        FireB16Bank0(pairRep, 32U, 32U);
        FireB16Bank1(pairRep, 32U, 32U);
        PipeBarrier<PIPE_V>();

        LoadVaSrc0(Cfg::kVaMeta + 2U * 32U);
        LoadVaDst0(Cfg::kVaMeta + 9U * 32U);
        FireB16Bank0(grpRep, 16U, 16U);
    }
};

} // namespace NsBitPlaneTransform

#endif // !defined(__DAV_C220_CUBE__)

#endif // BIT_PLANE_TRANSFORM_SINGLE_HPP
