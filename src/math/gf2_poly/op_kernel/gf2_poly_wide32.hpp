/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_GF2_POLY_WIDE32_HPP
#define CANN_CRYPTO_GF2_POLY_WIDE32_HPP

#include "gf2_poly_common.hpp"
#include "gf2_poly_wide32_ops.hpp"
#include "gf2_poly_wide32_setup.hpp"
#include "gf2_poly_wide32_v4.hpp"
#include "gf2_poly_wide32_clmul.hpp"
#include "gf2_poly_wide32_reduce.hpp"
#include "gf2_poly_wide32_combine.hpp"

namespace NsGf2Poly {

// GF(2)[x] m=128 (NW=4) and m=256 (NW=8) hierarchical Karatsuba carry-less multiply and modular reduction kernel.
template <int32_t NW, int32_t MODE>
class Gf2PolyWide32 {
public:
    using Cfg = Wide32Cfg<NW, MODE>;
    static constexpr bool USE_V4 = Cfg::USE_V4;
    static constexpr int32_t V = Cfg::V;
    static constexpr int32_t TILE = Cfg::TILE;
    static constexpr int32_t L = Cfg::L;
    static constexpr int32_t W_BYTES = Cfg::W_BYTES;
    static constexpr int32_t OUT_NW = Cfg::OUT_NW;
    static constexpr int32_t OUT_BYTES = Cfg::OUT_BYTES;
    static constexpr uint32_t IN_TILE_BYTES = Cfg::IN_TILE_BYTES;
    static constexpr uint32_t OUT_TILE_BYTES = Cfg::OUT_TILE_BYTES;
    static constexpr int32_t C_BASE_VEC = Cfg::C_BASE_VEC;
    static constexpr int32_t OUT_Y_VEC = Cfg::OUT_Y_VEC;
    static constexpr int32_t IN_A_VEC = Cfg::IN_A_VEC;
    static constexpr int32_t MOD_POLY_VEC = Cfg::MOD_POLY_VEC;
    static constexpr uint32_t TOTAL_UB_BYTES = Cfg::TOTAL_UB_BYTES;

    __aicore__ inline Gf2PolyWide32() {}

    __aicore__ inline void Init(
        GM_ADDR a, GM_ADDR b, GM_ADDR /*t*/, GM_ADDR modPoly, GM_ADDR y, const Gf2PolyTilingData* td)
    {
        int64_t rowBegin = 0;
        int64_t rowCount = 0;
        ComputeCoreRange(td, GetBlockIdx(), rowBegin, rowCount);
        if (rowCount <= 0) {
            return;
        }

        __gm__ uint8_t* const gmInA = (__gm__ uint8_t*)a + rowBegin * W_BYTES;
        __gm__ uint8_t* const gmInB = (__gm__ uint8_t*)b + rowBegin * W_BYTES;
        __gm__ uint8_t* const gmOutY = (__gm__ uint8_t*)y + rowBegin * OUT_BYTES;

#if defined(__CCE_AICORE__)
        W32Ptr u(reinterpret_cast<__ubuf__ uint8_t*>(0));
#else
        TPipe w32HostPipe;
        TBuf<TPosition::VECCALC> w32HostBuf;
        w32HostPipe.InitBuffer(w32HostBuf, TOTAL_UB_BYTES);
        W32Ptr u(w32HostBuf.Get<uint8_t>().GetPhyAddr());
#endif

        const bool aligned32 = ((reinterpret_cast<uint64_t>(gmInA) | reinterpret_cast<uint64_t>(gmInB) |
                                 reinterpret_cast<uint64_t>(gmOutY)) &
                                31ULL) == 0ULL;
        const int32_t firstRows = static_cast<int32_t>((rowCount < TILE) ? rowCount : TILE);

        LaunchInitialSetup(u, modPoly, gmInA, gmInB, firstRows, aligned32);

        int32_t redKind = 0;
        uint32_t pentaExps[3] = {0U, 0U, 0U};
        uint32_t p32[NW];
        PrepareModPolyAndSeeds(u, p32, redKind, pentaExps);

        RunTileLoop(u, gmInA, gmInB, gmOutY, rowCount, firstRows, aligned32, redKind, p32, pentaExps);
    }

    __aicore__ inline void Process() {}

private:
    static __aicore__ __attribute__((always_inline)) inline void LaunchInitialSetup(
        W32Ptr u, GM_ADDR modPoly, __gm__ uint8_t* gmInA, __gm__ uint8_t* gmInB, int32_t firstRows, bool aligned32)
    {
        const W32Ptr vaTbl = u.V(720);
        const W32Ptr inA = u.V(IN_A_VEC);
        const W32Ptr inB = inA.B(static_cast<int32_t>(IN_TILE_BYTES));
        const W32Ptr outY = u.V(OUT_Y_VEC);

        if constexpr (MODE != OP_MODE_MUL) {
            W32RawGmToUb(u.V(MOD_POLY_VEC), (__gm__ uint8_t*)modPoly, static_cast<uint32_t>(W_BYTES + 1));
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        } else {
            (void)modPoly;
        }

        W32IssueCopyIn<NW>(inA, inB, gmInA, gmInB, 0, firstRows, aligned32);

        if constexpr (!(NW == 4 && MODE == OP_MODE_MUL)) {
            W32InitVaTables32<NW, MODE>(vaTbl, u, inA, inB, outY);
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
        }

        W32InitDualBroadcastMasks<NW, MODE>(u, vaTbl);
        if constexpr (NW == 4 && OUT_NW == 8) {
            W32SetVaB32Interleave8(outY, u);
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void PrepareModPolyAndSeeds(
        W32Ptr u, uint32_t (&p32)[NW], int32_t& redKind, uint32_t (&pentaExps)[3])
    {
        if constexpr (MODE != OP_MODE_MUL) {
            W32FinishInspectModPoly32<NW>(u.V(MOD_POLY_VEC), p32, redKind, pentaExps);
            if (__builtin_expect(redKind == 2, 0)) {
                if constexpr (!USE_V4) {
                    SetMaskNorm();
                    SetVectorMask<int32_t>(0ULL, FULL_MASK);
                    W32Dup32Raw(u.V(243), static_cast<int32_t>(0x000003FC), 1U);
                    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
                    PipeBarrier<PIPE_V>();
                }
                if constexpr (NW == 4) {
                    W32InitDenseStepSeeds32<NW, USE_V4>(u, p32);
                    SetFlag<HardEvent::S_V>(EVENT_ID0);
                    WaitFlag<HardEvent::S_V>(EVENT_ID0);
                }
            }
        } else {
            (void)u;
            (void)p32;
            (void)redKind;
            (void)pentaExps;
        }
    }

    static __aicore__ __attribute__((always_inline)) inline int32_t ComputeNextTileRows(
        int64_t rowCount, int64_t nextOff)
    {
        if (nextOff >= rowCount) {
            return 0;
        }
        const int64_t rem = rowCount - nextOff;
        return static_cast<int32_t>((rem < TILE) ? rem : TILE);
    }

    static __aicore__ __attribute__((always_inline)) inline int32_t SelectTileVecs(int32_t curRows, int32_t redKind)
    {
        if constexpr (NW == 4 && MODE == OP_MODE_MUL) {
            (void)redKind;
            return (curRows <= 64) ? 1 : V;
        } else if constexpr (USE_V4) {
            return (redKind == 1 && curRows <= 128) ? 2 : V;
        } else {
            (void)curRows;
            (void)redKind;
            return V;
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void PrepareTileVaAndDeinterleave(
        W32Ptr u, W32Ptr inA, W32Ptr inB, W32Ptr vaTbl, int32_t vCur)
    {
        if constexpr (USE_V4) {
            if (__builtin_expect(vCur != V, 0)) {
                W32UpdateVaTablesNw4V2Tail(vaTbl, u);
                SetFlag<HardEvent::S_V>(EVENT_ID0);
                WaitFlag<HardEvent::S_V>(EVENT_ID0);
                W32LoadVa32FromUb(vaTbl);
            }
        }

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        W32DeinterleaveBothAoSToSoAU32<NW, MODE>(u, inA, inB, vaTbl, vCur);

        if constexpr (!(NW == 4 && MODE == OP_MODE_MUL)) {
            W32LoadVa32FromUb(vaTbl.B(64 * 8));
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void RunKaratsubaMulPhase(
        W32Ptr u, W32Ptr inA, W32Ptr inB, __gm__ uint8_t* gmInA, __gm__ uint8_t* gmInB, int64_t nextOff,
        int32_t nextRows, bool aligned32, int32_t vCur, int32_t redKind, const uint32_t (&pentaExps)[3])
    {
        if constexpr (USE_V4) {
            W32EvalFirstPassV4(u, vCur);
        } else {
            W32EvalFirstPass<NW>(u, vCur);
        }

        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);

        if constexpr (USE_V4) {
            W32Clmul32V4_19(u, vCur);
            if (nextRows > 0) {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                W32IssueCopyIn<NW>(inA, inB, gmInA, gmInB, nextOff, nextRows, aligned32);
            }
            W32InterpCombine128FusedV4(u, vCur, redKind, pentaExps);
        } else if constexpr (NW == 4) {
            W32Clmul32Ultra19<NW, MODE>(u, vCur);
            if (nextRows > 0) {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                W32IssueCopyIn<NW>(inA, inB, gmInA, gmInB, nextOff, nextRows, aligned32);
            }
            W32InterpCombine128Fused<NW, MODE>(u, vCur, 2, redKind, pentaExps);
        } else {
            (void)vCur;
            W32Karatsuba256AfterFirstEval<NW, MODE>(
                u, redKind, pentaExps, inA, inB, gmInA, gmInB, nextOff, nextRows, aligned32);
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void RunPostReducePhase(
        W32Ptr u, const uint32_t (&p32)[NW], int32_t vCur, int32_t redKind, const uint32_t (&pentaExps)[3])
    {
        if constexpr (MODE == OP_MODE_MUL_REDUCE) {
            if (__builtin_expect(redKind == 1, 1)) {
                if constexpr (USE_V4) {
                    W32ReducePentanomial32Hyper7V4(u, vCur, pentaExps);
                } else {
                    (void)vCur;
                    W32ReducePentanomial32Hyper7<NW, C_BASE_VEC>(u, pentaExps);
                }
            } else if (__builtin_expect(redKind == 2, 0)) {
                (void)vCur;
                if constexpr (NW == 8) {
                    SetFlag<HardEvent::V_S>(EVENT_ID0);
                    WaitFlag<HardEvent::V_S>(EVENT_ID0);
                    W32InitDenseStepSeeds32<NW, USE_V4>(u, p32);
                    SetFlag<HardEvent::S_V>(EVENT_ID0);
                    WaitFlag<HardEvent::S_V>(EVENT_ID0);
                }
                W32ReduceDenseStep32<NW, MODE>(u);
                if constexpr (USE_V4) {
                    W32RepackSoAV4ForInterleave(u);
                }
            } else if constexpr (USE_V4) {
                (void)vCur;
                if (__builtin_expect(redKind == 0, 0)) {
                    W32RepackSoAV4ForInterleave(u);
                }
            }
        } else {
            (void)u;
            (void)p32;
            (void)vCur;
            (void)redKind;
            (void)pentaExps;
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void FinishTileOutput(
        __gm__ uint8_t* gmOutY, W32Ptr outY, W32Ptr vaTbl, int64_t processed, int32_t curRows, int32_t nextRows,
        bool aligned32)
    {
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        W32IssueCopyOut<OUT_BYTES>(gmOutY + processed * OUT_BYTES, outY, curRows, aligned32);
        if (nextRows > 0) {
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            if constexpr (!(NW == 4 && MODE == OP_MODE_MUL)) {
                W32LoadVa32FromUb(vaTbl);
            }
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void RunTileLoop(
        W32Ptr u, __gm__ uint8_t* gmInA, __gm__ uint8_t* gmInB, __gm__ uint8_t* gmOutY, int64_t rowCount,
        int32_t firstRows, bool aligned32, int32_t redKind, const uint32_t (&p32)[NW], const uint32_t (&pentaExps)[3])
    {
        const W32Ptr vaTbl = u.V(720);
        const W32Ptr inA = u.V(IN_A_VEC);
        const W32Ptr inB = inA.B(static_cast<int32_t>(IN_TILE_BYTES));
        const W32Ptr outY = u.V(OUT_Y_VEC);

        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        int64_t processed = 0;
        int32_t curRows = firstRows;

#pragma unroll 1
        while (processed < rowCount) {
            const int64_t nextOff = processed + curRows;
            const int32_t nextRows = ComputeNextTileRows(rowCount, nextOff);
            const int32_t vCur = SelectTileVecs(curRows, redKind);

            PrepareTileVaAndDeinterleave(u, inA, inB, vaTbl, vCur);
            RunKaratsubaMulPhase(u, inA, inB, gmInA, gmInB, nextOff, nextRows, aligned32, vCur, redKind, pentaExps);
            RunPostReducePhase(u, p32, vCur, redKind, pentaExps);
            W32InterleaveSoAU32ToAoS<NW, OUT_NW>(u, vaTbl, vCur);
            FinishTileOutput(gmOutY, outY, vaTbl, processed, curRows, nextRows, aligned32);

            processed = nextOff;
            curRows = nextRows;
        }
    }
};

} // namespace NsGf2Poly

#endif
