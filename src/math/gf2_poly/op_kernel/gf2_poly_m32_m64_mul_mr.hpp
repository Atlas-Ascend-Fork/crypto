/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_GF2_POLY_M32_M64_MUL_MR_HPP
#define CANN_CRYPTO_GF2_POLY_M32_M64_MUL_MR_HPP

#include "gf2_poly_m32_m64_clmul32.hpp"
#include "gf2_poly_m32_m64_clmul64.hpp"
#include "gf2_poly_m32_m64_lut.hpp"
#include "gf2_poly_m32_m64_reduce.hpp"

namespace NsGf2Poly {
namespace DetailM32M64 {

// Ping-pong tile step state, binary slot DMA helpers, and generic binary tiled kernel runner.

struct SwTileStep {
    int32_t cur;
    int32_t nxt;
    event_t evCur;
    event_t evNxt;
    int32_t curRows;
    int32_t calcRows;
    uint8_t reps;
    int64_t nextOff;
    bool hasNext;
    bool hasNext2;
};

template <int32_t TILE_ROWS>
static __aicore__ __attribute__((always_inline)) inline SwTileStep SwMakeTileStep(
    int64_t coreRows, int64_t processed, int32_t tileIdx)
{
    SwTileStep st{};
    st.cur = tileIdx & 1;
    st.nxt = st.cur ^ 1;
    st.evCur = (st.cur == 0) ? EVENT_ID0 : EVENT_ID1;
    st.evNxt = (st.cur == 0) ? EVENT_ID1 : EVENT_ID0;
    st.curRows = static_cast<int32_t>((coreRows - processed < TILE_ROWS) ? (coreRows - processed) : TILE_ROWS);
    st.calcRows = ((st.curRows + 63) / 64) * 64;
    st.reps = static_cast<uint8_t>(st.calcRows >> 6);
    st.nextOff = processed + TILE_ROWS;
    st.hasNext = (st.nextOff < coreRows);
    st.hasNext2 = (st.nextOff + TILE_ROWS < coreRows);
    return st;
}

template <int32_t W_BYTES, int32_t A0_VEC, int32_t B0_VEC, int32_t SLOT_STEP_VEC>
static __aicore__ __attribute__((always_inline)) inline void SwIssueBinaryCopyInSlot(
    SwBuf ub0, __gm__ uint8_t* aGm, __gm__ uint8_t* bGm, int32_t slot, int64_t rowOff, int32_t rows, event_t evMte2V)
{
    const uint32_t byteLen = static_cast<uint32_t>(rows * W_BYTES);
    M32RawGmToUb(ub0, (A0_VEC + slot * SLOT_STEP_VEC) * 64, aGm + rowOff * W_BYTES, byteLen);
    M32RawGmToUb(ub0, (B0_VEC + slot * SLOT_STEP_VEC) * 64, bGm + rowOff * W_BYTES, byteLen);
    SetFlag<HardEvent::MTE2_V>(evMte2V);
}

template <int32_t TILE_ROWS, int32_t W_BYTES, int32_t A0_VEC, int32_t B0_VEC, int32_t SLOT_STEP_VEC>
static __aicore__ __attribute__((always_inline)) inline void SwPrefetchNextBinaryAndWaitCur(
    SwBuf ub0, const SwBinaryGmSlice& io, int32_t tileIdx, const SwTileStep& st)
{
    if (st.hasNext) {
        if (tileIdx >= 1) {
            WaitFlag<HardEvent::V_MTE2>(st.evNxt);
        }
        const int32_t nextRows =
            static_cast<int32_t>((io.coreRows - st.nextOff < TILE_ROWS) ? (io.coreRows - st.nextOff) : TILE_ROWS);
        SwIssueBinaryCopyInSlot<W_BYTES, A0_VEC, B0_VEC, SLOT_STEP_VEC>(
            ub0, io.aGm, io.bGm, st.nxt, st.nextOff, nextRows, st.evNxt);
    }
    WaitFlag<HardEvent::MTE2_V>(st.evCur);
}

template <int32_t OUT_BYTES>
static __aicore__ __attribute__((always_inline)) inline void SwFlushTileUbToGm(
    __gm__ uint8_t* yGm, SwBuf ub0, int32_t yOffI32, int64_t processed, const SwTileStep& st)
{
    SetFlag<HardEvent::V_MTE3>(st.evCur);
    WaitFlag<HardEvent::V_MTE3>(st.evCur);
    M32RawUbToGm(yGm + processed * OUT_BYTES, ub0, yOffI32, static_cast<uint32_t>(st.curRows * OUT_BYTES));
    if (st.hasNext2) {
        SetFlag<HardEvent::MTE3_V>(st.evCur);
    }
}

template <typename K>
static __aicore__ __attribute__((always_inline)) inline void SwRunBinaryTiledKernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR modPoly, GM_ADDR y, const Gf2PolyTilingData* td)
{
    SwBinaryGmSlice io{};
    if (!SwResolveBinaryGm<K::W_BYTES, K::OUT_BYTES>(a, b, y, td, io)) {
        return;
    }
    SwUbArena<K::TOTAL_UB_BYTES> arena;
    const SwBuf ub0 = arena.ub0;

    if constexpr (K::HAS_MOD_DMA) {
        M32RawGmToUb(ub0, K::MOD_VEC * 64, (__gm__ uint8_t*)modPoly, static_cast<uint32_t>(K::W_BYTES + 1));
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    }
    const int32_t prefetch0 = static_cast<int32_t>((io.coreRows < K::TILE_LEN) ? io.coreRows : K::TILE_LEN);
    SwIssueBinaryCopyInSlot<K::W_BYTES, K::A0_SLOT_VEC, K::B0_SLOT_VEC, K::AB_SLOT_STEP_VEC>(
        ub0, io.aGm, io.bGm, 0, 0, prefetch0, EVENT_ID0);

    typename K::TileCtx ctx{};
    K::SetupKernel(ub0, ctx);

    int64_t processed = 0;
    int32_t tileIdx = 0;
#pragma unroll 1
    while (processed < io.coreRows) {
        const SwTileStep st = SwMakeTileStep<K::TILE_LEN>(io.coreRows, processed, tileIdx);
        SwPrefetchNextBinaryAndWaitCur<K::TILE_LEN, K::W_BYTES, K::A0_SLOT_VEC, K::B0_SLOT_VEC, K::AB_SLOT_STEP_VEC>(
            ub0, io, tileIdx, st);
        K::ExecTile(ub0, ctx, tileIdx, st);
        SwFlushTileUbToGm<K::OUT_BYTES>(
            io.yGm, ub0, (K::Y0_SLOT_VEC + st.cur * K::Y_SLOT_STEP_VEC) * 64, processed, st);
        processed = st.nextOff;
        ++tileIdx;
    }
}

template <typename Derived>
class SwBinaryTiledOpBase {
public:
    __aicore__ inline SwBinaryTiledOpBase() {}

    __aicore__ inline void Init(
        GM_ADDR a, GM_ADDR b, GM_ADDR /*t*/, GM_ADDR modPoly, GM_ADDR y, const Gf2PolyTilingData* td)
    {
        SwRunBinaryTiledKernel<Derived>(a, b, modPoly, y, td);
    }

    __aicore__ inline void Process() {}
};

} // namespace DetailM32M64

// Primary template: m=64 (NW == 2) batched MUL and MUL_REDUCE ping-pong engine.
template <int32_t NW, int32_t MODE>
class Gf2PolyM32_64 : public DetailM32M64::SwBinaryTiledOpBase<Gf2PolyM32_64<NW, MODE>> {
public:
    static_assert(NW == 2 && MODE != OP_MODE_REDUCE, "Primary template handles NW==2 MUL and MUL_REDUCE");
    static constexpr int32_t W_BYTES = 8;
    static constexpr int32_t OUT_NW = (MODE == OP_MODE_MUL) ? 4 : 2;
    static constexpr int32_t OUT_BYTES = OUT_NW * 4;

    static constexpr int32_t TILE_ROWS = (MODE == OP_MODE_MUL_REDUCE) ? 448 : 256;
    static constexpr int32_t TILE_LEN = TILE_ROWS;
    static constexpr int32_t S1_MUL = 320;
    static constexpr int32_t S3_MUL = (MODE == OP_MODE_MUL_REDUCE) ? 448 : 832;
    static constexpr int32_t MASK_ELEMS_MUL = (MODE == OP_MODE_MUL_REDUCE) ? 512 : 896;

    static constexpr int32_t VA_TBL_VEC = 248;
    static constexpr int32_t SB2_VEC = 512;
    static constexpr int32_t CONST_VEC = (MODE == OP_MODE_MUL_REDUCE) ? 512 : 576;
    static constexpr int32_t SB2_SCR_VEC = 592;
    static constexpr int32_t A0_VEC = (MODE == OP_MODE_MUL_REDUCE) ? 648 : 660;
    static constexpr int32_t A_SLOT_V = (MODE == OP_MODE_MUL_REDUCE) ? 14 : 8;
    static constexpr int32_t B0_VEC = A0_VEC + 2 * A_SLOT_V;
    static constexpr int32_t Y0_VEC = B0_VEC + 2 * A_SLOT_V;
    static constexpr int32_t Y_SLOT_V = (MODE == OP_MODE_MUL_REDUCE) ? 14 : 16;
    static constexpr int32_t MOD_VEC = Y0_VEC + 2 * Y_SLOT_V;
    static constexpr uint32_t TOTAL_UB_BYTES = static_cast<uint32_t>((MOD_VEC + 1) * 256);

    static constexpr bool HAS_MOD_DMA = (MODE == OP_MODE_MUL_REDUCE);
    static constexpr int32_t A0_SLOT_VEC = A0_VEC;
    static constexpr int32_t B0_SLOT_VEC = B0_VEC;
    static constexpr int32_t AB_SLOT_STEP_VEC = A_SLOT_V;
    static constexpr int32_t Y0_SLOT_VEC = Y0_VEC;
    static constexpr int32_t Y_SLOT_STEP_VEC = Y_SLOT_V;

    struct TileCtx {
        uint64_t p64;
    };

    static_assert(
        (CONST_VEC & 1) == 0 && (A0_VEC & 1) == 0 && (A_SLOT_V & 1) == 0 && (Y_SLOT_V & 1) == 0, "Even vec parity");
    static_assert(TOTAL_UB_BYTES <= 188416U, "m=64 binary UB budget <= 184.0 KiB");

    static __aicore__ __attribute__((always_inline)) inline void SetupKernel(DetailM32M64::SwBuf ub0, TileCtx& ctx)
    {
        const DetailM32M64::SwBuf bSb1 = ub0.At(256 * 64);
        if constexpr (MODE == OP_MODE_MUL_REDUCE) {
            InitMulReduce64VaTable(ub0, ub0, bSb1, ub0.At(VA_TBL_VEC * 64));
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            ctx.p64 = DetailM32M64::SwLoadU64(ub0, MOD_VEC * 64, 0U);
            SetMaskNorm();
            SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
            if (__builtin_expect(ctx.p64 == 0ULL, 1)) {
                DetailM32M64::SwInitClmulMasks10<MASK_ELEMS_MUL>(ub0.At(CONST_VEC * 64));
                PipeBarrier<PIPE_V>();
            }
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
        } else {
            ctx.p64 = 0ULL;
            DetailM32M64::SwInitClmulMasksUnrolled<MASK_ELEMS_MUL>(ub0.At(CONST_VEC * 64));
            DetailM32M64::SwSetVaB32Interleave2(ub0, 0, bSb1);
            PipeBarrier<PIPE_V>();
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void ExecTile(
        DetailM32M64::SwBuf ub0, const TileCtx& ctx, int32_t tileIdx, const DetailM32M64::SwTileStep& st)
    {
        if constexpr (MODE == OP_MODE_MUL_REDUCE) {
            RunTileMulReduce64(ub0, ctx.p64, tileIdx, st);
        } else {
            RunTileMul64(ub0, tileIdx, st);
        }
    }

private:
    static __aicore__ __attribute__((always_inline)) inline void InitMulReduce64VaTable(
        DetailM32M64::SwBuf ub0, DetailM32M64::SwBuf bSb0, DetailM32M64::SwBuf bSb1, DetailM32M64::SwBuf bVa)
    {
        constexpr int32_t S = S3_MUL;
#pragma unroll 1
        for (int32_t s = 0; s < 2; ++s) {
            const uint64_t aBase = reinterpret_cast<uint64_t>(ub0.p + (A0_VEC + s * A_SLOT_V) * 64);
            const uint64_t bBase = reinterpret_cast<uint64_t>(ub0.p + (B0_VEC + s * A_SLOT_V) * 64);
#pragma unroll 1
            for (int32_t i = 0; i < 16; ++i) {
                const uint64_t off = static_cast<uint64_t>(i) * 32ULL;
                DetailM32M64::SwStoreVaEntry(bVa, (2 + s) * 32, i, aBase + off);
                DetailM32M64::SwStoreVaEntry(bVa, (4 + s) * 32, i, bBase + off);
            }
            DetailM32M64::SwStoreVaDeint2xDst(
                bVa, s * 32, reinterpret_cast<uint64_t>(bSb1.p + s * S),
                reinterpret_cast<uint64_t>(bSb1.p + (2 + s) * S));
            DetailM32M64::SwStoreVaInt2xDst(
                bVa, (7 + s) * 32, reinterpret_cast<uint64_t>(ub0.p + (Y0_VEC + s * Y_SLOT_V) * 64));
        }
        DetailM32M64::SwStoreVaInt2xSrcFromDeint2x(
            bVa, 6 * 32, reinterpret_cast<uint64_t>(bSb0.p + 0 * S), reinterpret_cast<uint64_t>(bSb0.p + 1 * S));
        SetFlag<HardEvent::S_V>(EVENT_ID0);
    }

    static __aicore__ __attribute__((always_inline)) inline void RunTileMulReduce64(
        DetailM32M64::SwBuf ub0, uint64_t p64, int32_t tileIdx, const DetailM32M64::SwTileStep& st)
    {
        const DetailM32M64::SwBuf bSb0 = ub0;
        const DetailM32M64::SwBuf bSb1 = ub0.At(256 * 64);
        const DetailM32M64::SwBuf bConst = ub0.At(CONST_VEC * 64);
        const DetailM32M64::SwBuf bVa = ub0.At(VA_TBL_VEC * 64);
        const DetailM32M64::SwBuf bSb2Scr = ub0.At(SB2_SCR_VEC * 64);
        const uint16_t rs8 = (st.reps > 1U) ? 8U : 0U;
        const uint16_t rs16 = (st.reps > 1U) ? 16U : 0U;

        DetailM32M64::SwLoadVa01(bVa, 0 * 32);
        DetailM32M64::SwLoadVa23(bVa, (2 + st.cur) * 32);
        scatter_vnchwconv_b32(VA0, VA2, st.reps, rs8, rs16);
        DetailM32M64::SwLoadVa01(bVa, 1 * 32);
        DetailM32M64::SwLoadVa23(bVa, (4 + st.cur) * 32);
        scatter_vnchwconv_b32(VA0, VA2, st.reps, rs8, rs16);
        PipeBarrier<PIPE_V>();
        if (st.hasNext2) {
            SetFlag<HardEvent::V_MTE2>(st.evCur);
        }

        if (__builtin_expect(p64 == 0ULL, 1)) {
            DetailM32M64::SwClmul64ModX64Fused17V3<S3_MUL, MASK_ELEMS_MUL>(
                bSb0, bSb1, bSb2Scr, bConst, 6 * MASK_ELEMS_MUL, st.reps);
        } else {
            DetailM32M64::SwMulRedHorner64<S3_MUL>(bSb0, bSb1, bSb2Scr, p64);
        }

        if (tileIdx >= 2) {
            WaitFlag<HardEvent::MTE3_V>(st.evCur);
        }
        DetailM32M64::SwLoadVa01(bVa, (7 + st.cur) * 32);
        DetailM32M64::SwLoadVa23(bVa, 6 * 32);
        scatter_vnchwconv_b32(VA0, VA2, st.reps, rs16, rs8);
        PipeBarrier<PIPE_V>();
    }

    static __aicore__ __attribute__((always_inline)) inline void RunTileMul64(
        DetailM32M64::SwBuf ub0, int32_t tileIdx, const DetailM32M64::SwTileStep& st)
    {
        const DetailM32M64::SwBuf bSb0 = ub0;
        const DetailM32M64::SwBuf bSb1 = ub0.At(256 * 64);
        const DetailM32M64::SwBuf bSb2 = ub0.At(SB2_VEC * 64);
        const DetailM32M64::SwBuf bConst = ub0.At(CONST_VEC * 64);
        const DetailM32M64::SwBuf bAPack = bSb2.At(0 * S3_MUL);
        const DetailM32M64::SwBuf bBPack = bSb2.At(1 * S3_MUL);
        const int32_t aOffI32 = (A0_VEC + st.cur * A_SLOT_V) * 64;
        const int32_t bOffI32 = (B0_VEC + st.cur * A_SLOT_V) * 64;
        const int32_t yOffI32 = (Y0_VEC + st.cur * Y_SLOT_V) * 64;

        DetailM32M64::SwDeinterleaveAb64Gather<S1_MUL>(bSb0, bAPack, bBPack, ub0, aOffI32, bOffI32, st.reps);
        if (st.hasNext2) {
            SetFlag<HardEvent::V_MTE2>(st.evCur);
        }

        DetailM32M64::SwKaratsubaEval64DirectSb01<S1_MUL>(bSb0, bSb1, bAPack, bBPack, st.calcRows);
        DetailM32M64::SwClmul32NaturalSb01<S3_MUL, MASK_ELEMS_MUL>(
            bAPack, 0, bBPack, 0, bAPack, bBPack, bSb0, bSb1, bConst, static_cast<uint8_t>(3U * st.reps));
        DetailM32M64::SwKaratsubaCombine64Sb01<S1_MUL, true>(bSb0, bSb1, bAPack, bBPack, st.calcRows);

        DetailM32M64::Interleave4xU32B32PreSb0ToSb1(bSb0, bSb1, st.reps);
        if (tileIdx >= 2) {
            WaitFlag<HardEvent::MTE3_V>(st.evCur);
        }
        DetailM32M64::Interleave4xU32B32FinishSb1ToSb2(ub0, yOffI32, bSb1, st.reps);
    }
};

// Specialization: m=32 (NW == 1) batched MUL ping-pong engine with direct-to-output Interleave2x.
template <>
class Gf2PolyM32_64<1, OP_MODE_MUL> : public DetailM32M64::SwBinaryTiledOpBase<Gf2PolyM32_64<1, OP_MODE_MUL>> {
public:
    static constexpr int32_t W_BYTES = 4;
    static constexpr int32_t OUT_BYTES = 8;
    static constexpr int32_t MUL_TILE = 832;
    static constexpr int32_t TILE_LEN = MUL_TILE;
    static constexpr int32_t S3_MUL = 832;
    static constexpr int32_t MASK_ELEMS_MUL = 896;

    static constexpr int32_t CONST_VEC = 512;
    static constexpr int32_t IO_VEC = 596;
    static constexpr int32_t MOD_VEC = 0;
    static constexpr uint32_t TOTAL_UB_BYTES = 700U * 256U;

    static constexpr bool HAS_MOD_DMA = false;
    static constexpr int32_t A0_SLOT_VEC = IO_VEC;
    static constexpr int32_t B0_SLOT_VEC = IO_VEC + 13;
    static constexpr int32_t AB_SLOT_STEP_VEC = 26;
    static constexpr int32_t Y0_SLOT_VEC = IO_VEC + 52;
    static constexpr int32_t Y_SLOT_STEP_VEC = 26;

    struct TileCtx {};

    static __aicore__ __attribute__((always_inline)) inline void SetupKernel(DetailM32M64::SwBuf ub0, TileCtx& /*ctx*/)
    {
        DetailM32M64::SwInitClmulMasksUnrolled<MASK_ELEMS_MUL>(ub0.At(CONST_VEC * 64));
        RawSetVaDst16Linear((uint64_t)(ub0.At(256 * 64).p), 32ULL);
        PipeBarrier<PIPE_V>();
    }

    static __aicore__ __attribute__((always_inline)) inline void ExecTile(
        DetailM32M64::SwBuf ub0, const TileCtx& /*ctx*/, int32_t tileIdx, const DetailM32M64::SwTileStep& st)
    {
        const DetailM32M64::SwBuf bSb1 = ub0.At(256 * 64);
        const DetailM32M64::SwBuf bConst = ub0.At(CONST_VEC * 64);
        const int32_t abVec = IO_VEC + st.cur * 26;
        const int32_t yOffI32 = (Y0_SLOT_VEC + st.cur * 26) * 64;

        DetailM32M64::SwClmul32NaturalSb01<S3_MUL, MASK_ELEMS_MUL, true>(
            ub0, 0, ub0, 64, ub0.At(abVec * 64), ub0.At((abVec + 13) * 64), ub0, bSb1, bConst, st.reps);
        if (st.hasNext2) {
            SetFlag<HardEvent::V_MTE2>(st.evCur);
        }
        DetailM32M64::SwInterleave2xU32ToDst(ub0, 0, ub0, yOffI32, st.reps, tileIdx >= 2, st.evCur);
    }
};

// Specialization: m=32 (NW == 1) batched MUL_REDUCE ping-pong engine with fused pre-fold pentanomial fast path.
template <>
class Gf2PolyM32_64<1, OP_MODE_MUL_REDUCE>
    : public DetailM32M64::SwBinaryTiledOpBase<Gf2PolyM32_64<1, OP_MODE_MUL_REDUCE>> {
public:
    static constexpr int32_t W_BYTES = 4;
    static constexpr int32_t OUT_BYTES = 4;
    static constexpr int32_t MUL_TILE = 832;
    static constexpr int32_t TILE_LEN = MUL_TILE;
    static constexpr int32_t S3_MUL = 832;
    static constexpr int32_t MASK_ELEMS_MUL = 896;

    static constexpr int32_t CONST_VEC = 512;
    static constexpr int32_t AB0_VEC = 610;
    static constexpr int32_t Y0_VEC = 662;
    static constexpr int32_t LUT_VEC = 688;
    static constexpr int32_t MOD_VEC = 704;
    static constexpr uint32_t TOTAL_UB_BYTES = 705U * 256U;

    static constexpr bool HAS_MOD_DMA = true;
    static constexpr int32_t A0_SLOT_VEC = AB0_VEC;
    static constexpr int32_t B0_SLOT_VEC = AB0_VEC + 13;
    static constexpr int32_t AB_SLOT_STEP_VEC = 26;
    static constexpr int32_t Y0_SLOT_VEC = Y0_VEC;
    static constexpr int32_t Y_SLOT_STEP_VEC = 13;

    struct TileCtx {
        uint32_t pentaExps[3];
        int32_t redKind;
    };

    static_assert((CONST_VEC & 1) == 0 && (AB0_VEC & 1) == 0, "Even parity for bConst and a0/a1");
    static_assert(TOTAL_UB_BYTES <= 188416U, "m=32 mul_reduce UB budget <= 184.0 KiB");

    static __aicore__ __attribute__((always_inline)) inline void SetupKernel(DetailM32M64::SwBuf ub0, TileCtx& ctx)
    {
        const DetailM32M64::SwBuf bSb1 = ub0.At(256 * 64);
        const DetailM32M64::SwBuf bConst = ub0.At(CONST_VEC * 64);
        ctx.pentaExps[0] = 1U;
        ctx.pentaExps[1] = 1U;
        ctx.pentaExps[2] = 1U;
        DetailM32M64::SwInitClmulMasksUnrolled<MASK_ELEMS_MUL>(bConst);

        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        uint32_t p32[1] = {DetailM32M64::SwLoadU32(ub0, MOD_VEC * 64, 0U)};
        ctx.redKind = DetailM32M64::ClassifyMrModPoly<1>(p32, ctx.pentaExps);
        if (ctx.redKind == 2) {
            DetailM32M64::SwDup32(
                bConst, 6 * MASK_ELEMS_MUL, static_cast<int32_t>(0x000003FC),
                static_cast<uint8_t>(MASK_ELEMS_MUL / 64));
            PipeBarrier<PIPE_V>();
            DetailM32M64::SwInitFullLutCompact<1>(ub0, LUT_VEC * 64, ub0, bSb1, p32, EVENT_ID0);
        } else {
            PipeBarrier<PIPE_V>();
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void ExecTile(
        DetailM32M64::SwBuf ub0, const TileCtx& ctx, int32_t tileIdx, const DetailM32M64::SwTileStep& st)
    {
        const DetailM32M64::SwBuf bSb1 = ub0.At(256 * 64);
        const DetailM32M64::SwBuf bConst = ub0.At(CONST_VEC * 64);
        const int32_t abVec = AB0_VEC + st.cur * 26;
        const int32_t yOffI32 = (Y0_VEC + st.cur * 13) * 64;

        DetailM32M64::SwClmul32NaturalSb01<S3_MUL, MASK_ELEMS_MUL, false, true>(
            ub0, 0 * S3_MUL, ub0, 1 * S3_MUL, ub0.At(abVec * 64), ub0.At((abVec + 13) * 64), ub0, bSb1, bConst, st.reps,
            ctx.pentaExps[0], ctx.pentaExps[1], ctx.pentaExps[2]);
        if (st.hasNext2) {
            SetFlag<HardEvent::V_MTE2>(st.evCur);
        }

        if (__builtin_expect(ctx.redKind == 1, 1)) {
            DetailM32M64::SwReducePentanomial32AfterPreFoldFast<S3_MUL>(
                ub0, bSb1, ctx.pentaExps[0], ctx.pentaExps[1], ctx.pentaExps[2], st.reps);
            if (tileIdx >= 2) {
                WaitFlag<HardEvent::MTE3_V>(st.evCur);
            }
            DetailM32M64::SwSub16(ub0, yOffI32, ub0, 4 * S3_MUL, bSb1, 1 * S3_MUL, st.reps);
            PipeBarrier<PIPE_V>();
        } else {
            if (ctx.redKind == 2) {
                DetailM32M64::SwReduceFullLutCompactSb01<1, S3_MUL>(
                    ub0, 0 * S3_MUL, 0 * S3_MUL, 1 * S3_MUL, 2 * S3_MUL, bSb1, ub0, LUT_VEC * 64, bConst,
                    6 * MASK_ELEMS_MUL, st.reps);
            }
            if (tileIdx >= 2) {
                WaitFlag<HardEvent::MTE3_V>(st.evCur);
            }
            SetMaskNorm();
            SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
            DetailM32M64::SwOr(ub0, yOffI32, ub0, 0, ub0, 0, st.reps);
            PipeBarrier<PIPE_V>();
        }
    }
};

} // namespace NsGf2Poly

#endif
