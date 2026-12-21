/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_GF2_POLY_M8_TINY_HPP
#define CANN_CRYPTO_GF2_POLY_M8_TINY_HPP

#include "gf2_poly_m8_ops.hpp"

namespace NsGf2Poly {

// Scalar GF(2)[x] m=8 arithmetic helpers, unaligned tail handler, and compact small-batch Horner kernel (N <= 64).

static __aicore__ __attribute__((always_inline)) inline uint32_t M8ScalarClmul8(uint32_t av, uint32_t bv)
{
    uint32_t prod = 0U;
#pragma unroll 1
    for (int32_t k = 0; k < 8; ++k) {
        prod ^= (av & (0U - ((bv >> k) & 1U))) << k;
    }
    return prod;
}

static __aicore__ __attribute__((always_inline)) inline uint8_t M8ScalarReduce8(uint32_t prod, uint32_t pFull)
{
#pragma unroll 1
    for (int32_t bit = 7; bit >= 0; --bit) {
        prod ^= (pFull << bit) & (0U - ((prod >> (8 + bit)) & 1U));
    }
    return static_cast<uint8_t>(prod & 0xFFU);
}

static __aicore__ __attribute__((always_inline)) inline uint8_t M8ScalarMulReduceHornerFixed(
    uint32_t av, uint32_t bv, uint32_t pFull)
{
    uint32_t acc = 0U;
#pragma unroll 1
    for (int32_t k = 7; k >= 0; --k) {
        acc = (acc << 1) ^ (av & (0U - ((bv >> k) & 1U)));
        acc ^= pFull & (0U - (acc >> 8));
    }
    return static_cast<uint8_t>(acc);
}

static __aicore__ __attribute__((always_inline)) inline uint8_t M8ScalarMulReduceWhile(
    uint32_t av, uint32_t bv, uint32_t pFull)
{
    uint32_t acc = 0U;
#pragma unroll 1
    while (bv != 0U) {
        acc ^= av & (0U - (bv & 1U));
        av = (av << 1) ^ (pFull & (0U - (av >> 7)));
        bv >>= 1;
    }
    return static_cast<uint8_t>(acc);
}

template <int32_t MODE>
static __aicore__ __attribute__((always_inline)) inline void M8ScalarTailComputeRow(
    M8Ptr ubScr, uint32_t r, uint32_t pFull)
{
    if constexpr (MODE == OP_MODE_MUL_REDUCE) {
        const uint32_t av = static_cast<uint32_t>(M8LoadU8(ubScr, r));
        const uint32_t bv = static_cast<uint32_t>(M8LoadU8(ubScr.B(128), r));
        M8StoreU8(ubScr.B(512), r, M8ScalarMulReduceHornerFixed(av, bv, pFull));
    } else if constexpr (MODE == OP_MODE_MUL) {
        const uint32_t av = static_cast<uint32_t>(M8LoadU8(ubScr, r));
        const uint32_t bv = static_cast<uint32_t>(M8LoadU8(ubScr.B(128), r));
        const uint32_t prod = M8ScalarClmul8(av, bv);
        M8StoreU8(ubScr.B(512), 2U * r, static_cast<uint8_t>(prod & 0xFFU));
        M8StoreU8(ubScr.B(512), 2U * r + 1U, static_cast<uint8_t>((prod >> 8) & 0xFFU));
    } else {
        const uint32_t prod =
            static_cast<uint32_t>(M8LoadU8(ubScr, 2U * r)) | (static_cast<uint32_t>(M8LoadU8(ubScr, 2U * r + 1U)) << 8);
        M8StoreU8(ubScr.B(512), r, M8ScalarReduce8(prod, pFull));
    }
}

// Scalar tail handler executed only when row count is not a multiple of 32 or GM pointers are unaligned.
template <int32_t MODE>
static __aicore__ __attribute__((always_inline)) inline void M8ScalarTail(
    M8Ptr ubScr, __gm__ uint8_t* aGm, __gm__ uint8_t* bGm, __gm__ uint8_t* tGm, __gm__ uint8_t* modGm,
    __gm__ uint8_t* yGm, int64_t startOff, int64_t totalRows)
{
    constexpr uint32_t outW = (MODE == OP_MODE_MUL) ? 2U : 1U;
    uint32_t pFull = 0x100U;
    if constexpr (MODE != OP_MODE_MUL) {
        M8RawGmToUbAlign8(ubScr.B(256), modGm, 2U);
        M8SyncMte2S<EVENT_ID0>();
        pFull |= static_cast<uint32_t>(M8LoadU8(ubScr.B(256), 0U));
    }
    int64_t off = startOff;
#pragma unroll 1
    while (off < totalRows) {
        const uint32_t chunk = static_cast<uint32_t>((totalRows - off > 64) ? 64 : (totalRows - off));
        if constexpr (MODE != OP_MODE_REDUCE) {
            M8RawGmToUbAlign8(ubScr, aGm + off, chunk);
            M8RawGmToUbAlign8(ubScr.B(128), bGm + off, chunk);
        } else {
            M8RawGmToUbAlign8(ubScr, tGm + off * 2, chunk * 2U);
        }
        M8SyncMte2S<EVENT_ID0>();

#pragma unroll 1
        for (uint32_t r = 0; r < chunk; ++r) {
            M8ScalarTailComputeRow<MODE>(ubScr, r, pFull);
        }
        M8SyncSMte3<EVENT_ID0>();
        M8RawUbToGmAlign8(yGm + off * outW, ubScr.B(512), chunk * outW);
        off += chunk;
        if (off < totalRows) {
            PipeBarrier<PIPE_ALL>();
        }
    }
}

#if defined(__CCE_AICORE__)
template <int32_t MODE>
static __aicore__ __attribute__((always_inline)) inline void M8TinyComputeRowAicore(
    __ubuf__ uint8_t* ub, uint32_t r, uint32_t pFull)
{
    if constexpr (MODE == OP_MODE_MUL_REDUCE) {
        ub[192U + r] = M8ScalarMulReduceWhile(static_cast<uint32_t>(ub[r]), static_cast<uint32_t>(ub[64U + r]), pFull);
    } else if constexpr (MODE == OP_MODE_MUL) {
        const uint32_t prod = M8ScalarClmul8(static_cast<uint32_t>(ub[r]), static_cast<uint32_t>(ub[64U + r]));
        ub[192U + 2U * r] = static_cast<uint8_t>(prod & 0xFFU);
        ub[192U + 2U * r + 1U] = static_cast<uint8_t>((prod >> 8) & 0xFFU);
    } else {
        const uint32_t prod = static_cast<uint32_t>(ub[2U * r]) | (static_cast<uint32_t>(ub[2U * r + 1U]) << 8);
        ub[192U + r] = M8ScalarReduce8(prod, pFull);
    }
}

template <int32_t MODE>
static __aicore__ __attribute__((always_inline)) inline void M8TinyRunAicore(
    GM_ADDR a, GM_ADDR b, GM_ADDR t, GM_ADDR modPoly, GM_ADDR y, uint32_t rows)
{
    constexpr uint32_t outW = (MODE == OP_MODE_MUL) ? 2U : 1U;
    __ubuf__ uint8_t* const ub = reinterpret_cast<__ubuf__ uint8_t*>(0);
    if constexpr (MODE != OP_MODE_REDUCE) {
        copy_gm_to_ubuf_align_b8(ub, (__gm__ void*)a, 0, 1, rows, 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b8(ub + 64, (__gm__ void*)b, 0, 1, rows, 0, 0, 0, 0);
    } else {
        copy_gm_to_ubuf_align_b8(ub, (__gm__ void*)t, 0, 1, rows * 2U, 0, 0, 0, 0);
    }
    if constexpr (MODE != OP_MODE_MUL) {
        copy_gm_to_ubuf_align_b8(ub + 128, (__gm__ void*)modPoly, 0, 1, 1U, 0, 0, 0, 0);
    }
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

    uint32_t pFull = 0x100U;
    if constexpr (MODE != OP_MODE_MUL) {
        pFull |= static_cast<uint32_t>(ub[128]);
    }
#pragma unroll 1
    for (uint32_t r = 0; r < rows; ++r) {
        M8TinyComputeRowAicore<MODE>(ub, r, pFull);
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b8((__gm__ void*)y, ub + 192, 0, 1, rows * outW, 0, 0, 0, 0);
}
#endif

// Compact rolled scalar Horner kernel for m=8 small batches (N <= 64).
template <int32_t MODE>
class Gf2PolyM8Tiny {
public:
    __aicore__ inline Gf2PolyM8Tiny() {}

    __aicore__ __attribute__((always_inline)) inline void Init(
        GM_ADDR a, GM_ADDR b, GM_ADDR t, GM_ADDR modPoly, GM_ADDR y, const Gf2PolyTilingData* td)
    {
        const uint32_t rows = static_cast<uint32_t>(td->totalRows);
#if defined(__CCE_AICORE__)
        M8TinyRunAicore<MODE>(a, b, t, modPoly, y, rows);
#else
        if (GetBlockIdx() != 0 || rows == 0U) {
            return;
        }
        TPipe pipe;
        TBuf<TPosition::VECCALC> ubBuf;
        pipe.InitBuffer(ubBuf, 1024U);
        M8ScalarTail<MODE>(
            M8Ptr(ubBuf.Get<uint8_t>().GetPhyAddr()), (__gm__ uint8_t*)a, (__gm__ uint8_t*)b, (__gm__ uint8_t*)t,
            (__gm__ uint8_t*)modPoly, (__gm__ uint8_t*)y, 0, static_cast<int64_t>(rows));
#endif
    }

    __aicore__ inline void Process() {}
};

} // namespace NsGf2Poly

#endif
