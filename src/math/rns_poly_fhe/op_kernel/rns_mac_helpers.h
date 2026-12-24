/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_RNS_POLY_FHE_MAC_HELPERS_H
#define CANN_CRYPTO_RNS_POLY_FHE_MAC_HELPERS_H

#include "rns_common_u32.h"
#include "rns_small_mac.h"
#include "rns_wide_ops.h"

namespace cann_crypto_rns_vec {

struct RnsMacGlobals {
    AscendC::GlobalTensor<uint32_t> x;
    AscendC::GlobalTensor<uint32_t> p;
    AscendC::GlobalTensor<uint32_t> out;
    AscendC::GlobalTensor<uint32_t> q;
    AscendC::GlobalTensor<uint64_t> mu;

    __aicore__ inline void Bind(GM_ADDR x_gm, GM_ADDR p_gm, GM_ADDR o_gm, GM_ADDR q_gm, GM_ADDR mu_gm)
    {
        x.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(x_gm));
        p.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(p_gm));
        out.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(o_gm));
        q.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(q_gm));
        mu.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(mu_gm));
    }
};

template <uint32_t T>
__aicore__ inline void flush_wide_chunk(
    RnsWideOps<T>& wide, AscendC::LocalTensor<int32_t> lo, AscendC::LocalTensor<int32_t> hi,
    AscendC::LocalTensor<int32_t> sum, AscendC::LocalTensor<int32_t> tmp, uint32_t q, uint64_t mu, uint32_t count,
    bool first_chunk)
{
    wide.ReduceSum(tmp, lo, hi, q, mu, count);
    if (first_chunk) {
        AscendC::Adds(sum, tmp, 0, T);
        vec_barrier();
    } else {
        wide.Add(sum, sum, tmp, q);
    }
}

template <uint32_t T>
__aicore__ inline void mac_small_tile_step(
    RnsSmallMac<T>& mac, RnsSumReducer<T>& reducer, AscendC::TQue<AscendC::TPosition::VECIN, 1>& inq,
    AscendC::TQue<AscendC::TPosition::VECOUT, 1>& outq, AscendC::LocalTensor<int32_t> acc, RnsMacGlobals& g,
    uint64_t terms, uint64_t limbs, uint64_t n, uint64_t l, uint64_t off)
{
    const uint32_t prime = g.q.GetValue(l);
    const uint64_t recip = g.mu.GetValue(l);
    AscendC::Duplicate(acc, 0, 6U * T);
    vec_barrier();
    for (uint64_t t = 0ULL; t < terms; ++t) {
        auto in = inq.AllocTensor<uint32_t>();
        AscendC::DataCopy(in, g.x[((t * 2ULL) * limbs + l) * n + off], T);
        AscendC::DataCopy(in[T], g.x[((t * 2ULL + 1ULL) * limbs + l) * n + off], T);
        AscendC::DataCopy(in[2U * T], g.p[(t * limbs + l) * n + off], T);
        inq.EnQue(in);
        auto cur = inq.DeQue<int32_t>();
        mac.Accumulate(acc, acc[T], acc[2U * T], cur, cur[2U * T]);
        mac.Accumulate(acc[3U * T], acc[4U * T], acc[5U * T], cur[T], cur[2U * T]);
        inq.FreeTensor(cur);
        if ((t & 3ULL) == 3ULL && t + 1ULL < terms) {
            mac.Normalize(acc, acc[T], acc[2U * T]);
            mac.Normalize(acc[3U * T], acc[4U * T], acc[5U * T]);
        }
    }
    auto y = outq.AllocTensor<int32_t>();
    mac.Finish(y, acc, acc[T], acc[2U * T], prime, recip, reducer);
    mac.Finish(y[T], acc[3U * T], acc[4U * T], acc[5U * T], prime, recip, reducer);
    outq.EnQue(y);
    auto ready = outq.DeQue<uint32_t>();
    AscendC::DataCopy(g.out[l * n + off], ready, T);
    AscendC::DataCopy(g.out[(limbs + l) * n + off], ready[T], T);
    outq.FreeTensor(ready);
}

template <uint32_t T>
__aicore__ inline void run_mac_small_vector(
    GM_ADDR x_gm, GM_ADDR p_gm, GM_ADDR o_gm, GM_ADDR q_gm, GM_ADDR mu_gm, uint64_t terms, uint64_t limbs, uint64_t n)
{
    const uint64_t tiles = n / T;
    if (terms == 0ULL || limbs == 0ULL || tiles == 0ULL) {
        return;
    }
    RnsSmallMacPipe<T> ctx;
    ctx.Init();
    RnsMacGlobals g;
    g.Bind(x_gm, p_gm, o_gm, q_gm, mu_gm);
    const uint64_t total_tasks = limbs * tiles;
    for (uint64_t task = AscendC::GetBlockIdx(); task < total_tasks; task += AscendC::GetBlockNum()) {
        mac_small_tile_step<T>(
            ctx.mac, ctx.reducer, ctx.inq, ctx.outq, ctx.acc, g, terms, limbs, n, task / tiles, (task % tiles) * T);
    }
}

template <uint32_t T>
__aicore__ inline void mac_general_tile_step(
    RnsWideOps<T>& wide, AscendC::TQue<AscendC::TPosition::VECIN, 1>& inq,
    AscendC::TQue<AscendC::TPosition::VECOUT, 1>& outq, AscendC::LocalTensor<int32_t> lo, RnsMacGlobals& g,
    uint64_t terms, uint64_t limbs, uint64_t n, uint64_t cv, uint64_t l, uint64_t off)
{
    const uint32_t q = g.q.GetValue(l);
    const uint64_t mu = g.mu.GetValue(l);
    const uint32_t chunk_lim = cann_crypto_rns_u32::lazy_chunk_limit_u32(q);
    uint32_t in_chunk = 0U;
    bool has_sum = false;
    AscendC::Duplicate(lo, 0, 2U * T);
    vec_barrier();
    for (uint64_t t = 0ULL; t < terms; ++t) {
        auto in = inq.AllocTensor<uint32_t>();
        AscendC::DataCopy(in, g.x[((t * 2ULL + cv) * limbs + l) * n + off], T);
        AscendC::DataCopy(in[T], g.p[(t * limbs + l) * n + off], T);
        inq.EnQue(in);
        auto cur = inq.DeQue<int32_t>();
        wide.Mac(lo, lo[T], cur, cur[T]);
        inq.FreeTensor(cur);
        ++in_chunk;
        if (in_chunk == chunk_lim || t + 1ULL == terms) {
            flush_wide_chunk<T>(wide, lo, lo[T], lo[2U * T], lo[3U * T], q, mu, in_chunk, !has_sum);
            has_sum = true;
            in_chunk = 0U;
            if (t + 1ULL < terms) {
                AscendC::Duplicate(lo, 0, 2U * T);
                vec_barrier();
            }
        }
    }
    auto y = outq.AllocTensor<int32_t>();
    AscendC::Adds(y, lo[2U * T], 0, T);
    vec_barrier();
    outq.EnQue(y);
    auto ready = outq.DeQue<uint32_t>();
    AscendC::DataCopy(g.out[(cv * limbs + l) * n + off], ready, T);
    outq.FreeTensor(ready);
}

template <uint32_t T>
__aicore__ inline void run_mac_general_vector(
    GM_ADDR x_gm, GM_ADDR p_gm, GM_ADDR o_gm, GM_ADDR q_gm, GM_ADDR mu_gm, uint64_t terms, uint64_t limbs, uint64_t n)
{
    const uint64_t tiles = n / T;
    const uint64_t limb_tiles = limbs * tiles;
    if (terms == 0ULL || limbs == 0ULL || tiles == 0ULL || limb_tiles == 0ULL) {
        return;
    }
    AscendC::TPipe pipe;
    RnsWideOps<T> wide;
    wide.Init(pipe);
    AscendC::TQue<AscendC::TPosition::VECIN, 1> inq;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> outq;
    AscendC::TBuf<AscendC::TPosition::VECCALC> accum;
    pipe.InitBuffer(inq, 1U, 2U * T * sizeof(uint32_t));
    pipe.InitBuffer(outq, 1U, T * sizeof(uint32_t));
    pipe.InitBuffer(accum, 4U * T * sizeof(uint32_t));
    auto lo = accum.Get<int32_t>();
    RnsMacGlobals g;
    g.Bind(x_gm, p_gm, o_gm, q_gm, mu_gm);
    const uint64_t total_tasks = 2ULL * limb_tiles;
    for (uint64_t task = AscendC::GetBlockIdx(); task < total_tasks; task += AscendC::GetBlockNum()) {
        const uint64_t off = (task % tiles) * T;
        const uint64_t l = (task / tiles) % limbs;
        const uint64_t cv = task / limb_tiles;
        mac_general_tile_step<T>(wide, inq, outq, lo, g, terms, limbs, n, cv, l, off);
    }
}

} // namespace cann_crypto_rns_vec

#endif // CANN_CRYPTO_RNS_POLY_FHE_MAC_HELPERS_H
