/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_RNS_POLY_FHE_KS_IP_HELPERS_H
#define CANN_CRYPTO_RNS_POLY_FHE_KS_IP_HELPERS_H

#include "rns_mac_helpers.h"

namespace cann_crypto_rns_vec {

struct RnsKsIpAddrs {
    GM_ADDR x;
    GM_ADDR key0;
    GM_ADDR key1;
    GM_ADDR out;
    GM_ADDR primes;
    GM_ADDR mu;
    GM_ADDR original0;
    GM_ADDR original1;
    GM_ADDR factors;
};

struct RnsKsIpArgs {
    RnsKsIpAddrs addr;
    uint64_t batch_cnt;
    uint64_t limb_cnt;
    uint64_t poly_n;
    uint64_t digit_cnt;
    uint64_t key_stride;
    uint64_t cur_limbs;
    uint64_t sp_offset;
    uint64_t orig_stride;
    uint64_t affine_flag;
};

struct RnsKsIpGlobals {
    AscendC::GlobalTensor<uint32_t> x;
    AscendC::GlobalTensor<uint32_t> k0;
    AscendC::GlobalTensor<uint32_t> k1;
    AscendC::GlobalTensor<uint32_t> q;
    AscendC::GlobalTensor<uint64_t> mu;
    AscendC::GlobalTensor<uint32_t> out;
    AscendC::GlobalTensor<uint32_t> orig0;
    AscendC::GlobalTensor<uint32_t> orig1;
    AscendC::GlobalTensor<uint32_t> factors;

    __aicore__ inline void Bind(const RnsKsIpArgs& args)
    {
        x.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(args.addr.x));
        k0.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(args.addr.key0));
        k1.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(args.addr.key1));
        q.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(args.addr.primes));
        mu.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(args.addr.mu));
        out.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(args.addr.out));
        if (args.affine_flag != 0ULL) {
            orig0.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(args.addr.original0));
            orig1.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(args.addr.original1));
            factors.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(args.addr.factors));
        }
    }
};

template <uint32_t T>
__aicore__ inline AscendC::LocalTensor<int32_t> ks_ip_load_digit(
    AscendC::TQue<AscendC::TPosition::VECIN, 1>& inq, RnsKsIpGlobals& g, const RnsKsIpArgs& args, uint64_t b,
    uint64_t d, uint64_t idx, uint64_t ki, uint64_t off)
{
    auto in = inq.AllocTensor<uint32_t>();
    AscendC::DataCopy(in, g.x[((b * args.digit_cnt + d) * args.limb_cnt + idx) * args.poly_n + off], T);
    AscendC::DataCopy(in[T], g.k0[(d * args.key_stride + ki) * args.poly_n + off], T);
    AscendC::DataCopy(in[2U * T], g.k1[(d * args.key_stride + ki) * args.poly_n + off], T);
    inq.EnQue(in);
    return inq.DeQue<int32_t>();
}

template <uint32_t T>
__aicore__ inline void ks_ip_finish_output(
    RnsModOps<T>& mod, AscendC::TQue<AscendC::TPosition::VECIN, 1>& inq,
    AscendC::TQue<AscendC::TPosition::VECOUT, 1>& outq, AscendC::LocalTensor<int32_t> y, RnsKsIpGlobals& g,
    const RnsKsIpArgs& args, uint64_t b, uint64_t idx, uint64_t off, uint32_t q)
{
    if (args.affine_flag != 0ULL && idx < args.cur_limbs) {
        const uint64_t orig_at = (b * args.orig_stride + idx) * args.poly_n + off;
        auto in = inq.AllocTensor<uint32_t>();
        AscendC::DataCopy(in, g.orig0[orig_at], T);
        AscendC::DataCopy(in[T], g.orig1[orig_at], T);
        inq.EnQue(in);
        auto cur = inq.DeQue<int32_t>();
        const uint32_t w = g.factors.GetValue(idx);
        const uint32_t ws = cann_crypto_rns_u32::shoup_from_const_u32(w, q);
        mod.Shoup(cur, cur, w, ws, q);
        mod.Add(y, y, cur, q);
        mod.Shoup(cur[T], cur[T], w, ws, q);
        mod.Add(y[T], y[T], cur[T], q);
        inq.FreeTensor(cur);
    }
    outq.EnQue(y);
    auto ready = outq.DeQue<uint32_t>();
    AscendC::DataCopy(g.out[(b * args.limb_cnt + idx) * args.poly_n + off], ready, T);
    AscendC::DataCopy(g.out[((args.batch_cnt + b) * args.limb_cnt + idx) * args.poly_n + off], ready[T], T);
    outq.FreeTensor(ready);
}

template <uint32_t T>
__aicore__ inline void ks_ip_small_tile_step(
    RnsSmallMacPipe<T>& ctx, RnsKsIpGlobals& g, const RnsKsIpArgs& args, uint64_t b, uint64_t idx, uint64_t off)
{
    const uint64_t ki = idx < args.cur_limbs ? idx : (idx + args.sp_offset - args.cur_limbs);
    const uint32_t q = g.q.GetValue(idx);
    const uint64_t mu = g.mu.GetValue(idx);
    AscendC::Duplicate(ctx.acc, 0, 6U * T);
    vec_barrier();
    for (uint64_t d = 0ULL; d < args.digit_cnt; ++d) {
        auto cur = ks_ip_load_digit<T>(ctx.inq, g, args, b, d, idx, ki, off);
        ctx.mac.Accumulate(ctx.acc, ctx.acc[T], ctx.acc[2U * T], cur, cur[T]);
        ctx.mac.Accumulate(ctx.acc[3U * T], ctx.acc[4U * T], ctx.acc[5U * T], cur, cur[2U * T]);
        ctx.inq.FreeTensor(cur);
        if ((d & 3ULL) == 3ULL && d + 1ULL < args.digit_cnt) {
            ctx.mac.Normalize(ctx.acc, ctx.acc[T], ctx.acc[2U * T]);
            ctx.mac.Normalize(ctx.acc[3U * T], ctx.acc[4U * T], ctx.acc[5U * T]);
        }
    }
    auto y = ctx.outq.template AllocTensor<int32_t>();
    ctx.mac.Finish(y, ctx.acc, ctx.acc[T], ctx.acc[2U * T], q, mu, ctx.reducer);
    ctx.mac.Finish(y[T], ctx.acc[3U * T], ctx.acc[4U * T], ctx.acc[5U * T], q, mu, ctx.reducer);
    ks_ip_finish_output<T>(ctx.reducer.Mod(), ctx.inq, ctx.outq, y, g, args, b, idx, off, q);
}

template <uint32_t T>
__aicore__ inline void run_ks_ip_small_vector(const RnsKsIpArgs& args)
{
    const uint64_t tiles = args.poly_n / T;
    const uint64_t limb_tiles = args.limb_cnt * tiles;
    if (args.batch_cnt == 0ULL || args.limb_cnt == 0ULL || tiles == 0ULL || limb_tiles == 0ULL ||
        args.digit_cnt == 0ULL) {
        return;
    }
    RnsSmallMacPipe<T> ctx;
    ctx.Init();
    RnsKsIpGlobals g;
    g.Bind(args);
    const uint64_t total_tasks = args.batch_cnt * limb_tiles;
    for (uint64_t task = AscendC::GetBlockIdx(); task < total_tasks; task += AscendC::GetBlockNum()) {
        ks_ip_small_tile_step<T>(ctx, g, args, task / limb_tiles, (task / tiles) % args.limb_cnt, (task % tiles) * T);
    }
}

template <uint32_t T>
__aicore__ inline void ks_ip_general_tile_step(
    RnsWideOps<T>& wide, AscendC::TQue<AscendC::TPosition::VECIN, 1>& inq,
    AscendC::TQue<AscendC::TPosition::VECOUT, 1>& outq, AscendC::LocalTensor<int32_t> acc, RnsKsIpGlobals& g,
    const RnsKsIpArgs& args, uint64_t b, uint64_t idx, uint64_t off)
{
    const uint64_t ki = idx < args.cur_limbs ? idx : (idx + args.sp_offset - args.cur_limbs);
    const uint32_t q = g.q.GetValue(idx);
    const uint64_t mu = g.mu.GetValue(idx);
    const uint32_t chunk_lim = cann_crypto_rns_u32::lazy_chunk_limit_u32(q);
    uint32_t in_chunk = 0U;
    bool has_sum = false;
    AscendC::Duplicate(acc, 0, 4U * T);
    vec_barrier();
    for (uint64_t d = 0ULL; d < args.digit_cnt; ++d) {
        auto cur = ks_ip_load_digit<T>(inq, g, args, b, d, idx, ki, off);
        wide.Mac(acc, acc[T], cur, cur[T]);
        wide.Mac(acc[2U * T], acc[3U * T], cur, cur[2U * T]);
        inq.FreeTensor(cur);
        ++in_chunk;
        if (in_chunk == chunk_lim || d + 1ULL == args.digit_cnt) {
            flush_wide_chunk<T>(wide, acc, acc[T], acc[4U * T], acc[6U * T], q, mu, in_chunk, !has_sum);
            flush_wide_chunk<T>(wide, acc[2U * T], acc[3U * T], acc[5U * T], acc[6U * T], q, mu, in_chunk, !has_sum);
            has_sum = true;
            in_chunk = 0U;
            if (d + 1ULL < args.digit_cnt) {
                AscendC::Duplicate(acc, 0, 4U * T);
                vec_barrier();
            }
        }
    }
    auto y = outq.AllocTensor<int32_t>();
    AscendC::Adds(y, acc[4U * T], 0, T);
    AscendC::Adds(y[T], acc[5U * T], 0, T);
    vec_barrier();
    ks_ip_finish_output<T>(wide.Mod(), inq, outq, y, g, args, b, idx, off, q);
}

template <uint32_t T>
__aicore__ inline void run_ks_ip_general_vector(const RnsKsIpArgs& args)
{
    const uint64_t tiles = args.poly_n / T;
    const uint64_t limb_tiles = args.limb_cnt * tiles;
    if (args.batch_cnt == 0ULL || args.limb_cnt == 0ULL || tiles == 0ULL || limb_tiles == 0ULL ||
        args.digit_cnt == 0ULL) {
        return;
    }
    AscendC::TPipe pipe;
    RnsWideOps<T> wide;
    wide.Init(pipe);
    AscendC::TQue<AscendC::TPosition::VECIN, 1> inq;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> outq;
    AscendC::TBuf<AscendC::TPosition::VECCALC> accum;
    pipe.InitBuffer(inq, 1U, 3U * T * sizeof(uint32_t));
    pipe.InitBuffer(outq, 1U, 2U * T * sizeof(uint32_t));
    pipe.InitBuffer(accum, 7U * T * sizeof(uint32_t));
    auto acc = accum.Get<int32_t>();
    RnsKsIpGlobals g;
    g.Bind(args);
    const uint64_t total_tasks = args.batch_cnt * limb_tiles;
    for (uint64_t task = AscendC::GetBlockIdx(); task < total_tasks; task += AscendC::GetBlockNum()) {
        ks_ip_general_tile_step<T>(
            wide, inq, outq, acc, g, args, task / limb_tiles, (task / tiles) % args.limb_cnt, (task % tiles) * T);
    }
}

} // namespace cann_crypto_rns_vec

#endif // CANN_CRYPTO_RNS_POLY_FHE_KS_IP_HELPERS_H
