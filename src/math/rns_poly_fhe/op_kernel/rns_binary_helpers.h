/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_RNS_POLY_FHE_BINARY_HELPERS_H
#define CANN_CRYPTO_RNS_POLY_FHE_BINARY_HELPERS_H

#include "rns_common_u32.h"
#include "rns_wide_ops.h"

namespace cann_crypto_rns_vec {

struct RnsBinaryGlobals {
    AscendC::GlobalTensor<int32_t> a;
    AscendC::GlobalTensor<int32_t> b;
    AscendC::GlobalTensor<int32_t> out;
    AscendC::GlobalTensor<uint32_t> q;
    AscendC::GlobalTensor<uint64_t> mu;

    __aicore__ inline void Bind(GM_ADDR aa, GM_ADDR bb, GM_ADDR oo, GM_ADDR qq, GM_ADDR mm)
    {
        a.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(aa));
        b.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(bb));
        out.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(oo));
        q.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(qq));
        mu.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(mm));
    }
};

struct RnsCtOutputGlobals {
    AscendC::GlobalTensor<int32_t> o0;
    AscendC::GlobalTensor<int32_t> o1;
    AscendC::GlobalTensor<int32_t> o2;
    AscendC::GlobalTensor<uint32_t> q;
    AscendC::GlobalTensor<uint64_t> mu;

    __aicore__ inline void Bind(GM_ADDR o0_gm, GM_ADDR o1_gm, GM_ADDR o2_gm, GM_ADDR q_gm, GM_ADDR mu_gm)
    {
        o0.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(o0_gm));
        o1.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(o1_gm));
        o2.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(o2_gm));
        q.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(q_gm));
        mu.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(mu_gm));
    }
};

template <uint32_t T>
__aicore__ inline void store_ct_triple(
    AscendC::TQue<AscendC::TPosition::VECOUT, 1>& outq, AscendC::LocalTensor<int32_t> y, RnsCtOutputGlobals& out,
    uint64_t pos)
{
    outq.EnQue(y);
    auto ready = outq.DeQue<int32_t>();
    AscendC::DataCopy(out.o0[pos], ready, T);
    AscendC::DataCopy(out.o1[pos], ready[T], T);
    AscendC::DataCopy(out.o2[pos], ready[2U * T], T);
    outq.FreeTensor(ready);
}

template <uint32_t T, uint64_t OP>
__aicore__ inline void eval_binary_tile(
    RnsModOps<T>& mod, RnsWideOps<T>& wide, AscendC::LocalTensor<int32_t> x, AscendC::LocalTensor<int32_t> y,
    AscendC::LocalTensor<int32_t> lo, AscendC::LocalTensor<int32_t> hi, uint32_t p, uint64_t m, uint32_t b_scalar,
    uint64_t b_n)
{
    if constexpr (OP == 0ULL) {
        mod.Add(y, x, x[T], p);
    } else if constexpr (OP == 1ULL) {
        mod.Sub(y, x, x[T], p);
    } else if (b_n == 1ULL) {
        uint32_t ws = cann_crypto_rns_u32::shoup_from_const_u32(b_scalar, p);
        mod.Shoup(y, x, b_scalar, ws, p);
    } else {
        wide.Product(lo, hi, x, x[T]);
        wide.ReduceSingleProduct(y, lo, hi, p, m);
    }
}

template <uint32_t T, uint64_t OP>
__aicore__ inline void binary_tile_step(
    RnsModOps<T>& mod, RnsWideOps<T>& wide, AscendC::TQue<AscendC::TPosition::VECIN, 1>& inq,
    AscendC::TQue<AscendC::TPosition::VECOUT, 1>& outq, AscendC::LocalTensor<int32_t> lo,
    AscendC::LocalTensor<int32_t> hi, RnsBinaryGlobals& g, uint64_t a_pos, uint64_t b_row, uint64_t off, uint64_t n,
    uint64_t b_n, uint64_t limb, uint64_t out_pos)
{
    auto in = inq.AllocTensor<int32_t>();
    AscendC::DataCopy(in, g.a[a_pos], T);
    if (b_n != 1ULL) {
        AscendC::DataCopy(in[T], g.b[b_row * n + off], T);
    }
    inq.EnQue(in);
    auto x = inq.DeQue<int32_t>();
    auto y = outq.AllocTensor<int32_t>();
    const uint32_t p = g.q.GetValue(limb);
    const uint32_t b_scalar = b_n == 1ULL ? static_cast<uint32_t>(g.b.GetValue(b_row)) : 0U;
    if (b_n == 1ULL && OP != 2ULL) {
        AscendC::Duplicate(x[T], static_cast<int32_t>(b_scalar), T);
        vec_barrier();
    }
    eval_binary_tile<T, OP>(mod, wide, x, y, lo, hi, p, g.mu.GetValue(limb), b_scalar, b_n);
    inq.FreeTensor(x);
    outq.EnQue(y);
    auto ready = outq.DeQue<int32_t>();
    AscendC::DataCopy(g.out[out_pos], ready, T);
    outq.FreeTensor(ready);
}

template <uint32_t T, uint64_t OP>
__aicore__ inline void run_binary_vector(
    GM_ADDR aa, GM_ADDR bb, GM_ADDR oo, GM_ADDR qq, GM_ADDR mm, uint64_t batch, uint64_t limbs, uint64_t n,
    uint64_t a_batch, uint64_t b_batch, uint64_t b_n)
{
    const uint64_t tiles = n / T;
    const uint64_t limb_tiles = limbs * tiles;
    if (batch == 0ULL || limbs == 0ULL || tiles == 0ULL || limb_tiles == 0ULL) {
        return;
    }
    AscendC::TPipe pipe;
    RnsModOps<T> mod;
    RnsWideOps<T> wide;
    if constexpr (OP == 2ULL) {
        if (b_n != 1ULL) {
            wide.Init(pipe);
        } else {
            mod.Init(pipe);
        }
    } else {
        mod.Init(pipe);
    }
    AscendC::TQue<AscendC::TPosition::VECIN, 1> inq;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> outq;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scratch;
    pipe.InitBuffer(inq, 1U, 2U * T * sizeof(uint32_t));
    pipe.InitBuffer(outq, 1U, T * sizeof(uint32_t));
    pipe.InitBuffer(scratch, 2U * T * sizeof(uint32_t));
    auto lo = scratch.Get<int32_t>();
    RnsBinaryGlobals g;
    g.Bind(aa, bb, oo, qq, mm);
    const uint64_t total_tasks = batch * limb_tiles;
    for (uint64_t task = AscendC::GetBlockIdx(); task < total_tasks; task += AscendC::GetBlockNum()) {
        const uint64_t off = (task % tiles) * T;
        const uint64_t l = (task / tiles) % limbs;
        const uint64_t k = task / limb_tiles;
        const uint64_t a_row = (a_batch == 1ULL ? 0ULL : k) * limbs + l;
        const uint64_t b_row = (b_batch == 1ULL ? 0ULL : k) * limbs + l;
        binary_tile_step<T, OP>(mod, wide, inq, outq, lo, lo[T], g, a_row * n + off, b_row, off, n, b_n, l, task * T);
    }
}

template <uint32_t T>
__aicore__ inline void ct_mul_tile_step(
    RnsWideOps<T>& wide, AscendC::TQue<AscendC::TPosition::VECIN, 1>& inq,
    AscendC::TQue<AscendC::TPosition::VECOUT, 1>& outq, AscendC::LocalTensor<int32_t> lo,
    AscendC::LocalTensor<int32_t> hi, AscendC::GlobalTensor<int32_t>& a0, AscendC::GlobalTensor<int32_t>& a1,
    AscendC::GlobalTensor<int32_t>& b0, AscendC::GlobalTensor<int32_t>& b1, RnsCtOutputGlobals& out, uint64_t l,
    uint64_t pos)
{
    auto in = inq.AllocTensor<int32_t>();
    AscendC::DataCopy(in, a0[pos], T);
    AscendC::DataCopy(in[T], a1[pos], T);
    AscendC::DataCopy(in[2U * T], b0[pos], T);
    AscendC::DataCopy(in[3U * T], b1[pos], T);
    inq.EnQue(in);
    auto x = inq.DeQue<int32_t>();
    auto y = outq.AllocTensor<int32_t>();
    const uint32_t p = out.q.GetValue(l);
    const uint64_t m = out.mu.GetValue(l);
    wide.Product(lo, hi, x, x[2U * T]);
    wide.ReduceSingleProduct(y, lo, hi, p, m);
    wide.Product(lo, hi, x, x[3U * T]);
    wide.Mac(lo, hi, x[T], x[2U * T]);
    wide.ReduceSum(y[T], lo, hi, p, m, 2U);
    wide.Product(lo, hi, x[T], x[3U * T]);
    wide.ReduceSingleProduct(y[2U * T], lo, hi, p, m);
    inq.FreeTensor(x);
    store_ct_triple<T>(outq, y, out, pos);
}

template <uint32_t T>
__aicore__ inline void ct_square_tile_step(
    RnsWideOps<T>& wide, AscendC::TQue<AscendC::TPosition::VECIN, 1>& inq,
    AscendC::TQue<AscendC::TPosition::VECOUT, 1>& outq, AscendC::LocalTensor<int32_t> lo,
    AscendC::LocalTensor<int32_t> hi, AscendC::GlobalTensor<int32_t>& a0, AscendC::GlobalTensor<int32_t>& a1,
    RnsCtOutputGlobals& out, uint64_t l, uint64_t pos)
{
    auto in = inq.AllocTensor<int32_t>();
    AscendC::DataCopy(in, a0[pos], T);
    AscendC::DataCopy(in[T], a1[pos], T);
    inq.EnQue(in);
    auto x = inq.DeQue<int32_t>();
    auto y = outq.AllocTensor<int32_t>();
    const uint32_t p = out.q.GetValue(l);
    const uint64_t m = out.mu.GetValue(l);
    wide.Product(lo, hi, x, x);
    wide.ReduceSingleProduct(y, lo, hi, p, m);
    wide.Product(lo, hi, x, x[T]);
    wide.ReduceSingleProduct(y[T], lo, hi, p, m);
    wide.Add(y[T], y[T], y[T], p);
    wide.Product(lo, hi, x[T], x[T]);
    wide.ReduceSingleProduct(y[2U * T], lo, hi, p, m);
    inq.FreeTensor(x);
    store_ct_triple<T>(outq, y, out, pos);
}

template <uint32_t T, bool IsSquare>
__aicore__ inline void run_ct_vector_loop(
    GM_ADDR a0_gm, GM_ADDR a1_gm, GM_ADDR b0_gm, GM_ADDR b1_gm, GM_ADDR o0_gm, GM_ADDR o1_gm, GM_ADDR o2_gm,
    GM_ADDR q_gm, GM_ADDR mu_gm, uint64_t batch, uint64_t limbs, uint64_t n)
{
    const uint64_t tiles = n / T;
    if (batch == 0ULL || limbs == 0ULL || tiles == 0ULL) {
        return;
    }
    AscendC::TPipe pipe;
    RnsWideOps<T> wide;
    wide.Init(pipe);
    AscendC::TQue<AscendC::TPosition::VECIN, 1> inq;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> outq;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scratch;
    pipe.InitBuffer(inq, 1U, (IsSquare ? 2U : 4U) * T * sizeof(uint32_t));
    pipe.InitBuffer(outq, 1U, 3U * T * sizeof(uint32_t));
    pipe.InitBuffer(scratch, 2U * T * sizeof(uint32_t));
    auto lo = scratch.Get<int32_t>();
    AscendC::GlobalTensor<int32_t> a0, a1, b0, b1;
    a0.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(a0_gm));
    a1.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(a1_gm));
    if constexpr (!IsSquare) {
        b0.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(b0_gm));
        b1.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(b1_gm));
    }
    RnsCtOutputGlobals out;
    out.Bind(o0_gm, o1_gm, o2_gm, q_gm, mu_gm);
    const uint64_t total_tasks = batch * limbs * tiles;
    for (uint64_t task = AscendC::GetBlockIdx(); task < total_tasks; task += AscendC::GetBlockNum()) {
        const uint64_t l = (task / tiles) % limbs;
        if constexpr (IsSquare) {
            ct_square_tile_step<T>(wide, inq, outq, lo, lo[T], a0, a1, out, l, task * T);
        } else {
            ct_mul_tile_step<T>(wide, inq, outq, lo, lo[T], a0, a1, b0, b1, out, l, task * T);
        }
    }
}

template <uint32_t T>
__aicore__ inline void run_ct_mul_vector(
    GM_ADDR a0_gm, GM_ADDR a1_gm, GM_ADDR b0_gm, GM_ADDR b1_gm, GM_ADDR o0_gm, GM_ADDR o1_gm, GM_ADDR o2_gm,
    GM_ADDR q_gm, GM_ADDR mu_gm, uint64_t batch, uint64_t limbs, uint64_t n)
{
    run_ct_vector_loop<T, false>(a0_gm, a1_gm, b0_gm, b1_gm, o0_gm, o1_gm, o2_gm, q_gm, mu_gm, batch, limbs, n);
}

template <uint32_t T>
__aicore__ inline void run_ct_square_vector(
    GM_ADDR a0_gm, GM_ADDR a1_gm, GM_ADDR o0_gm, GM_ADDR o1_gm, GM_ADDR o2_gm, GM_ADDR q_gm, GM_ADDR mu_gm,
    uint64_t batch, uint64_t limbs, uint64_t n)
{
    run_ct_vector_loop<T, true>(a0_gm, a1_gm, a0_gm, a1_gm, o0_gm, o1_gm, o2_gm, q_gm, mu_gm, batch, limbs, n);
}

} // namespace cann_crypto_rns_vec

#endif // CANN_CRYPTO_RNS_POLY_FHE_BINARY_HELPERS_H
