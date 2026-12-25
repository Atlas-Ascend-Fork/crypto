/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "fhe_u32_ntt256_simd.h"

namespace {

template <uint32_t T>
__aicore__ inline void run_butterfly_pair(
    litefhe_simd::Mod<8 * T, true, true, true>& mod, AscendC::LocalTensor<int32_t> x, AscendC::LocalTensor<int32_t> tmp,
    uint32_t a, uint32_t b, uint32_t len, uint32_t w, uint32_t ws, uint32_t q, bool inverse, bool canonical31)
{
    if (q < 0x80000000U) {
        mod.SetLength(len);
        if (inverse) {
            mod.Inverse(x[a], x[b], tmp, w, ws, q, canonical31);
        } else {
            mod.Forward(x[a], x[b], tmp, w, ws, q, canonical31);
        }
        return;
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    auto u = x.ReinterpretCast<uint32_t>();
    for (uint32_t j = 0; j < len; ++j) {
        uint32_t av = u.GetValue(a + j);
        uint32_t bv = u.GetValue(b + j);
        if (inverse) {
            butt_intt_scalar(av, bv, w, ws, q);
        } else {
            butt_ntt_scalar(av, bv, w, ws, q);
        }
        u.SetValue(a + j, av);
        u.SetValue(b + j, bv);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

template <uint32_t T>
__aicore__ inline void normalize_inverse_chunks(
    litefhe_simd::Mod<8 * T, true, true, true>& mod, AscendC::LocalTensor<int32_t> x, AscendC::LocalTensor<int32_t> tmp,
    uint32_t chunks, uint32_t q)
{
    if (q < 0x80000000U) {
        AscendC::Duplicate(tmp, int32_t(0), T);
        litefhe_u32_vec::vector_barrier();
        mod.SetLength(T);
        for (uint32_t k = 0; k < chunks; ++k) {
            mod.Add(x[k * T], x[k * T], tmp, q);
        }
        return;
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    auto u = x.ReinterpretCast<uint32_t>();
    for (uint32_t j = 0; j < chunks * T; ++j) {
        uint32_t v = u.GetValue(j);
        if (v >= q) {
            v -= q;
        }
        u.SetValue(j, v);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

template <uint32_t T>
__aicore__ inline void compute_stages_tile(
    litefhe_simd::Mod<8 * T, true, true, true>& mod, AscendC::LocalTensor<int32_t> x, AscendC::LocalTensor<int32_t> tmp,
    AscendC::GlobalTensor<uint32_t>& rg, AscendC::GlobalTensor<uint32_t>& sg, uint64_t N, uint64_t qi, uint64_t m,
    uint64_t group, uint64_t groups, uint64_t stages, uint32_t chunks, uint32_t q, bool inverse, bool canonical31)
{
    for (uint32_t s = 0; s < stages; ++s) {
        const uint32_t stride = inverse ? (1U << s) : (chunks >> (s + 1U));
        const uint32_t count = chunks / (2U * stride);
        const uint64_t stage_m = inverse ? (m >> s) : (m << s);
        for (uint32_t g = 0; g < count; ++g) {
            const uint64_t ri = qi * N + stage_m + group * count + g;
            const uint32_t a = 2U * g * stride * T;
            run_butterfly_pair<T>(
                mod, x, tmp, a, a + stride * T, stride * T, rg.GetValue(ri), sg.GetValue(ri), q, inverse, canonical31);
        }
    }
    if (inverse && groups == 1U) {
        normalize_inverse_chunks<T>(mod, x, tmp, chunks, q);
    }
}

template <uint32_t T>
__aicore__ inline void ntt_stages_run_task(
    AscendC::TQue<AscendC::TPosition::VECIN, 1>& inq, AscendC::TQue<AscendC::TPosition::VECOUT, 1>& outq,
    litefhe_simd::Mod<8 * T, true, true, true>& mod, AscendC::LocalTensor<int32_t> tmp,
    AscendC::GlobalTensor<uint32_t>& dg, AscendC::GlobalTensor<uint32_t>& pg, AscendC::GlobalTensor<uint32_t>& rg,
    AscendC::GlobalTensor<uint32_t>& sg, uint64_t task, uint64_t tiles, uint64_t groups, uint64_t limbs, uint64_t N,
    uint64_t prime_start, uint64_t m, uint64_t span, uint64_t stages, uint32_t chunks, bool inverse, bool canonical31)
{
    if (tiles == 0U || groups == 0U || limbs == 0U) {
        return;
    }
    const uint64_t off = (task % tiles) * T;
    const uint64_t group = (task / tiles) % groups;
    const uint64_t pl = task / (tiles * groups);
    const uint64_t qi = prime_start + (pl % limbs);
    const uint64_t base = pl * N + group * chunks * span + off;
    auto in = inq.AllocTensor<uint32_t>();
    for (uint32_t k = 0; k < chunks; ++k) {
        AscendC::DataCopy(in[k * T], dg[base + k * span], T);
    }
    inq.EnQue(in);
    auto loaded = inq.DeQue<int32_t>();
    auto x = outq.AllocTensor<int32_t>();
    AscendC::Adds(x, loaded, int32_t(0), chunks * T);
    litefhe_u32_vec::vector_barrier();
    inq.FreeTensor(loaded);
    compute_stages_tile<T>(
        mod, x, tmp, rg, sg, N, qi, m, group, groups, stages, chunks, pg.GetValue(qi), inverse, canonical31);
    outq.EnQue(x);
    auto ready = outq.DeQue<uint32_t>();
    for (uint32_t k = 0; k < chunks; ++k) {
        AscendC::DataCopy(dg[base + k * span], ready[k * T], T);
    }
    outq.FreeTensor(ready);
}

template <uint32_t T>
__aicore__ inline void ntt_stages(
    GM_ADDR data, GM_ADDR primes, GM_ADDR roots, GM_ADDR shoups, uint64_t total_poly, uint64_t limbs, uint64_t N,
    uint64_t prime_start, uint64_t m, uint64_t t, uint64_t stages, uint64_t mode)
{
    const bool inverse = (mode & 1U) != 0U;
    const uint32_t chunks = 1U << stages;
    const uint64_t groups = inverse ? (m >> (stages - 1U)) : m;
    const uint64_t span = inverse ? t : (t >> (stages - 1U));
    const uint64_t tiles = span / T;
    if (tiles == 0U || groups == 0U || limbs == 0U) {
        return;
    }
    AscendC::TPipe pipe;
    litefhe_simd::Mod<8 * T, true, true, true> mod;
    mod.Init(pipe, chunks / 2U * T);
    AscendC::TQue<AscendC::TPosition::VECIN, 1> inq;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> outq;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scratch;
    pipe.InitBuffer(inq, 1, chunks * T * 4U);
    pipe.InitBuffer(outq, 1, chunks * T * 4U);
    pipe.InitBuffer(scratch, chunks / 2U * T * 4U);
    auto tmp = scratch.Get<int32_t>();
    AscendC::GlobalTensor<uint32_t> dg, pg, rg, sg;
    const uint64_t pc = prime_start + limbs;
    dg.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(data), total_poly * limbs * N);
    pg.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(primes), pc);
    rg.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(roots), pc * N);
    sg.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(shoups), pc * N);
    const uint64_t tasks = total_poly * limbs * groups * tiles;
    for (uint64_t task = AscendC::GetBlockIdx(); task < tasks; task += AscendC::GetBlockNum()) {
        ntt_stages_run_task<T>(
            inq, outq, mod, tmp, dg, pg, rg, sg, task, tiles, groups, limbs, N, prime_start, m, span, stages, chunks,
            inverse, mode < 2U);
    }
}

} // namespace

extern "C" __global__ __aicore__ void fhe_ntt_stages_vector_u32_custom(
    GM_ADDR data, GM_ADDR primes, GM_ADDR roots, GM_ADDR shoups, uint64_t total_poly, uint64_t limbs, uint64_t N,
    uint64_t prime_start, uint64_t m, uint64_t t, uint64_t stages, uint64_t mode, uint64_t curr, uint64_t L,
    uint64_t beta, uint64_t alpha, uint64_t size_p)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    (void)curr;
    (void)L;
    (void)beta;
    (void)alpha;
    (void)size_p;
    const uint64_t span = (mode & 1U) ? t : (t >> (stages - 1U));
    if (span >= 4096U && stages == 1U) {
        ntt_stages<4096>(data, primes, roots, shoups, total_poly, limbs, N, prime_start, m, t, stages, mode);
    } else if (span >= 2048U && stages <= 2U) {
        ntt_stages<2048>(data, primes, roots, shoups, total_poly, limbs, N, prime_start, m, t, stages, mode);
    } else if (span >= 1024U && stages <= 3U) {
        ntt_stages<1024>(data, primes, roots, shoups, total_poly, limbs, N, prime_start, m, t, stages, mode);
    } else if (span >= 512U) {
        ntt_stages<512>(data, primes, roots, shoups, total_poly, limbs, N, prime_start, m, t, stages, mode);
    } else if (span >= 256U) {
        ntt_stages<256>(data, primes, roots, shoups, total_poly, limbs, N, prime_start, m, t, stages, mode);
    } else {
        ntt_stages<64>(data, primes, roots, shoups, total_poly, limbs, N, prime_start, m, t, stages, mode);
    }
}
