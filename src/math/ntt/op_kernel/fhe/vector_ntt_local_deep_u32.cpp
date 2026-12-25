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

template <uint32_t C>
__aicore__ inline void local6_run_task(
    litefhe_simd::NttLocal<C, true>& ntt, AscendC::TQue<AscendC::TPosition::VECIN, 1>& inq,
    AscendC::TQue<AscendC::TPosition::VECOUT, 1>& outq, AscendC::GlobalTensor<uint32_t>& ig,
    AscendC::GlobalTensor<uint32_t>& og, AscendC::GlobalTensor<uint32_t>& pg, AscendC::GlobalTensor<uint32_t>& rg,
    AscendC::GlobalTensor<uint32_t>& sg, uint64_t task, uint64_t tiles, uint64_t limbs, uint64_t N,
    uint64_t input_limbs, uint64_t input_start, uint64_t prime_start, uint64_t inverse)
{
    if (tiles == 0U || limbs == 0U) {
        return;
    }
    const uint64_t off = (task % tiles) * C;
    const uint64_t limb = (task / tiles) % limbs;
    const uint64_t poly = task / (tiles * limbs);
    const uint64_t qi = prime_start + limb;
    const uint32_t q = pg.GetValue(qi);
    ntt.Load(rg, sg, N, qi, off);
    auto in = inq.AllocTensor<uint32_t>();
    AscendC::DataCopy(in, ig[(poly * input_limbs + input_start + limb) * N + off], C);
    inq.EnQue(in);
    auto x = inq.DeQue<int32_t>();
    auto y = outq.AllocTensor<int32_t>();
    AscendC::Adds(y, x, int32_t(0), C);
    litefhe_u32_vec::vector_barrier();
    inq.FreeTensor(x);
    if (inverse) {
        ntt.template Apply<true>(y, q);
    } else {
        ntt.template Apply<false>(y, q);
        ntt.Normalize(y, q);
    }
    ntt.Release();
    outq.EnQue(y);
    auto ready = outq.DeQue<uint32_t>();
    AscendC::DataCopy(og[(poly * limbs + limb) * N + off], ready, C);
    outq.FreeTensor(ready);
}

template <uint32_t C>
__aicore__ inline void local6(
    GM_ADDR input, GM_ADDR output, GM_ADDR primes, GM_ADDR roots, GM_ADDR shoups, uint64_t total_poly, uint64_t limbs,
    uint64_t N, uint64_t input_limbs, uint64_t input_start, uint64_t prime_start, uint64_t inverse)
{
    const uint64_t tiles = N / C;
    if (tiles == 0U || limbs == 0U) {
        return;
    }
    AscendC::TPipe pipe;
    litefhe_simd::NttLocal<C, true> ntt;
    ntt.Init(pipe);
    AscendC::TQue<AscendC::TPosition::VECIN, 1> inq;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> outq;
    pipe.InitBuffer(inq, 1, C * 4U);
    pipe.InitBuffer(outq, 1, C * 4U);
    AscendC::GlobalTensor<uint32_t> ig, og, pg, rg, sg;
    ig.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(input), total_poly * input_limbs * N);
    og.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(output), total_poly * limbs * N);
    pg.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(primes), prime_start + limbs);
    rg.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(roots), (prime_start + limbs) * N);
    sg.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(shoups), (prime_start + limbs) * N);
    for (uint64_t task = AscendC::GetBlockIdx(); task < total_poly * limbs * tiles; task += AscendC::GetBlockNum()) {
        local6_run_task<C>(
            ntt, inq, outq, ig, og, pg, rg, sg, task, tiles, limbs, N, input_limbs, input_start, prime_start, inverse);
    }
}

} // namespace

extern "C" __global__ __aicore__ void fhe_ntt_local6_vector_u32_custom(
    GM_ADDR input, GM_ADDR output, GM_ADDR primes, GM_ADDR roots, GM_ADDR shoups, uint64_t polys, uint64_t limbs,
    uint64_t N, uint64_t input_limbs, uint64_t input_start, uint64_t prime_start, uint64_t inverse)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (N >= 1024U && N % 1024U == 0U) {
        local6<1024>(
            input, output, primes, roots, shoups, polys, limbs, N, input_limbs, input_start, prime_start, inverse);
    } else {
        local6<256>(
            input, output, primes, roots, shoups, polys, limbs, N, input_limbs, input_start, prime_start, inverse);
    }
}
