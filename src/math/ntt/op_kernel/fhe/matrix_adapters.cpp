/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "byte_pack.h"
#include "fhe_u32_wide_simd.h"

namespace {

template <uint32_t S, uint32_t T>
__aicore__ inline void pack_strided_convert_and_store(
    AscendC::TQue<AscendC::TPosition::VECOUT, 1>& oq, litefhe_simd::Mod<T, false, true, true>& mod,
    AscendC::GlobalTensor<int8_t>& pg, AscendC::LocalTensor<int32_t> values, AscendC::LocalTensor<int32_t> v,
    AscendC::LocalTensor<int32_t> sums, uint32_t q, uint64_t limb, uint64_t poly, uint64_t other, uint64_t source,
    uint64_t source_dim, uint64_t other_dim, uint64_t m)
{
    using namespace litefhe_u32_vec;
    auto y = oq.AllocTensor<int8_t>();
    auto coeff_sum = v[5 * T];
    auto hp = v[6 * T].ReinterpretCast<half>();
    if constexpr (turbofhe_npu::ntt_signed_digits) {
        if (q != 0U) {
            mod.Shoup(v, values, 1U, uint32_t((uint64_t(1) << 32) / q), q);
            pack_balanced_bytes<T>(y, v, q, v[T], hp, coeff_sum);
        }
    } else {
        pack_signed_bytes<T>(y, coeff_sum, values, v[T], hp);
        for (uint32_t count = T / 2; count >= S; count /= 2) {
            AscendC::Add(coeff_sum, coeff_sum, coeff_sum[count], count);
            vector_barrier();
        }
        AscendC::Add(sums, sums, coeff_sum, S);
        vector_barrier();
    }
    oq.EnQue(y);
    auto bytes = oq.DeQue<int8_t>();
    AscendC::DataCopyParams store{uint16_t(S), uint16_t(1), uint16_t(0), static_cast<uint16_t>((4 * m - S) / 32)};
    for (uint32_t b = 0; b < 4; ++b) {
        AscendC::DataCopy(
            pg[(limb * 4 * source_dim + 4 * source + b) * m + poly * other_dim + other], bytes[b * T], store);
    }
    oq.FreeTensor(bytes);
}

template <uint32_t S, uint32_t T>
__aicore__ inline void pack_strided_source_tile(
    AscendC::TQue<AscendC::TPosition::VECIN, 1>& iq, AscendC::TQue<AscendC::TPosition::VECOUT, 1>& oq,
    litefhe_simd::Mod<T, false, true, true>& mod, AscendC::GlobalTensor<int32_t>& ig, AscendC::GlobalTensor<int8_t>& pg,
    AscendC::LocalTensor<int32_t> v, AscendC::LocalTensor<int32_t> sums, uint32_t q, uint64_t limb, uint64_t poly,
    uint64_t other, uint64_t source, uint64_t source_dim, uint64_t other_dim, uint64_t transpose, uint64_t input_limbs,
    uint64_t m)
{
    auto in = iq.AllocTensor<int32_t>();
    const uint64_t width = transpose ? source_dim : other_dim;
    const uint64_t n = source_dim * other_dim;
    const uint64_t offset =
        (poly * input_limbs + limb) * n + (transpose ? other * source_dim + source : source * other_dim + other);
    AscendC::DataCopyParams cp{uint16_t(S), uint16_t(S / 8), static_cast<uint16_t>((width - S) / 8), uint16_t(0)};
    AscendC::DataCopy(in, ig[offset], cp);
    iq.EnQue(in);
    auto ready = iq.DeQue<int32_t>();
    auto values = ready;
    if (transpose) {
        AscendC::Gather(v, ready, v[8 * T].ReinterpretCast<uint32_t>(), uint32_t(0), T);
        litefhe_u32_vec::vector_barrier();
        values = v;
    }
    pack_strided_convert_and_store<S, T>(
        oq, mod, pg, values, v, sums, q, limb, poly, other, source, source_dim, other_dim, m);
    iq.FreeTensor(ready);
}

template <uint32_t S, uint32_t T>
__aicore__ inline void pack_strided_run_task(
    AscendC::TQue<AscendC::TPosition::VECIN, 1>& iq, AscendC::TQue<AscendC::TPosition::VECOUT, 1>& oq,
    AscendC::TQue<AscendC::TPosition::VECOUT, 1>& sq, litefhe_simd::Mod<T, false, true, true>& mod,
    AscendC::GlobalTensor<int32_t>& ig, AscendC::GlobalTensor<int32_t>& sg, AscendC::GlobalTensor<int8_t>& pg,
    AscendC::GlobalTensor<uint32_t>& qg, AscendC::LocalTensor<int32_t> v, uint64_t task, uint64_t total_poly,
    uint64_t tiles_per_poly, uint64_t source_dim, uint64_t other_dim, uint64_t transpose, uint64_t input_limbs,
    uint64_t m)
{
    if (total_poly == 0U || tiles_per_poly == 0U) {
        return;
    }
    const uint64_t limb = task / (total_poly * tiles_per_poly);
    const uint64_t poly = (task / tiles_per_poly) % total_poly;
    const uint64_t other = (task % tiles_per_poly) * S;
    const uint32_t q = qg.GetValue(limb);
    auto sums = sq.AllocTensor<int32_t>();
    if constexpr (!turbofhe_npu::ntt_signed_digits) {
        AscendC::Duplicate(sums, int32_t(0), S);
        litefhe_u32_vec::vector_barrier();
    }
    for (uint64_t source = 0; source < source_dim; source += S) {
        pack_strided_source_tile<S, T>(
            iq, oq, mod, ig, pg, v, sums, q, limb, poly, other, source, source_dim, other_dim, transpose, input_limbs,
            m);
    }
    if constexpr (!turbofhe_npu::ntt_signed_digits) {
        sq.EnQue(sums);
        auto ready = sq.DeQue<int32_t>();
        AscendC::DataCopy(sg[limb * m + poly * other_dim + other], ready, S);
        sq.FreeTensor(ready);
    } else {
        sq.FreeTensor(sums);
    }
}

} // namespace

extern "C" __global__ __aicore__ void ef_mat_pack_strided_u32(
    GM_ADDR input, GM_ADDR packed, GM_ADDR row_sums, GM_ADDR moduli, uint64_t total_poly, uint64_t limbs,
    uint64_t source_dim, uint64_t other_dim, uint64_t transpose, uint64_t input_limbs)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t S = 32, T = S * S;
    const uint64_t tiles_per_poly = other_dim / S;
    if (total_poly == 0U || tiles_per_poly == 0U) {
        return;
    }
    AscendC::TPipe pipe;
    AscendC::SetDeqScale(half(1.0f));
    litefhe_simd::Mod<T, false, true, true> mod;
    if constexpr (turbofhe_npu::ntt_signed_digits) {
        mod.Init(pipe);
    }
    AscendC::TQue<AscendC::TPosition::VECIN, 1> iq;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> oq, sq;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scratch;
    pipe.InitBuffer(iq, 1, T * 4);
    pipe.InitBuffer(oq, 1, 4 * T);
    pipe.InitBuffer(sq, 1, S * 4);
    pipe.InitBuffer(scratch, 9 * T * 4);
    auto v = scratch.Get<int32_t>();
    litefhe_u32_vec::transpose32_map(v[8 * T].ReinterpretCast<uint32_t>(), v[T]);
    AscendC::GlobalTensor<int32_t> ig, sg;
    AscendC::GlobalTensor<int8_t> pg;
    AscendC::GlobalTensor<uint32_t> qg;
    ig.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(input));
    sg.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(row_sums));
    pg.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(packed));
    qg.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(moduli));
    const uint64_t m = total_poly * other_dim;
    const uint64_t tasks = limbs * total_poly * tiles_per_poly;
    for (uint64_t task = AscendC::GetBlockIdx(); task < tasks; task += AscendC::GetBlockNum()) {
        pack_strided_run_task<S, T>(
            iq, oq, sq, mod, ig, sg, pg, qg, v, task, total_poly, tiles_per_poly, source_dim, other_dim, transpose,
            input_limbs, m);
    }
}
