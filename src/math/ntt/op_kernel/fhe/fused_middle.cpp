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
#include "common_u32.h"
#include "fhe_u32_wide_simd.h"
#include "ntt_input.h"

namespace {

template <uint32_t D, uint32_t R, uint32_t T>
__aicore__ inline void middle_pack_store_tile(
    AscendC::LocalTensor<int32_t> p, AscendC::LocalTensor<int32_t> y,
    AscendC::TQue<AscendC::TPosition::VECOUT, 1>& bytes_queue, AscendC::TQue<AscendC::TPosition::VECOUT, 1>& sums_queue,
    AscendC::GlobalTensor<int8_t>& packed_gm, AscendC::GlobalTensor<int32_t>& partial, uint32_t q, uint64_t limb,
    uint64_t row, uint64_t m, uint64_t task)
{
    using namespace litefhe_u32_vec;
    auto coefficient_sum = p[4 * T];
    auto bytes = bytes_queue.AllocTensor<int8_t>();
    if constexpr (turbofhe_npu::ntt_signed_digits) {
        pack_balanced_bytes<T>(bytes, y, q, p, p[5 * T].ReinterpretCast<half>(), coefficient_sum);
    } else {
        pack_signed_bytes<T>(bytes, coefficient_sum, y, p, p[5 * T].ReinterpretCast<half>());
    }
    auto sums = sums_queue.AllocTensor<int32_t>();
    if constexpr (!turbofhe_npu::ntt_signed_digits) {
        for (uint32_t group = 0; group < R / 4; ++group) {
            AscendC::Add(
                coefficient_sum[group * 4 * D], coefficient_sum[group * 4 * D], coefficient_sum[(group * 4 + 2) * D],
                2 * D);
        }
        vector_barrier();
        for (uint32_t group = 0; group < R / 4; ++group) {
            AscendC::Add(sums[group * D], coefficient_sum[group * 4 * D], coefficient_sum[(group * 4 + 1) * D], D);
        }
        vector_barrier();
    }
    bytes_queue.EnQue(bytes);
    auto ready_bytes = bytes_queue.DeQue<int8_t>();
    AscendC::DataCopyParams store{uint16_t(R), uint16_t(D / 32), uint16_t(0), static_cast<uint16_t>((4 * m - D) / 32)};
    for (uint32_t byte = 0; byte < 4; ++byte) {
        const uint64_t offset = (limb * 4 * D + (row % D) * 4 + byte) * m + (row / D) * D;
        AscendC::DataCopy(packed_gm[offset], ready_bytes[byte * T], store);
    }
    bytes_queue.FreeTensor(ready_bytes);
    if constexpr (!turbofhe_npu::ntt_signed_digits) {
        sums_queue.EnQue(sums);
        auto ready_sums = sums_queue.DeQue<int32_t>();
        AscendC::DataCopy(partial[task * (R / 4) * D], ready_sums, (R / 4) * D);
        sums_queue.FreeTensor(ready_sums);
    } else {
        sums_queue.FreeTensor(sums);
    }
}

template <uint32_t D, uint32_t R, uint32_t T>
__aicore__ inline void middle_pack_run_task(
    AscendC::TQue<AscendC::TPosition::VECIN, turbofhe_npu::ntt_input_slots>& iq,
    AscendC::TQue<AscendC::TPosition::VECOUT, 1>& bytes_queue, AscendC::TQue<AscendC::TPosition::VECOUT, 1>& sums_queue,
    AscendC::LocalTensor<int32_t> p, AscendC::GlobalTensor<int32_t>& cg, AscendC::GlobalTensor<int32_t>& rg,
    AscendC::GlobalTensor<int32_t>& sg, AscendC::GlobalTensor<int32_t>& tg, AscendC::GlobalTensor<int32_t>& wg,
    AscendC::GlobalTensor<int8_t>& packed_gm, AscendC::GlobalTensor<int32_t>& partial,
    AscendC::GlobalTensor<uint32_t>& qg, AscendC::GlobalTensor<uint32_t>& mg, uint64_t task, uint64_t m, uint64_t other,
    uint64_t& cached_limb)
{
    auto offsets = p[turbofhe_npu::ntt_offset_map_slot * T].ReinterpretCast<uint32_t>();
    auto col_offsets = p[turbofhe_npu::ntt_column_map_slot * T].ReinterpretCast<uint32_t>();
    auto correction = p[turbofhe_npu::ntt_correction_slot * T];
    auto invariants = p[turbofhe_npu::ntt_invariant_slot * T];
    uint64_t limb = 0U, row = 0U, mu = 0U;
    uint32_t q = 0U;
    turbofhe_npu::load_ntt_task_meta<D, R>(qg, mg, rg, correction, task, m, limb, row, q, mu);
    turbofhe_npu::load_ntt_tile<T, D, true, false>(iq, cg, sg, tg, wg, cg, task, m, other, cached_limb);
    auto ready = iq.DeQue<int32_t>();
    if constexpr (turbofhe_npu::middle_hoisted && !turbofhe_npu::ntt_signed_digits) {
        if (cached_limb != limb) {
            turbofhe_npu::prepare_middle_columns<T>(p, ready[4 * T], col_offsets, invariants);
            cached_limb = limb;
        }
    }
    auto y = p[turbofhe_npu::ntt_total_scratch_vectors * T];
    turbofhe_npu::finish_ntt<T, true>(
        p, ready, ready[turbofhe_npu::ntt_columns_slot * T], offsets, col_offsets, correction, invariants, y,
        ready[turbofhe_npu::ntt_extra_input_slot * T], ready[(turbofhe_npu::ntt_extra_input_slot + 1) * T], q, mu);
    iq.FreeTensor(ready);
    middle_pack_store_tile<D, R, T>(p, y, bytes_queue, sums_queue, packed_gm, partial, q, limb, row, m, task);
}

} // namespace

extern "C" __global__ __aicore__ void ef_mat_middle_pack_u32(
    GM_ADDR cube, GM_ADDR row_sums, GM_ADDR col_sums, GM_ADDR twiddle, GM_ADDR twiddle_shoup, GM_ADDR moduli,
    GM_ADDR ratio, GM_ADDR packed, GM_ADDR partial_sums, uint64_t total_poly, uint64_t limbs, uint64_t other)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t D = 256, R = turbofhe_npu::ntt_tile_rows, T = R * D;
    const uint64_t m = total_poly * other;
    if (m == 0U || other == 0U) {
        return;
    }
    AscendC::TPipe pipe;
    AscendC::SetDeqScale(half(1.0f));
    AscendC::TQue<AscendC::TPosition::VECIN, turbofhe_npu::ntt_input_slots> iq;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> bytes_queue, sums_queue;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scratch;
    pipe.InitBuffer(iq, turbofhe_npu::ntt_input_slots, turbofhe_npu::ntt_middle_input_vectors * T * 4);
    pipe.InitBuffer(scratch, (turbofhe_npu::ntt_total_scratch_vectors + 1) * T * 4);
    pipe.InitBuffer(bytes_queue, 1, 4 * T);
    pipe.InitBuffer(sums_queue, 1, (R / 4) * D * 4);
    auto p = scratch.Get<int32_t>();
    litefhe_u32_vec::cube_column_maps<T>(
        p[turbofhe_npu::ntt_offset_map_slot * T].ReinterpretCast<uint32_t>(),
        p[turbofhe_npu::ntt_column_map_slot * T].ReinterpretCast<uint32_t>());
    AscendC::GlobalTensor<int32_t> cg, rg, sg, tg, wg, partial;
    AscendC::GlobalTensor<int8_t> packed_gm;
    AscendC::GlobalTensor<uint32_t> qg, mg;
    cg.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(cube));
    rg.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(row_sums));
    sg.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(col_sums));
    tg.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(twiddle));
    wg.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(twiddle_shoup));
    packed_gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(packed));
    partial.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(partial_sums));
    qg.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(moduli));
    mg.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(ratio));
    uint64_t cached_limb = ~uint64_t(0);
    for (uint64_t task = AscendC::GetBlockIdx(); task < limbs * m / R; task += AscendC::GetBlockNum()) {
        middle_pack_run_task<D, R, T>(
            iq, bytes_queue, sums_queue, p, cg, rg, sg, tg, wg, packed_gm, partial, qg, mg, task, m, other,
            cached_limb);
    }
}
