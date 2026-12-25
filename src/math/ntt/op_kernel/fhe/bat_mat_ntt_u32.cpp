/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_operator.h"

#include "bat_mat_ntt_common_u32.h"

namespace {

__aicore__ inline void pack_rhs_nz_panel(
    AscendC::GlobalTensor<uint32_t>& weights_gm, AscendC::GlobalTensor<int8_t>& packed_gm,
    AscendC::GlobalTensor<int32_t>& col_sums_gm, uint64_t limb, uint64_t n_panel, uint32_t modulus, uint64_t dim)
{
    if (modulus == 0U || dim == 0U) {
        return;
    }
    const uint64_t k_dim = dim * 4U;
    const uint64_t n_dim = dim * 4U;
    const uint64_t k_panels = k_dim / 16U;
    const uint64_t packed_base = limb * k_dim * n_dim;
    for (uint64_t n_inner = 0; n_inner < 32U; ++n_inner) {
        const uint64_t col = n_panel * 32U + n_inner;
        const uint64_t output = turbofhe_npu::ntt_byte_major ? col % dim : col / 4U;
        const uint32_t output_byte = static_cast<uint32_t>(turbofhe_npu::ntt_byte_major ? col / dim : col % 4U);
        int32_t sum = 0;
        for (uint64_t row = 0; row < k_dim; ++row) {
            const uint64_t source = row / 4U;
            const uint32_t input_byte = static_cast<uint32_t>(row % 4U);
            const uint32_t weight = weights_gm.GetValue((limb * dim + output) * dim + source);
            const uint64_t shifted = (static_cast<uint64_t>(weight) << (input_byte * 8U)) % modulus;
            const int8_t centered = litefhe_bat_ntt::ntt_byte(uint32_t(shifted), output_byte, modulus);
            if constexpr (!turbofhe_npu::ntt_signed_digits) {
                sum += static_cast<int32_t>(centered);
            }
            const uint64_t k_panel = row / 16U;
            const uint64_t k_inner = row % 16U;
            const uint64_t nz_index = packed_base + (((n_panel * k_panels + k_panel) * 16U + k_inner) * 32U) + n_inner;
            packed_gm.SetValue(nz_index, centered);
        }
        col_sums_gm.SetValue(limb * n_dim + col, sum);
    }
}

} // namespace

// Offline-only preparation of one dense transform matrix per RNS limb.
// weights are [limb,output,source]; packed output is per-limb NZ.
extern "C" __global__ __aicore__ void fhe_bat_mat_ntt_pack_rhs_nz_u32_custom(
    GM_ADDR weights, GM_ADDR moduli, GM_ADDR packed_nz, GM_ADDR col_sums, uint64_t limbs, uint64_t dim)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint64_t k_dim = dim * 4U;
    const uint64_t n_dim = dim * 4U;
    const uint64_t n_panels = n_dim / 32U;
    if (n_panels == 0U || limbs == 0U) {
        return;
    }
    AscendC::GlobalTensor<uint32_t> weights_gm, moduli_gm;
    AscendC::GlobalTensor<int8_t> packed_gm;
    AscendC::GlobalTensor<int32_t> col_sums_gm;
    weights_gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(weights), limbs * dim * dim);
    moduli_gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(moduli), limbs);
    packed_gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(packed_nz), limbs * k_dim * n_dim);
    col_sums_gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(col_sums), limbs * n_dim);

    const uint64_t total_panels = limbs * n_panels;
    for (uint64_t task = AscendC::GetBlockIdx(); task < total_panels; task += AscendC::GetBlockNum()) {
        const uint64_t limb = task / n_panels;
        const uint64_t n_panel = task % n_panels;
        pack_rhs_nz_panel(weights_gm, packed_gm, col_sums_gm, limb, n_panel, moduli_gm.GetValue(limb), dim);
    }
    writeback_gm_cache(packed_nz);
}
