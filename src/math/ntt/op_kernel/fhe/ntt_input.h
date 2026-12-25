/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once
#include "ntt_finish.h"

namespace turbofhe_npu {
static_assert(!ntt_byte_major || ntt_signed_digits, "byte-major NTT input requires signed digits");

template <uint32_t D, uint32_t R>
__aicore__ inline void load_ntt_task_meta(
    AscendC::GlobalTensor<uint32_t>& qg, AscendC::GlobalTensor<uint32_t>& mg, AscendC::GlobalTensor<int32_t>& rg,
    AscendC::LocalTensor<int32_t> correction, uint64_t task, uint64_t m, uint64_t& limb, uint64_t& row, uint32_t& q,
    uint64_t& mu)
{
    if (m == 0U) {
        limb = 0U;
        row = 0U;
        q = 0U;
        mu = 0U;
        return;
    }
    limb = task * R / m;
    row = task * R % m;
    q = qg.GetValue(limb);
    mu = pack_barrett_mu_u32(mg.GetValue(2U * limb), mg.GetValue(2U * limb + 1U));
    if constexpr (!ntt_signed_digits) {
        for (uint32_t r = 0U; r < R; ++r) {
            AscendC::Duplicate(correction[r * D], rg.GetValue(task * R + r) * 128 + int32_t(16384 * 4 * D), D);
        }
        litefhe_u32_vec::vector_barrier();
    }
}

template <uint32_t T, uint32_t D, bool Middle, bool Rescale = false>
__aicore__ inline void load_ntt_tile(
    AscendC::TQue<AscendC::TPosition::VECIN, ntt_input_slots>& queue, AscendC::GlobalTensor<int32_t>& cube,
    AscendC::GlobalTensor<int32_t>& columns, AscendC::GlobalTensor<int32_t>& twiddle,
    AscendC::GlobalTensor<int32_t>& shoup, AscendC::GlobalTensor<int32_t>& original, uint64_t task, uint64_t m,
    uint64_t other, uint64_t cached_limb, uint64_t original_limbs = 0)
{
    if (m == 0U || other == 0U) {
        return;
    }
    constexpr uint32_t R = T / D;
    const uint64_t limb = task * R / m;
    const uint64_t row = task * R % m;
    auto tile = queue.template AllocTensor<int32_t>();
    if constexpr (ntt_byte_major) {
        static_assert(D % 8 == 0 && T % D == 0, "byte-major NTT tiles must contain aligned whole rows");
        AscendC::DataCopyParams read{uint16_t(R), uint16_t(D / 8), uint16_t(3 * D / 8), uint16_t(0)};
        for (uint32_t byte = 0; byte < 4; ++byte) {
            AscendC::DataCopy(tile[byte * T], cube[task * R * 4 * D + byte * D], read);
        }
    } else {
        AscendC::DataCopy(tile, cube[task * R * 4 * D], 4 * T);
    }
    if constexpr (!ntt_signed_digits) {
        if (!middle_hoisted || cached_limb != limb) {
            AscendC::DataCopy(tile[4 * T], columns[limb * 4 * D], 4 * D);
            if constexpr (T > 4 * D) {
                AscendC::Duplicate(tile[4 * T + 4 * D], int32_t(0), T - 4 * D);
                litefhe_u32_vec::vector_barrier();
            }
        }
    }
    if constexpr (Middle) {
        const uint64_t offset = (limb * other + row % other) * D;
        AscendC::DataCopy(tile[ntt_extra_input_slot * T], twiddle[offset], T);
        AscendC::DataCopy(tile[(ntt_extra_input_slot + 1) * T], shoup[offset], T);
    }
    if constexpr (Rescale) {
        const uint64_t offset = ((row / other * original_limbs + limb) * other + row % other) * D;
        AscendC::DataCopy(tile[ntt_extra_input_slot * T], original[offset], T);
    }
    queue.EnQue(tile);
}
} // namespace turbofhe_npu
