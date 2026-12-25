/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "common_u32.h"

namespace {

__aicore__ inline uint32_t mat_bitrev(uint32_t x, uint32_t bits)
{
    uint32_t y = 0U;
    for (uint32_t b = 0U; b < bits; ++b) {
        y = (y << 1U) | (x & 1U);
        x >>= 1U;
    }
    return y;
}

__aicore__ inline uint32_t mat_root(
    AscendC::GlobalTensor<uint32_t>& roots, uint64_t limb, uint32_t exponent, uint32_t q, bool inverse)
{
    if (q == 0U) {
        return 0U;
    }
    exponent &= 131071U;
    const bool negative = exponent >= 65536U;
    exponent &= 65535U;
    uint32_t value = 1U;
    if (exponent != 0U) {
        value = roots.GetValue(limb * 65536U + mat_bitrev(exponent, 16U));
        if (inverse) {
            value = uint32_t(uint64_t(value) * 2U % q);
        }
    }
    return negative ? q - value : value;
}

__aicore__ inline void prepare_roots_row(
    AscendC::GlobalTensor<uint32_t>& rg, AscendC::GlobalTensor<uint32_t>& a, AscendC::GlobalTensor<uint32_t>& b,
    AscendC::GlobalTensor<uint32_t>& t, AscendC::GlobalTensor<uint32_t>& s, uint64_t task, uint64_t limb, uint32_t i,
    uint32_t q, uint64_t inverse)
{
    constexpr uint32_t bits = 8U, T = 256U;
    if (q == 0U) {
        return;
    }
    const uint32_t rev_i = mat_bitrev(i, bits);
    uint32_t inv_dim = 1U;
    if (inverse) {
        for (uint32_t k = 0U; k < bits; ++k) {
            inv_dim = (inv_dim + ((inv_dim & 1U) ? uint64_t(q) : 0U)) / 2U;
        }
    }
    for (uint32_t j = 0U; j < T; ++j) {
        const uint64_t offset = task * T + j;
        const uint32_t rev_j = mat_bitrev(j, bits);
        uint32_t w1 = 0U, w3 = 0U, tw = 0U;
        if (!inverse) {
            w1 = mat_root(rg, limb, T * (2U * rev_i + 1U) * j, q, false);
            w3 = mat_root(rg, limb, 2U * T * rev_i * j, q, false);
            tw = mat_root(rg, limb, (2U * rev_j + 1U) * i, q, false);
        } else {
            w1 = mat_root(rg, limb, 2U * T * rev_j * i, q, true);
            w3 = uint32_t(uint64_t(mat_root(rg, limb, T * i * (2U * rev_j + 1U), q, true)) * inv_dim % q);
            tw = uint32_t(uint64_t(mat_root(rg, limb, (2U * rev_i + 1U) * j, q, true)) * inv_dim % q);
        }
        a.SetValue(offset, w1);
        b.SetValue(offset, w3);
        t.SetValue(offset, tw);
        s.SetValue(offset, uint32_t((uint64_t(tw) << 32) / q));
    }
}

} // namespace

extern "C" __global__ __aicore__ void fhe_mat_prepare_roots_u32_custom(
    GM_ADDR roots, GM_ADDR primes, GM_ADDR weights1, GM_ADDR weights3, GM_ADDR twiddle, GM_ADDR twiddle_shoup,
    uint64_t limbs, uint64_t inverse)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::GlobalTensor<uint32_t> rg, qg, a, b, t, s;
    rg.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(roots));
    qg.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(primes));
    a.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(weights1));
    b.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(weights3));
    t.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(twiddle));
    s.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(twiddle_shoup));
    constexpr uint32_t T = 256U;
    for (uint64_t task = AscendC::GetBlockIdx(); task < limbs * T; task += AscendC::GetBlockNum()) {
        const uint64_t limb = task / T;
        prepare_roots_row(rg, a, b, t, s, task, limb, task % T, qg.GetValue(limb), inverse);
    }
    writeback_gm_cache(weights1);
}
