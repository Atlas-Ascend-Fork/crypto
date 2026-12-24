/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "rns_common_u32.h"

namespace {

__aicore__ inline uint32_t eval_ks_ip_scalar_elem(
    AscendC::GlobalTensor<uint32_t>& x, AscendC::GlobalTensor<uint32_t>& key, uint64_t b, uint64_t l, uint64_t i,
    uint64_t ki, uint64_t digits, uint64_t limbs, uint64_t key_limbs, uint64_t n, uint32_t prime, uint64_t recip)
{
    uint32_t acc = 0U;
    for (uint64_t d = 0ULL; d < digits; ++d) {
        const uint32_t xv = x.GetValue(((b * digits + d) * limbs + l) * n + i);
        const uint32_t kv = key.GetValue((d * key_limbs + ki) * n + i);
        acc = cann_crypto_rns_u32::add_mod_u32(acc, cann_crypto_rns_u32::mul_mod_u32(xv, kv, prime, recip), prime);
    }
    return acc;
}

} // namespace

extern "C" __global__ __aicore__ void rns_poly_ks_ip_scalar_u32(
    GM_ADDR x_gm, GM_ADDR k0_gm, GM_ADDR k1_gm, GM_ADDR out_gm, GM_ADDR q_gm, GM_ADDR mu_gm, GM_ADDR orig0_gm,
    GM_ADDR orig1_gm, GM_ADDR factors_gm, uint64_t batch, uint64_t limbs, uint64_t n, uint64_t digits,
    uint64_t key_limbs, uint64_t current_limbs, uint64_t special_offset, uint64_t original_limbs, uint64_t has_affine)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint64_t limb_n = limbs * n;
    const uint64_t batch_limb_n = batch * limb_n;
    if (batch == 0ULL || limbs == 0ULL || n == 0ULL || digits == 0ULL || limb_n == 0ULL || batch_limb_n == 0ULL) {
        return;
    }
    AscendC::GlobalTensor<uint32_t> x, k0, k1, o, q, orig0, orig1, factors;
    AscendC::GlobalTensor<uint64_t> mu;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(x_gm));
    k0.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(k0_gm));
    k1.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(k1_gm));
    o.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(out_gm));
    q.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(q_gm));
    mu.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(mu_gm));
    if (has_affine != 0ULL) {
        orig0.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(orig0_gm));
        orig1.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(orig1_gm));
        factors.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(factors_gm));
    }
    const uint64_t begin = cann_crypto_rns_u32::aligned_begin(2ULL * batch_limb_n);
    const uint64_t end = cann_crypto_rns_u32::aligned_end(2ULL * batch_limb_n);
    for (uint64_t idx = begin; idx < end; ++idx) {
        const uint64_t i = idx % n;
        const uint64_t l = (idx / n) % limbs;
        const uint64_t b = (idx / limb_n) % batch;
        const uint64_t c = idx / batch_limb_n;
        const uint64_t ki = l < current_limbs ? l : (l + special_offset - current_limbs);
        const uint32_t prime = q.GetValue(l);
        const uint64_t recip = mu.GetValue(l);
        uint32_t acc =
            eval_ks_ip_scalar_elem(x, c == 0ULL ? k0 : k1, b, l, i, ki, digits, limbs, key_limbs, n, prime, recip);
        if (has_affine != 0ULL && l < current_limbs) {
            const uint32_t ov = (c == 0ULL ? orig0 : orig1).GetValue((b * original_limbs + l) * n + i);
            const uint32_t term = cann_crypto_rns_u32::mul_mod_u32(ov, factors.GetValue(l), prime, recip);
            acc = cann_crypto_rns_u32::add_mod_u32(acc, term, prime);
        }
        o.SetValue(idx, acc);
    }
    cann_crypto_rns_u32::writeback_gm_cache(out_gm);
}
