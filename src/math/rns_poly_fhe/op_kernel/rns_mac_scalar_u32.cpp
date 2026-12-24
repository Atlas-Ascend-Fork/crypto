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

extern "C" __global__ __aicore__ void rns_poly_mac_scalar_u32(
    GM_ADDR x_gm, GM_ADDR p_gm, GM_ADDR o_gm, GM_ADDR q_gm, GM_ADDR mu_gm, uint64_t terms, uint64_t limbs, uint64_t n)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint64_t limb_n = limbs * n;
    if (terms == 0ULL || limbs == 0ULL || n == 0ULL || limb_n == 0ULL) {
        return;
    }
    AscendC::GlobalTensor<uint32_t> x, p, o, q;
    AscendC::GlobalTensor<uint64_t> mu;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(x_gm));
    p.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(p_gm));
    o.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(o_gm));
    q.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(q_gm));
    mu.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(mu_gm));
    const uint64_t total = 2ULL * limb_n;
    const uint64_t begin = cann_crypto_rns_u32::aligned_begin(total);
    const uint64_t end = cann_crypto_rns_u32::aligned_end(total);
    for (uint64_t idx = begin; idx < end; ++idx) {
        const uint64_t i = idx % n;
        const uint64_t l = (idx / n) % limbs;
        const uint64_t cv = idx / limb_n;
        const uint32_t prime = q.GetValue(l);
        const uint64_t recip = mu.GetValue(l);
        uint32_t acc = 0U;
        for (uint64_t t = 0ULL; t < terms; ++t) {
            const uint32_t xv = x.GetValue(((t * 2ULL + cv) * limbs + l) * n + i);
            const uint32_t pv = p.GetValue((t * limbs + l) * n + i);
            const uint32_t prod = cann_crypto_rns_u32::mul_mod_u32(xv, pv, prime, recip);
            acc = cann_crypto_rns_u32::add_mod_u32(acc, prod, prime);
        }
        o.SetValue(idx, acc);
    }
    cann_crypto_rns_u32::writeback_gm_cache(o_gm);
}
