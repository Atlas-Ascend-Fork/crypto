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

extern "C" __global__ __aicore__ void rns_poly_ct_mul_scalar_u32(
    GM_ADDR a0_gm, GM_ADDR a1_gm, GM_ADDR b0_gm, GM_ADDR b1_gm, GM_ADDR o0_gm, GM_ADDR o1_gm, GM_ADDR o2_gm,
    GM_ADDR q_gm, GM_ADDR mu_gm, uint64_t batch, uint64_t limbs, uint64_t n)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (batch == 0ULL || limbs == 0ULL || n == 0ULL) {
        return;
    }
    AscendC::GlobalTensor<uint32_t> a0, a1, b0, b1, o0, o1, o2, q;
    AscendC::GlobalTensor<uint64_t> mu;
    a0.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(a0_gm));
    a1.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(a1_gm));
    b0.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(b0_gm));
    b1.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(b1_gm));
    o0.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(o0_gm));
    o1.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(o1_gm));
    o2.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(o2_gm));
    q.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(q_gm));
    mu.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(mu_gm));
    const uint64_t total = batch * limbs * n;
    const uint64_t begin = cann_crypto_rns_u32::aligned_begin(total);
    const uint64_t end = cann_crypto_rns_u32::aligned_end(total);
    for (uint64_t idx = begin; idx < end; ++idx) {
        const uint64_t l = (idx / n) % limbs;
        const uint32_t p = q.GetValue(l);
        const uint64_t m = mu.GetValue(l);
        const uint32_t u0 = a0.GetValue(idx);
        const uint32_t u1 = a1.GetValue(idx);
        const uint32_t v0 = b0.GetValue(idx);
        const uint32_t v1 = b1.GetValue(idx);
        const uint64_t cross = static_cast<uint64_t>(u0) * static_cast<uint64_t>(v1) +
                               static_cast<uint64_t>(u1) * static_cast<uint64_t>(v0);
        o0.SetValue(idx, cann_crypto_rns_u32::mul_mod_u32(u0, v0, p, m));
        o1.SetValue(idx, cann_crypto_rns_u32::reduce_u64_barrett(cross, p, m));
        o2.SetValue(idx, cann_crypto_rns_u32::mul_mod_u32(u1, v1, p, m));
    }
    cann_crypto_rns_u32::writeback_gm_cache(o0_gm);
    cann_crypto_rns_u32::writeback_gm_cache(o1_gm);
    cann_crypto_rns_u32::writeback_gm_cache(o2_gm);
}
