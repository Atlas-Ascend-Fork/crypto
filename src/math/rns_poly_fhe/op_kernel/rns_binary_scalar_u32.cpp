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

extern "C" __global__ __aicore__ void rns_poly_binary_scalar_u32(
    GM_ADDR aa, GM_ADDR bb, GM_ADDR oo, GM_ADDR qq, GM_ADDR mm, uint64_t batch, uint64_t limbs, uint64_t n,
    uint64_t a_batch, uint64_t b_batch, uint64_t b_n, uint64_t op)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint64_t limb_n = n * limbs;
    if (batch == 0ULL || limbs == 0ULL || n == 0ULL || limb_n == 0ULL) {
        return;
    }
    AscendC::GlobalTensor<uint32_t> a, b, o, q;
    AscendC::GlobalTensor<uint64_t> mu;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(aa));
    b.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(bb));
    o.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(oo));
    q.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(qq));
    mu.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(mm));
    const uint64_t total = batch * limb_n;
    const uint64_t begin = cann_crypto_rns_u32::aligned_begin(total);
    const uint64_t end = cann_crypto_rns_u32::aligned_end(total);
    for (uint64_t idx = begin; idx < end; ++idx) {
        const uint64_t i = idx % n;
        const uint64_t l = (idx / n) % limbs;
        const uint64_t k = idx / limb_n;
        const uint32_t p = q.GetValue(l);
        const uint32_t x = a.GetValue(((a_batch == 1ULL ? 0ULL : k) * limbs + l) * n + i);
        const uint32_t y = b.GetValue(((b_batch == 1ULL ? 0ULL : k) * limbs + l) * b_n + (b_n == 1ULL ? 0ULL : i));
        uint32_t val = 0U;
        if (op == 0ULL) {
            val = cann_crypto_rns_u32::add_mod_u32(x, y, p);
        } else if (op == 1ULL) {
            val = cann_crypto_rns_u32::sub_mod_u32(x, y, p);
        } else {
            val = cann_crypto_rns_u32::mul_mod_u32(x, y, p, mu.GetValue(l));
        }
        o.SetValue(idx, val);
    }
    cann_crypto_rns_u32::writeback_gm_cache(oo);
}
