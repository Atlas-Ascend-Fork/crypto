/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Scalar fallback butterfly kernel for Ascend NTT / INTT (N >= 32, power of 2).
#include "common_u32.h"

extern "C" __global__ __aicore__ void ef_ntt_stage_kernel(
    GM_ADDR dd, GM_ADDR qq, GM_ADDR mm, GM_ADDR rr, uint64_t batch, uint64_t limbs, uint64_t n, uint64_t h,
    uint64_t inverse)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (h == 0U || limbs == 0U || n < 2U) {
        return;
    }
    AscendC::GlobalTensor<uint32_t> d, q, r;
    AscendC::GlobalTensor<uint64_t> mu;
    d.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(dd));
    q.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(qq));
    r.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(rr));
    mu.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(mm));
    const uint64_t half_n = n / 2U;
    const uint64_t m = n / (2U * h);
    for (uint64_t idx = block_begin(batch * limbs) * half_n; idx < block_end(batch * limbs) * half_n; ++idx) {
        const uint64_t j = idx % half_n;
        const uint64_t poly = idx / half_n;
        const uint64_t l = poly % limbs;
        const uint64_t g = j / h;
        const uint64_t pos = poly * n + g * 2U * h + (j % h);
        const uint32_t p = q.GetValue(l);
        const uint32_t a = d.GetValue(pos);
        uint32_t b = d.GetValue(pos + h);
        const uint32_t w = r.GetValue(l * n + m + g);
        const uint64_t recip = mu.GetValue(l);
        if (inverse) {
            const uint32_t sum = add_mod_scalar(a, b, p);
            d.SetValue(pos, (uint64_t(sum) + ((sum & 1U) ? p : 0U)) / 2U);
            d.SetValue(pos + h, mul_mod_u32_fast(a >= b ? a - b : a + p - b, w, p, recip));
        } else {
            b = mul_mod_u32_fast(b, w, p, recip);
            d.SetValue(pos, add_mod_scalar(a, b, p));
            d.SetValue(pos + h, a >= b ? a - b : a + p - b);
        }
    }
    writeback_gm_cache(dd);
}
