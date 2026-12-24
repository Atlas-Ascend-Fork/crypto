/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "rns_binary_helpers.h"

extern "C" __global__ __aicore__ void rns_poly_ct_mul_vector_u32(
    GM_ADDR a0_gm, GM_ADDR a1_gm, GM_ADDR b0_gm, GM_ADDR b1_gm, GM_ADDR o0_gm, GM_ADDR o1_gm, GM_ADDR o2_gm,
    GM_ADDR q_gm, GM_ADDR mu_gm, uint64_t batch, uint64_t limbs, uint64_t n)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if ((n % 1024ULL) == 0ULL) {
        cann_crypto_rns_vec::run_ct_mul_vector<1024U>(
            a0_gm, a1_gm, b0_gm, b1_gm, o0_gm, o1_gm, o2_gm, q_gm, mu_gm, batch, limbs, n);
    } else {
        cann_crypto_rns_vec::run_ct_mul_vector<256U>(
            a0_gm, a1_gm, b0_gm, b1_gm, o0_gm, o1_gm, o2_gm, q_gm, mu_gm, batch, limbs, n);
    }
}
