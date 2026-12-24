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

extern "C" __global__ __aicore__ void rns_poly_binary_vector_u32(
    GM_ADDR aa, GM_ADDR bb, GM_ADDR oo, GM_ADDR qq, GM_ADDR mm, uint64_t batch, uint64_t limbs, uint64_t n,
    uint64_t a_batch, uint64_t b_batch, uint64_t b_n, uint64_t op)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if ((n % 1024ULL) == 0ULL) {
        if (op == 0ULL) {
            cann_crypto_rns_vec::run_binary_vector<1024U, 0ULL>(
                aa, bb, oo, qq, mm, batch, limbs, n, a_batch, b_batch, b_n);
        } else if (op == 1ULL) {
            cann_crypto_rns_vec::run_binary_vector<1024U, 1ULL>(
                aa, bb, oo, qq, mm, batch, limbs, n, a_batch, b_batch, b_n);
        } else {
            cann_crypto_rns_vec::run_binary_vector<1024U, 2ULL>(
                aa, bb, oo, qq, mm, batch, limbs, n, a_batch, b_batch, b_n);
        }
    } else {
        if (op == 0ULL) {
            cann_crypto_rns_vec::run_binary_vector<256U, 0ULL>(
                aa, bb, oo, qq, mm, batch, limbs, n, a_batch, b_batch, b_n);
        } else if (op == 1ULL) {
            cann_crypto_rns_vec::run_binary_vector<256U, 1ULL>(
                aa, bb, oo, qq, mm, batch, limbs, n, a_batch, b_batch, b_n);
        } else {
            cann_crypto_rns_vec::run_binary_vector<256U, 2ULL>(
                aa, bb, oo, qq, mm, batch, limbs, n, a_batch, b_batch, b_n);
        }
    }
}
