/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "rns_ks_ip_helpers.h"

extern "C" __global__ __aicore__ void rns_poly_ks_ip_vector_u32(
    GM_ADDR x_gm, GM_ADDR k0_gm, GM_ADDR k1_gm, GM_ADDR out_gm, GM_ADDR q_gm, GM_ADDR mu_gm, GM_ADDR orig0_gm,
    GM_ADDR orig1_gm, GM_ADDR factors_gm, uint64_t batch, uint64_t limbs, uint64_t n, uint64_t digits,
    uint64_t key_limbs, uint64_t current_limbs, uint64_t special_offset, uint64_t original_limbs, uint64_t has_affine)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    cann_crypto_rns_vec::RnsKsIpArgs args{
        {x_gm, k0_gm, k1_gm, out_gm, q_gm, mu_gm, orig0_gm, orig1_gm, factors_gm},
        batch,
        limbs,
        n,
        digits,
        key_limbs,
        current_limbs,
        special_offset,
        original_limbs,
        has_affine};
    const bool use_small = digits <= 8ULL && cann_crypto_rns_u32::all_small_mac_primes(q_gm, limbs);
    if ((n % 1024ULL) == 0ULL) {
        if (use_small) {
            cann_crypto_rns_vec::run_ks_ip_small_vector<1024U>(args);
        } else {
            cann_crypto_rns_vec::run_ks_ip_general_vector<1024U>(args);
        }
    } else {
        if (use_small) {
            cann_crypto_rns_vec::run_ks_ip_small_vector<256U>(args);
        } else {
            cann_crypto_rns_vec::run_ks_ip_general_vector<256U>(args);
        }
    }
}
