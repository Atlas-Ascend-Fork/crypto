/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_NTT_FHE_OPS_H
#define CANN_CRYPTO_NTT_FHE_OPS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * C ABI for Ascend C Negacyclic NTT / INTT operators in Z_q[X] / (X^N + 1).
 *
 * Conventions:
 *   - Ordinary canonical uint32 residues in [0, q), odd prime q < 2^31 with q == 1 (mod 2N).
 *   - Data layout: contiguous [batch, limbs, N] (or [batch, input_limbs, N] for strided readers).
 *   - mu[l] = floor(2^64 / q[l]).
 *   - Forward root table: roots[l * N + bitrev(k)] = psi_l^k mod q_l, where psi_l^N == -1 (mod q_l).
 *   - Inverse root table: half-scaled roots[l * N + bitrev(k)] = psi_l^(-k) * 2^(-1) mod q_l.
 *   - shoup[i] = floor((uint64_t(roots[i]) << 32) / q[l]).
 *
 * All functions return 0 on success and nonzero on error (see ascend_ntt_last_error()).
 */

int ascend_ntt_init(int device_id);
int ascend_ntt_synchronize(void);
int ascend_ntt_is_simulation(void);
const char* ascend_ntt_last_error(void);

int ascend_ntt_alloc(void** ptr, size_t bytes);
int ascend_ntt_free(void* ptr);

/* kind: 0 = H2H, 1 = H2D, 2 = D2H, 3 = D2D */
int ascend_ntt_copy(void* dst, const void* src, size_t bytes, int kind);

int ascend_ntt_u32(
    uint32_t* data, const uint32_t* primes, const uint64_t* mu, const uint32_t* roots, const uint32_t* shoup,
    uint64_t batch, uint64_t limbs, uint64_t n, int inverse, int optimized);

int ascend_intt_from_u32(
    const uint32_t* input, uint32_t* output, const uint32_t* primes, const uint64_t* mu, const uint32_t* roots,
    const uint32_t* shoup, uint64_t batch, uint64_t limbs, uint64_t n, uint64_t input_limbs);

int ascend_matrix_ntt_plan_create(
    void** handle, const uint32_t* primes, const uint64_t* mu, const uint32_t* roots, uint64_t limbs, int inverse);

int ascend_matrix_ntt_plan_destroy(void* handle);

int ascend_matrix_ntt_run(void* handle, const uint32_t* input, uint32_t* output, uint64_t batch, uint64_t input_limbs);

#ifdef __cplusplus
}
#endif

#endif // CANN_CRYPTO_NTT_FHE_OPS_H
