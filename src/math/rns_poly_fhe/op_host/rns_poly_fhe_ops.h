/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_RNS_POLY_FHE_OPS_H
#define CANN_CRYPTO_RNS_POLY_FHE_OPS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * C ABI for Ascend C 31-bit RNS Polynomial Arithmetic primitives for FHE.
 *
 * Conventions:
 *   - Canonical ordinary uint32 residues in [0, q_l), odd moduli 3 <= q_l < 2^31.
 *   - Barrett reciprocal table: mu[l] = floor(2^64 / q_l).
 *   - Contiguous row-major tensor layout: [batch, limbs, n] unless stated otherwise.
 *   - All functions return 0 on success and nonzero on error (see ascend_rns_poly_last_error()).
 */

enum AscendRnsPolyBinaryOp {
    ASCEND_RNS_POLY_OP_ADD = 0,
    ASCEND_RNS_POLY_OP_SUB = 1,
    ASCEND_RNS_POLY_OP_MUL = 2,
};

typedef struct AscendRnsBinaryDesc {
    const uint32_t* a;
    const uint32_t* b;
    uint32_t* out;
    const uint32_t* primes;
    const uint64_t* mu;
    uint64_t batch;
    uint64_t limbs;
    uint64_t n;
    uint64_t a_batch;
    uint64_t b_batch;
    uint64_t b_n;
    int32_t op;
} AscendRnsBinaryDesc;

typedef struct AscendRnsCiphertextBinaryDesc {
    const uint32_t* a0;
    const uint32_t* a1;
    const uint32_t* b0;
    const uint32_t* b1;
    uint32_t* out0;
    uint32_t* out1;
    uint32_t* out2;
    const uint32_t* primes;
    const uint64_t* mu;
    uint64_t batch;
    uint64_t limbs;
    uint64_t n;
} AscendRnsCiphertextBinaryDesc;

typedef struct AscendRnsKeySwitchIpDesc {
    const uint32_t* x;
    const uint32_t* key0;
    const uint32_t* key1;
    uint32_t* out;
    const uint32_t* primes;
    const uint64_t* mu;
    const uint32_t* original0;
    const uint32_t* original1;
    const uint32_t* factors;
    uint64_t batch;
    uint64_t limbs;
    uint64_t n;
    uint64_t digits;
    uint64_t key_limbs;
    uint64_t current_limbs;
    uint64_t special_offset;
    uint64_t original_limbs;
} AscendRnsKeySwitchIpDesc;

int ascend_rns_poly_init(int device_id);
int ascend_rns_poly_synchronize(void);
int ascend_rns_poly_is_simulation(void);
const char* ascend_rns_poly_last_error(void);

int ascend_rns_poly_alloc(void** ptr, size_t bytes);
int ascend_rns_poly_free(void* ptr);

/* kind: 0 = H2H, 1 = H2D, 2 = D2H, 3 = D2D */
int ascend_rns_poly_copy(void* dst, const void* src, size_t bytes, int kind);

int ascend_rns_poly_binary_u32(const AscendRnsBinaryDesc* desc);

int ascend_rns_poly_add_u32(
    const uint32_t* a, const uint32_t* b, uint32_t* out, const uint32_t* primes, const uint64_t* mu, uint64_t batch,
    uint64_t limbs, uint64_t n);

int ascend_rns_poly_sub_u32(
    const uint32_t* a, const uint32_t* b, uint32_t* out, const uint32_t* primes, const uint64_t* mu, uint64_t batch,
    uint64_t limbs, uint64_t n);

int ascend_rns_poly_mul_u32(
    const uint32_t* a, const uint32_t* b, uint32_t* out, const uint32_t* primes, const uint64_t* mu, uint64_t batch,
    uint64_t limbs, uint64_t n);

int ascend_rns_poly_mul_scalar_u32(
    const uint32_t* a, const uint32_t* scalars, uint32_t* out, const uint32_t* primes, const uint64_t* mu,
    uint64_t batch, uint64_t limbs, uint64_t n, uint64_t scalar_batch);

int ascend_rns_ct_add_u32(const AscendRnsCiphertextBinaryDesc* desc);
int ascend_rns_ct_sub_u32(const AscendRnsCiphertextBinaryDesc* desc);
int ascend_rns_ct_mul_no_relin_u32(const AscendRnsCiphertextBinaryDesc* desc);

int ascend_rns_poly_mac_u32(
    const uint32_t* x, const uint32_t* p, uint32_t* out, const uint32_t* primes, const uint64_t* mu, uint64_t terms,
    uint64_t limbs, uint64_t n);

int ascend_rns_keyswitch_inner_product_u32(const AscendRnsKeySwitchIpDesc* desc);

#ifdef __cplusplus
}
#endif

#endif // CANN_CRYPTO_RNS_POLY_FHE_OPS_H
