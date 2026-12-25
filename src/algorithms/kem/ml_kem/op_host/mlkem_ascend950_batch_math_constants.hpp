/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_MLKEM_ASCEND950_BATCH_MATH_CONSTANTS_HPP
#define CANN_CRYPTO_MLKEM_ASCEND950_BATCH_MATH_CONSTANTS_HPP

#include <cstdint>

/* ML-KEM lattice parameters from FIPS 203. This component does not use ML-DSA constants. */
constexpr int32_t kPqcPolynomialDegree = 256; /* FIPS 203 ring degree n. */
constexpr int32_t kPqcCoeffBytes = 4;         /* Device polynomials are stored as int32 coefficients. */
constexpr int32_t kPqcPolyBytes = kPqcPolynomialDegree * kPqcCoeffBytes;
constexpr int32_t kMlKemModulus = 3329; /* FIPS 203 modulus q. */
constexpr uint32_t kMlKemModulusU = 3329U;
constexpr int32_t kMlKemPrimitiveRoot = 17;     /* FIPS 203 primitive 256-th root of unity. */
constexpr int32_t kMlKemMontgomeryR = 2285;     /* 2^16 mod q, used to lift roots into Montgomery form. */
constexpr int32_t kMlKemBarrettMu = 20159;      /* floor(2^26 / q) Barrett multiplier. */
constexpr int32_t kMlKemMontgomeryR2 = 1353;    /* R^2 mod q. */
constexpr int32_t kMlKemInvNttScale = 1441;     /* n^{-1} * R mod q for the inverse NTT. */
constexpr int32_t kMlKemReciprocal32 = 1290167; /* floor(2^32 / q). */
constexpr int32_t kShake128Rate = 168;
constexpr int32_t kShake256Rate = 136;
constexpr int32_t kKeccakStateBytes = 200;
constexpr int32_t kPqcGmAlignBytes = 32;   /* Ascend GM transfers are 32-byte aligned. */
constexpr int32_t kAscend950AivCount = 56; /* Ascend 950 vector-core count used by batch launch. */
constexpr int32_t kAscend950AicCount = 28; /* Ascend 950 cube-core count; one AIC pairs with two AIVs. */
constexpr int32_t kPqcAivPerAic = 2;

#endif /* CANN_CRYPTO_MLKEM_ASCEND950_BATCH_MATH_CONSTANTS_HPP */
