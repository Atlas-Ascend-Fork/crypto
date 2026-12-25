/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_MLDSA_ASCEND950_BATCH_MATH_CONSTANTS_HPP
#define CANN_CRYPTO_MLDSA_ASCEND950_BATCH_MATH_CONSTANTS_HPP

#include <cstdint>

/* ML-DSA lattice parameters from FIPS 204. This component does not use ML-KEM constants. */
constexpr int32_t kPqcPolynomialDegree = 256; /* FIPS 204 ring degree n. */
constexpr int32_t kPqcCoeffBytes = 4;         /* Device polynomials are stored as int32 coefficients. */
constexpr int32_t kPqcPolyBytes = kPqcPolynomialDegree * kPqcCoeffBytes;
constexpr int32_t kMlDsaModulus = 8380417; /* FIPS 204 modulus q. */
constexpr uint32_t kMlDsaModulusU = 8380417U;
constexpr int32_t kShake128Rate = 168;
constexpr int32_t kShake256Rate = 136;
constexpr int32_t kKeccakStateBytes = 200;
constexpr int32_t kPqcGmAlignBytes = 32;   /* Ascend GM transfers are 32-byte aligned. */
constexpr int32_t kAscend950AivCount = 56; /* Ascend 950 vector-core count used by batch launch. */
constexpr int32_t kAscend950AicCount = 28; /* Ascend 950 cube-core count; one AIC pairs with two AIVs. */
constexpr int32_t kPqcAivPerAic = 2;

#endif /* CANN_CRYPTO_MLDSA_ASCEND950_BATCH_MATH_CONSTANTS_HPP */
