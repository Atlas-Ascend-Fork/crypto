/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_RNS_POLY_FHE_INTERNAL_H
#define CANN_CRYPTO_RNS_POLY_FHE_INTERNAL_H

#include <cstdint>
#include <vector>

#include "rns_poly_fhe_ops.h"

namespace cann_crypto::rns_poly_fhe {

constexpr uint64_t kMaxLimbs = 128;
constexpr uint64_t kTileSmall = 256;
constexpr uint64_t kTileLarge = 1024;
constexpr uint32_t kMaxModulusExclusive = 0x80000000U;
constexpr uint32_t kSmallMacModulusMax = 0x20000000U;
constexpr uint64_t kSmallMacTermsMax = 8;

enum class Status : int32_t {
    Success = 0,
    InvalidArgument = 1,
    InvalidShape = 2,
    InvalidModulus = 3,
};

enum class ExecutionPath : uint32_t {
    ScalarFallback = 0,
    VectorTile256 = 1,
    VectorTile1024 = 2,
    VectorSmallMac1024 = 3,
};

struct BinaryPlan {
    ExecutionPath path = ExecutionPath::ScalarFallback;
    uint32_t tileSize = 1;
    bool scalarBroadcast = false;
};

struct CiphertextMulPlan {
    ExecutionPath path = ExecutionPath::ScalarFallback;
    uint32_t tileSize = 1;
    bool isSquare = false;
};

struct MacPlan {
    ExecutionPath path = ExecutionPath::ScalarFallback;
    uint32_t tileSize = 1;
    bool useSmallMac = false;
};

bool IsValidRnsModulus(uint32_t q);
uint64_t ComputeBarrettMu(uint32_t q);
uint32_t ComputeShoupConstant(uint32_t value, uint32_t q);
uint32_t LazyChunkLimit(uint32_t q);

Status ValidateModuli(const std::vector<uint32_t>& primes, const char** error = nullptr);
Status BuildBarrettMuTable(
    const std::vector<uint32_t>& primes, std::vector<uint64_t>& mu, const char** error = nullptr);

Status PrepareBinaryPlan(
    uint64_t batch, uint64_t limbs, uint64_t n, uint64_t aBatch, uint64_t bBatch, uint64_t bN, int32_t op,
    BinaryPlan& plan, const char** error = nullptr);

Status PrepareCiphertextMulPlan(
    uint64_t batch, uint64_t limbs, uint64_t n, bool isSquare, CiphertextMulPlan& plan, const char** error = nullptr);

Status PrepareMacPlan(
    uint64_t terms, uint64_t limbs, uint64_t n, const std::vector<uint32_t>& primes, MacPlan& plan,
    const char** error = nullptr);

Status PrepareKeySwitchIpPlan(
    uint64_t batch, uint64_t limbs, uint64_t n, uint64_t digits, uint64_t keyLimbs, uint64_t currentLimbs,
    uint64_t specialOffset, bool hasAffine, uint64_t originalLimbs, const std::vector<uint32_t>& primes, MacPlan& plan,
    const char** error = nullptr);

} // namespace cann_crypto::rns_poly_fhe

#endif // CANN_CRYPTO_RNS_POLY_FHE_INTERNAL_H
