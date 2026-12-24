/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "rns_poly_fhe_internal.h"

namespace cann_crypto::rns_poly_fhe {

namespace {

Status Fail(Status code, const char* message, const char** error)
{
    if (error != nullptr) {
        *error = message;
    }
    return code;
}

uint32_t GcdU32(uint32_t a, uint32_t b)
{
    while (b != 0U) {
        uint32_t rem = a % b;
        a = b;
        b = rem;
    }
    return a;
}

bool AllSmallModuli(const std::vector<uint32_t>& primes)
{
    for (uint32_t q : primes) {
        if (q <= 1U || q > kSmallMacModulusMax) {
            return false;
        }
    }
    return !primes.empty();
}

void SelectTilePath(uint64_t n, ExecutionPath& path, uint32_t& tileSize)
{
    if ((n % kTileLarge) == 0ULL) {
        path = ExecutionPath::VectorTile1024;
        tileSize = static_cast<uint32_t>(kTileLarge);
    } else if ((n % kTileSmall) == 0ULL) {
        path = ExecutionPath::VectorTile256;
        tileSize = static_cast<uint32_t>(kTileSmall);
    } else {
        path = ExecutionPath::ScalarFallback;
        tileSize = 1U;
    }
}

} // namespace

bool IsValidRnsModulus(uint32_t q) { return q >= 3U && q < kMaxModulusExclusive && ((q & 1U) != 0U); }

uint64_t ComputeBarrettMu(uint32_t q)
{
    const uint64_t q64 = static_cast<uint64_t>(q);
    if (q64 == 0ULL || q64 == 1ULL) {
        return 0ULL;
    }
    const uint64_t max_u64 = ~0ULL;
    const uint64_t quot = max_u64 / q64;
    const uint64_t rem = max_u64 % q64;
    return quot + ((rem + 1ULL == q64) ? 1ULL : 0ULL);
}

uint32_t ComputeShoupConstant(uint32_t value, uint32_t q)
{
    if (q == 0U || value >= q) {
        return 0U;
    }
    return static_cast<uint32_t>((static_cast<uint64_t>(value) << 32U) / q);
}

uint32_t LazyChunkLimit(uint32_t q)
{
    constexpr uint32_t kMax28 = 0x10000000U;
    constexpr uint32_t kMax29 = 0x20000000U;
    constexpr uint32_t kMax30 = 0x40000000U;
    return q <= kMax28 ? 256U : (q <= kMax29 ? 64U : (q <= kMax30 ? 16U : 4U));
}

Status ValidateModuli(const std::vector<uint32_t>& primes, const char** error)
{
    if (primes.empty() || primes.size() > kMaxLimbs) {
        return Fail(Status::InvalidModulus, "moduli count must be in [1, 128]", error);
    }
    for (size_t i = 0; i < primes.size(); ++i) {
        if (!IsValidRnsModulus(primes[i])) {
            return Fail(Status::InvalidModulus, "each RNS modulus must be an odd integer in [3, 2^31 - 1]", error);
        }
        for (size_t j = 0; j < i; ++j) {
            if (GcdU32(primes[i], primes[j]) != 1U) {
                return Fail(Status::InvalidModulus, "RNS moduli must be pairwise coprime", error);
            }
        }
    }
    return Status::Success;
}

Status BuildBarrettMuTable(const std::vector<uint32_t>& primes, std::vector<uint64_t>& mu, const char** error)
{
    Status status = ValidateModuli(primes, error);
    if (status != Status::Success) {
        return status;
    }
    mu.resize(primes.size());
    for (size_t i = 0; i < primes.size(); ++i) {
        mu[i] = ComputeBarrettMu(primes[i]);
    }
    return Status::Success;
}

Status PrepareBinaryPlan(
    uint64_t batch, uint64_t limbs, uint64_t n, uint64_t aBatch, uint64_t bBatch, uint64_t bN, int32_t op,
    BinaryPlan& plan, const char** error)
{
    if (batch == 0ULL || limbs == 0ULL || limbs > kMaxLimbs || n == 0ULL) {
        return Fail(Status::InvalidShape, "binary shape requires batch > 0, 1 <= limbs <= 128, n > 0", error);
    }
    if ((aBatch != 1ULL && aBatch != batch) || (bBatch != 1ULL && bBatch != batch) || (bN != 1ULL && bN != n)) {
        return Fail(Status::InvalidArgument, "broadcast dimensions must be 1 or match target dimension", error);
    }
    if (op < ASCEND_RNS_POLY_OP_ADD || op > ASCEND_RNS_POLY_OP_MUL) {
        return Fail(Status::InvalidArgument, "binary opcode must be ADD(0), SUB(1), or MUL(2)", error);
    }
    SelectTilePath(n, plan.path, plan.tileSize);
    plan.scalarBroadcast = (bN == 1ULL);
    return Status::Success;
}

Status PrepareCiphertextMulPlan(
    uint64_t batch, uint64_t limbs, uint64_t n, bool isSquare, CiphertextMulPlan& plan, const char** error)
{
    if (batch == 0ULL || limbs == 0ULL || limbs > kMaxLimbs || n == 0ULL) {
        return Fail(Status::InvalidShape, "ciphertext shape requires batch > 0, 1 <= limbs <= 128, n > 0", error);
    }
    SelectTilePath(n, plan.path, plan.tileSize);
    plan.isSquare = isSquare;
    return Status::Success;
}

Status PrepareMacPlan(
    uint64_t terms, uint64_t limbs, uint64_t n, const std::vector<uint32_t>& primes, MacPlan& plan, const char** error)
{
    if (terms == 0ULL || limbs == 0ULL || limbs > kMaxLimbs || n == 0ULL) {
        return Fail(Status::InvalidShape, "MAC shape requires terms > 0, 1 <= limbs <= 128, n > 0", error);
    }
    if (!primes.empty()) {
        if (primes.size() != limbs) {
            return Fail(Status::InvalidModulus, "primes length must match limbs", error);
        }
        Status status = ValidateModuli(primes, error);
        if (status != Status::Success) {
            return status;
        }
    }
    SelectTilePath(n, plan.path, plan.tileSize);
    plan.useSmallMac = (plan.path != ExecutionPath::ScalarFallback) && (terms <= kSmallMacTermsMax) &&
                       !primes.empty() && AllSmallModuli(primes);
    if (plan.useSmallMac && plan.path == ExecutionPath::VectorTile1024) {
        plan.path = ExecutionPath::VectorSmallMac1024;
    }
    return Status::Success;
}

Status PrepareKeySwitchIpPlan(
    uint64_t batch, uint64_t limbs, uint64_t n, uint64_t digits, uint64_t keyLimbs, uint64_t currentLimbs,
    uint64_t specialOffset, bool hasAffine, uint64_t originalLimbs, const std::vector<uint32_t>& primes, MacPlan& plan,
    const char** error)
{
    if (batch == 0ULL || limbs == 0ULL || limbs > kMaxLimbs || n == 0ULL || digits == 0ULL) {
        return Fail(Status::InvalidShape, "keyswitch inner product requires non-zero batch, limbs, n, digits", error);
    }
    if (currentLimbs > limbs || specialOffset < currentLimbs || (specialOffset + (limbs - currentLimbs)) > keyLimbs) {
        return Fail(Status::InvalidShape, "keyswitch limb ranges exceed key_limbs layout", error);
    }
    if (hasAffine && originalLimbs < currentLimbs) {
        return Fail(Status::InvalidShape, "original_limbs must be >= current_limbs when affine epilogue is set", error);
    }
    return PrepareMacPlan(digits, limbs, n, primes, plan, error);
}

} // namespace cann_crypto::rns_poly_fhe
