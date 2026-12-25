/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ntt_fhe_internal.h"

#include <set>

namespace cann_crypto::ntt_fhe {
namespace {

Status Fail(Status code, const char* message, const char** error)
{
    if (error != nullptr) {
        *error = message;
    }
    return code;
}

bool IsPowerOfTwo(uint64_t value) { return value > 0ULL && (value & (value - 1ULL)) == 0ULL; }

uint32_t BitReverse(uint32_t x, uint32_t bits)
{
    uint32_t y = 0;
    for (uint32_t b = 0; b < bits; ++b) {
        y = (y << 1U) | (x & 1U);
        x >>= 1U;
    }
    return y;
}

} // namespace

uint32_t PowModU32(uint64_t base, uint64_t exp, uint32_t q)
{
    if (q == 0U || q == 1U) {
        return 0U;
    }
    uint64_t result = 1ULL;
    base %= q;
    while (exp > 0ULL) {
        if ((exp & 1ULL) != 0ULL) {
            result = (result * base) % q;
        }
        base = (base * base) % q;
        exp >>= 1U;
    }
    return static_cast<uint32_t>(result);
}

uint32_t InvModU32(uint32_t value, uint32_t q) { return PowModU32(value, static_cast<uint64_t>(q) - 2ULL, q); }

bool IsPrimeU32(uint32_t value)
{
    if (value < 2U) {
        return false;
    }
    static constexpr uint32_t kSmallPrimes[] = {2U, 3U, 5U, 7U, 11U, 13U, 17U, 19U, 23U, 29U, 31U, 37U};
    for (uint32_t p : kSmallPrimes) {
        if (value == p) {
            return true;
        }
        if (value % p == 0U) {
            return false;
        }
    }
    uint32_t d = value - 1U;
    int s = 0;
    while ((d & 1U) == 0U) {
        d >>= 1U;
        ++s;
    }
    // Bases {2, 7, 61} are deterministic for all uint32 values.
    static constexpr uint32_t kWitnesses[] = {2U, 7U, 61U};
    for (uint32_t a : kWitnesses) {
        if (a >= value) {
            continue;
        }
        uint64_t x = PowModU32(a, d, value);
        if (x == 1ULL || x == static_cast<uint64_t>(value - 1U)) {
            continue;
        }
        bool composite = true;
        for (int r = 1; r < s; ++r) {
            x = (x * x) % value;
            if (x == static_cast<uint64_t>(value - 1U)) {
                composite = false;
                break;
            }
        }
        if (composite) {
            return false;
        }
    }
    return true;
}

uint32_t FindPrimitive2nRoot(uint64_t n, uint32_t q)
{
    if (!IsPowerOfTwo(n) || n < 2ULL || !IsPrimeU32(q) || ((static_cast<uint64_t>(q) - 1ULL) % (2ULL * n)) != 0ULL) {
        return 0U;
    }
    const uint64_t exp = (static_cast<uint64_t>(q) - 1ULL) / (2ULL * n);
    for (uint32_t g = 2U; g < q; ++g) {
        const uint32_t root = PowModU32(g, exp, q);
        if (PowModU32(root, n, q) == q - 1U) {
            return root;
        }
    }
    return 0U;
}

uint64_t ComputeBarrettMu(uint32_t q)
{
    if (q == 0U || q == 1U) {
        return 0ULL;
    }
    // For odd q > 1, 2^64 is never divisible by q, so floor((2^64 - 1) / q) == floor(2^64 / q).
    return (~uint64_t(0)) / static_cast<uint64_t>(q);
}

Status ValidateParams(const NttFheParams& params, const char** error)
{
    if (!IsPowerOfTwo(params.n) || params.n < kMinN || params.n > (1ULL << 20)) {
        return Fail(Status::InvalidShape, "N must be a power of two in [32, 2^20]", error);
    }
    if (params.batch == 0ULL) {
        return Fail(Status::InvalidShape, "batch must be positive", error);
    }
    if (params.limbs == 0ULL || params.limbs > kMaxLimbs) {
        return Fail(Status::InvalidShape, "limbs must be in [1, 128]", error);
    }
    const uint64_t inputLimbs = params.inputLimbs == 0ULL ? params.limbs : params.inputLimbs;
    if (inputLimbs < params.limbs) {
        return Fail(Status::InvalidShape, "inputLimbs must be >= limbs", error);
    }
    if (params.primes.size() != params.limbs) {
        return Fail(Status::InvalidArgument, "primes.size() must equal limbs", error);
    }
    std::set<uint32_t> uniquePrimes;
    for (uint32_t q : params.primes) {
        if (q < 3U || q >= kMaxPrimeExclusive || (q & 1U) == 0U || !IsPrimeU32(q)) {
            return Fail(Status::InvalidModulus, "each modulus must be an odd prime < 2^31", error);
        }
        if (((static_cast<uint64_t>(q) - 1ULL) % (2ULL * params.n)) != 0ULL) {
            return Fail(Status::InvalidModulus, "each modulus must satisfy q == 1 (mod 2*N)", error);
        }
        if (!uniquePrimes.insert(q).second) {
            return Fail(Status::InvalidModulus, "RNS moduli must be distinct", error);
        }
    }
    return Status::Success;
}

Status PreparePlan(const NttFheParams& params, NttFhePlan& plan, const char** error)
{
    plan = {};
    const Status st = ValidateParams(params, error);
    if (st != Status::Success) {
        return st;
    }
    plan.n = params.n;
    plan.batch = params.batch;
    plan.limbs = params.limbs;
    plan.inputLimbs = params.inputLimbs == 0ULL ? params.limbs : params.inputLimbs;
    plan.inverse = params.inverse;

    if (params.preferCubeMatrix && params.n == kMatrixN && params.batch <= kMaxMatrixBatch) {
        plan.path = ExecutionPath::CubeMatrix4Step;
        const size_t m = static_cast<size_t>(params.batch) * 256U;
        const size_t packedBytes = static_cast<size_t>(params.limbs) * 1024U * m;
        const size_t cubeBytes = static_cast<size_t>(params.limbs) * m * 1024U * sizeof(int32_t);
        const size_t middleBytes =
            static_cast<size_t>(params.batch) * static_cast<size_t>(params.limbs) * 65536U * sizeof(uint32_t);
        plan.workspaceBytes = 2U * packedBytes + cubeBytes + middleBytes;
    } else if (params.n >= kVectorMinN) {
        plan.path = ExecutionPath::VectorButterfly;
        plan.workspaceBytes = 0U;
    } else {
        plan.path = ExecutionPath::ScalarFallback;
        plan.workspaceBytes = 0U;
    }
    return Status::Success;
}

namespace {

void FillLimbRootTable(size_t limb, uint64_t n, uint32_t logN, uint32_t q, uint32_t psi, RootTables& tables)
{
    if (q == 0U) {
        return;
    }
    const uint32_t invPsi = InvModU32(psi, q);
    const uint32_t inv2 = InvModU32(2U, q);
    tables.mu[limb] = ComputeBarrettMu(q);
    tables.primitive2nRoots[limb] = psi;
    uint64_t pFwd = 1ULL;
    uint64_t pInv = 1ULL;
    for (uint64_t k = 0; k < n; ++k) {
        const uint32_t idx = BitReverse(static_cast<uint32_t>(k), logN);
        const uint32_t rf = static_cast<uint32_t>(pFwd);
        const uint32_t ri = static_cast<uint32_t>((pInv * inv2) % q);
        const size_t pos = limb * static_cast<size_t>(n) + idx;
        tables.fwdRoots[pos] = rf;
        tables.fwdShoup[pos] = static_cast<uint32_t>((static_cast<uint64_t>(rf) << 32) / q);
        tables.invRoots[pos] = ri;
        tables.invShoup[pos] = static_cast<uint32_t>((static_cast<uint64_t>(ri) << 32) / q);
        pFwd = (pFwd * psi) % q;
        pInv = (pInv * invPsi) % q;
    }
}

} // namespace

Status BuildRootTables(uint64_t n, const std::vector<uint32_t>& primes, RootTables& tables, const char** error)
{
    if (!IsPowerOfTwo(n) || n < kMinN || n > (1ULL << 20)) {
        return Fail(Status::InvalidShape, "N must be a power of two in [32, 2^20]", error);
    }
    if (primes.empty() || primes.size() > kMaxLimbs) {
        return Fail(Status::InvalidShape, "primes count must be in [1, 128]", error);
    }
    uint32_t logN = 0;
    while ((1ULL << logN) < n) {
        ++logN;
    }
    const size_t limbs = primes.size();
    tables.fwdRoots.assign(limbs * static_cast<size_t>(n), 0U);
    tables.fwdShoup.assign(limbs * static_cast<size_t>(n), 0U);
    tables.invRoots.assign(limbs * static_cast<size_t>(n), 0U);
    tables.invShoup.assign(limbs * static_cast<size_t>(n), 0U);
    tables.mu.assign(limbs, 0ULL);
    tables.primitive2nRoots.assign(limbs, 0U);

    for (size_t l = 0; l < limbs; ++l) {
        const uint32_t q = primes[l];
        if (q < 3U || q >= kMaxPrimeExclusive || !IsPrimeU32(q) ||
            ((static_cast<uint64_t>(q) - 1ULL) % (2ULL * n)) != 0ULL) {
            return Fail(Status::InvalidModulus, "modulus must be an odd prime < 2^31 with q == 1 (mod 2N)", error);
        }
        const uint32_t psi = FindPrimitive2nRoot(n, q);
        if (psi == 0U) {
            return Fail(Status::InvalidModulus, "failed to find primitive 2N-th root of unity", error);
        }
        FillLimbRootTable(l, n, logN, q, psi, tables);
    }
    return Status::Success;
}

} // namespace cann_crypto::ntt_fhe
