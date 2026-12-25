/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include <algorithm>
#include <cstdint>
#include <random>
#include <vector>

#include "ntt_fhe_internal.h"

namespace cann_crypto::ntt_fhe::test_util {

inline uint32_t BitRev(uint32_t x, uint32_t bits)
{
    uint32_t y = 0U;
    for (uint32_t b = 0U; b < bits; ++b) {
        y = (y << 1U) | (x & 1U);
        x >>= 1U;
    }
    return y;
}

inline std::vector<uint32_t> BuildRefRootTable(uint32_t n, uint32_t logN, uint32_t q, bool inverse)
{
    std::vector<uint32_t> table(n, 0U);
    if (q == 0U) {
        return table;
    }
    const uint32_t psi = FindPrimitive2nRoot(n, q);
    const uint32_t base = inverse ? InvModU32(psi, q) : psi;
    uint64_t p = 1ULL;
    for (uint32_t k = 0U; k < n; ++k) {
        table[BitRev(k, logN)] = static_cast<uint32_t>(p);
        p = (p * base) % q;
    }
    return table;
}

inline void RunRefFwdPoly(uint32_t* poly, const std::vector<uint32_t>& table, uint32_t n, uint32_t q)
{
    if (q == 0U || n < 2U) {
        return;
    }
    for (uint32_t h = n / 2U; h >= 1U; h >>= 1U) {
        const uint32_t m = n / (2U * h);
        for (uint32_t g = 0U; g < m; ++g) {
            const uint32_t w = table[m + g];
            for (uint32_t j = 0U; j < h; ++j) {
                const uint32_t idx = g * 2U * h + j;
                const uint32_t a = poly[idx];
                const uint32_t t = static_cast<uint32_t>((static_cast<uint64_t>(poly[idx + h]) * w) % q);
                poly[idx] = static_cast<uint32_t>((static_cast<uint64_t>(a) + t) % q);
                poly[idx + h] = static_cast<uint32_t>((static_cast<uint64_t>(a) + q - t) % q);
            }
        }
    }
}

inline void RunRefInvPoly(uint32_t* poly, const std::vector<uint32_t>& table, uint32_t n, uint32_t q, uint32_t invN)
{
    if (q == 0U || n < 2U) {
        return;
    }
    for (uint32_t h = 1U; h < n; h <<= 1U) {
        const uint32_t m = n / (2U * h);
        for (uint32_t g = 0U; g < m; ++g) {
            const uint32_t w = table[m + g];
            for (uint32_t j = 0U; j < h; ++j) {
                const uint32_t idx = g * 2U * h + j;
                const uint32_t a = poly[idx];
                const uint32_t c = poly[idx + h];
                poly[idx] = static_cast<uint32_t>((static_cast<uint64_t>(a) + c) % q);
                poly[idx + h] = static_cast<uint32_t>((((static_cast<uint64_t>(a) + q - c) % q) * w) % q);
            }
        }
    }
    for (uint32_t i = 0U; i < n; ++i) {
        poly[i] = static_cast<uint32_t>((static_cast<uint64_t>(poly[i]) * invN) % q);
    }
}

inline std::vector<uint32_t> ReferenceNtt(
    const std::vector<uint32_t>& input, const std::vector<uint32_t>& primes, uint32_t batch, uint32_t n, bool inverse)
{
    uint32_t logN = 0U;
    while ((1U << logN) < n) {
        ++logN;
    }
    const uint32_t limbs = static_cast<uint32_t>(primes.size());
    std::vector<uint32_t> out = input;
    for (uint32_t l = 0U; l < limbs; ++l) {
        const uint32_t q = primes[l];
        const auto table = BuildRefRootTable(n, logN, q, inverse);
        const uint32_t invN = InvModU32(n, q);
        for (uint32_t b = 0U; b < batch; ++b) {
            uint32_t* poly = out.data() + (static_cast<size_t>(b) * limbs + l) * n;
            if (!inverse) {
                RunRefFwdPoly(poly, table, n, q);
            } else {
                RunRefInvPoly(poly, table, n, q, invN);
            }
        }
    }
    return out;
}

inline std::vector<uint32_t> MakeTestInput(
    uint32_t batch, const std::vector<uint32_t>& primes, uint32_t n, uint64_t seed, bool boundaryAllBatches)
{
    std::mt19937_64 rng(seed);
    const uint32_t limbs = static_cast<uint32_t>(primes.size());
    std::vector<uint32_t> x(static_cast<size_t>(batch) * limbs * n);
    for (uint32_t b = 0U; b < batch; ++b) {
        for (uint32_t l = 0U; l < limbs; ++l) {
            const uint32_t q = primes[l];
            std::uniform_int_distribution<uint32_t> dist(0U, q - 1U);
            uint32_t* row = x.data() + (static_cast<size_t>(b) * limbs + l) * n;
            for (uint32_t i = 0U; i < n; ++i) {
                row[i] = dist(rng);
            }
            if (boundaryAllBatches || b == 0U) {
                row[0] = 0U;
                row[1] = 1U;
                row[2] = q / 2U;
                row[3] = q / 2U + 1U;
                row[4] = q - 2U;
                row[5] = q - 1U;
            }
        }
    }
    return x;
}

inline std::vector<uint32_t> PackStridedInput(
    const std::vector<uint32_t>& src, uint32_t batch, uint32_t limbs, uint32_t inputLimbs, uint32_t n)
{
    std::vector<uint32_t> strided(static_cast<size_t>(batch) * inputLimbs * n, 0xdeadbeefU);
    for (uint32_t b = 0U; b < batch; ++b) {
        for (uint32_t l = 0U; l < limbs; ++l) {
            std::copy_n(
                src.data() + (static_cast<size_t>(b) * limbs + l) * n, n,
                strided.data() + (static_cast<size_t>(b) * inputLimbs + l) * n);
        }
    }
    return strided;
}

} // namespace cann_crypto::ntt_fhe::test_util
