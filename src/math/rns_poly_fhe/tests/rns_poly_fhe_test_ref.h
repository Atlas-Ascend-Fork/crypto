/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_RNS_POLY_FHE_TEST_REF_H
#define CANN_CRYPTO_RNS_POLY_FHE_TEST_REF_H

#include <cstdint>
#include <vector>

namespace cann_crypto::rns_poly_fhe::test_ref {

inline std::vector<uint32_t> BoundaryModuli()
{
    return {
        3U,          // min odd modulus (shift=0 edge case)
        65537U,      // 17-bit Fermat prime
        268369921U,  // 28-bit NTT prime (ReduceBounded + SmallMac)
        536870909U,  // 2^29 - 3 (top of ReduceBounded & SmallMac)
        536870923U,  // 2^29 + 11 (bottom of ReduceProduct30)
        1073479681U, // 30-bit NTT prime (ReduceProduct30)
        1431655757U, // <= floor(2^32 / 3) (top of ReduceProduct30)
        1431655769U, // > floor(2^32 / 3) (general 64-bit Barrett)
        2147483647U, // 2^31 - 1 (max 31-bit prime)
    };
}

inline uint64_t SplitMix64(uint64_t& state)
{
    state += 0x9e3779b97f4a7c15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27U)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31U);
}

inline uint32_t BoundaryValue(uint64_t idx, uint32_t q, uint64_t& rng)
{
    if (q == 0U) {
        return 0U;
    }
    if (idx == 0ULL) {
        return 0U;
    }
    if (idx == 1ULL) {
        return 1U;
    }
    if (idx == 2ULL) {
        return q - 1U;
    }
    if (idx == 3ULL) {
        return q >= 2U ? (q - 2U) : 0U;
    }
    if (idx == 4ULL) {
        return q / 2U;
    }
    if (idx == 5ULL) {
        return (q / 2U + 1U) % q;
    }
    return static_cast<uint32_t>(SplitMix64(rng) % q);
}

inline std::vector<uint32_t> FillRnsTensor(
    uint64_t outer, const std::vector<uint32_t>& primes, uint64_t n, uint64_t seed)
{
    const uint64_t limbs = primes.size();
    std::vector<uint32_t> out(static_cast<size_t>(outer * limbs * n), 0U);
    uint64_t rng = seed;
    for (uint64_t k = 0ULL; k < outer; ++k) {
        for (uint64_t l = 0ULL; l < limbs; ++l) {
            const uint32_t q = primes[l];
            for (uint64_t i = 0ULL; i < n; ++i) {
                out[static_cast<size_t>((k * limbs + l) * n + i)] = BoundaryValue(i, q, rng);
            }
        }
    }
    return out;
}

inline uint32_t RefModAdd(uint32_t a, uint32_t b, uint32_t q)
{
    if (q == 0U) {
        return 0U;
    }
    return static_cast<uint32_t>((static_cast<uint64_t>(a) + static_cast<uint64_t>(b)) % q);
}

inline uint32_t RefModSub(uint32_t a, uint32_t b, uint32_t q)
{
    if (q == 0U) {
        return 0U;
    }
    return static_cast<uint32_t>((static_cast<uint64_t>(a) + q - (b % q)) % q);
}

inline uint32_t RefModMul(uint32_t a, uint32_t b, uint32_t q)
{
    if (q == 0U) {
        return 0U;
    }
    return static_cast<uint32_t>((static_cast<uint64_t>(a) * static_cast<uint64_t>(b)) % q);
}

inline std::vector<uint32_t> RefBinary(
    const std::vector<uint32_t>& a, const std::vector<uint32_t>& b, const std::vector<uint32_t>& primes, uint64_t batch,
    uint64_t n, uint64_t aBatch, uint64_t bBatch, uint64_t bN, int32_t op)
{
    const uint64_t limbs = primes.size();
    std::vector<uint32_t> out(static_cast<size_t>(batch * limbs * n), 0U);
    for (uint64_t k = 0ULL; k < batch; ++k) {
        for (uint64_t l = 0ULL; l < limbs; ++l) {
            const uint32_t q = primes[l];
            const uint64_t a_row = (aBatch == 1ULL ? 0ULL : k) * limbs + l;
            const uint64_t b_row = (bBatch == 1ULL ? 0ULL : k) * limbs + l;
            for (uint64_t i = 0ULL; i < n; ++i) {
                const uint32_t xv = a[static_cast<size_t>(a_row * n + i)];
                const uint32_t yv = b[static_cast<size_t>(b_row * bN + (bN == 1ULL ? 0ULL : i))];
                uint32_t val = 0U;
                if (op == 0) {
                    val = RefModAdd(xv, yv, q);
                } else if (op == 1) {
                    val = RefModSub(xv, yv, q);
                } else {
                    val = RefModMul(xv, yv, q);
                }
                out[static_cast<size_t>((k * limbs + l) * n + i)] = val;
            }
        }
    }
    return out;
}

inline void RefCtMul(
    const std::vector<uint32_t>& a0, const std::vector<uint32_t>& a1, const std::vector<uint32_t>& b0,
    const std::vector<uint32_t>& b1, const std::vector<uint32_t>& primes, uint64_t batch, uint64_t n,
    std::vector<uint32_t>& o0, std::vector<uint32_t>& o1, std::vector<uint32_t>& o2)
{
    const uint64_t limbs = primes.size();
    const size_t total = static_cast<size_t>(batch * limbs * n);
    o0.assign(total, 0U);
    o1.assign(total, 0U);
    o2.assign(total, 0U);
    for (uint64_t k = 0ULL; k < batch; ++k) {
        for (uint64_t l = 0ULL; l < limbs; ++l) {
            const uint32_t q = primes[l];
            const uint64_t base = (k * limbs + l) * n;
            for (uint64_t i = 0ULL; i < n; ++i) {
                const size_t pos = static_cast<size_t>(base + i);
                o0[pos] = RefModMul(a0[pos], b0[pos], q);
                o1[pos] = RefModAdd(RefModMul(a0[pos], b1[pos], q), RefModMul(a1[pos], b0[pos], q), q);
                o2[pos] = RefModMul(a1[pos], b1[pos], q);
            }
        }
    }
}

inline std::vector<uint32_t> RefMac(
    const std::vector<uint32_t>& x, const std::vector<uint32_t>& p, const std::vector<uint32_t>& primes, uint64_t terms,
    uint64_t n)
{
    const uint64_t limbs = primes.size();
    std::vector<uint32_t> out(static_cast<size_t>(2ULL * limbs * n), 0U);
    for (uint64_t cv = 0ULL; cv < 2ULL; ++cv) {
        for (uint64_t l = 0ULL; l < limbs; ++l) {
            const uint32_t q = primes[l];
            for (uint64_t i = 0ULL; i < n; ++i) {
                uint32_t acc = 0U;
                for (uint64_t t = 0ULL; t < terms; ++t) {
                    const uint32_t xv = x[static_cast<size_t>(((t * 2ULL + cv) * limbs + l) * n + i)];
                    const uint32_t pv = p[static_cast<size_t>((t * limbs + l) * n + i)];
                    acc = RefModAdd(acc, RefModMul(xv, pv, q), q);
                }
                out[static_cast<size_t>((cv * limbs + l) * n + i)] = acc;
            }
        }
    }
    return out;
}

inline uint32_t EvalRefKsIpElem(
    const std::vector<uint32_t>& x, const std::vector<uint32_t>& key, const std::vector<uint32_t>* orig,
    const std::vector<uint32_t>* factors, uint32_t q, uint64_t b, uint64_t l, uint64_t kl, uint64_t i, uint64_t limbs,
    uint64_t n, uint64_t digits, uint64_t keyLimbs, uint64_t currentLimbs, uint64_t originalLimbs)
{
    uint32_t acc = 0U;
    for (uint64_t d = 0ULL; d < digits; ++d) {
        const uint32_t xv = x[static_cast<size_t>(((b * digits + d) * limbs + l) * n + i)];
        const uint32_t kv = key[static_cast<size_t>((d * keyLimbs + kl) * n + i)];
        acc = RefModAdd(acc, RefModMul(xv, kv, q), q);
    }
    if (orig != nullptr && factors != nullptr && l < currentLimbs) {
        const uint32_t ov = (*orig)[static_cast<size_t>((b * originalLimbs + l) * n + i)];
        acc = RefModAdd(acc, RefModMul(ov, (*factors)[static_cast<size_t>(l)], q), q);
    }
    return acc;
}

inline std::vector<uint32_t> RefKsIp(
    const std::vector<uint32_t>& x, const std::vector<uint32_t>& k0, const std::vector<uint32_t>& k1,
    const std::vector<uint32_t>& primes, const std::vector<uint32_t>* orig0, const std::vector<uint32_t>* orig1,
    const std::vector<uint32_t>* factors, uint64_t batch, uint64_t n, uint64_t digits, uint64_t keyLimbs,
    uint64_t currentLimbs, uint64_t specialOffset, uint64_t originalLimbs)
{
    const uint64_t limbs = primes.size();
    std::vector<uint32_t> out(static_cast<size_t>(2ULL * batch * limbs * n), 0U);
    for (uint64_t c = 0ULL; c < 2ULL; ++c) {
        const auto& key = c == 0ULL ? k0 : k1;
        const auto* orig = c == 0ULL ? orig0 : orig1;
        for (uint64_t b = 0ULL; b < batch; ++b) {
            for (uint64_t l = 0ULL; l < limbs; ++l) {
                const uint64_t kl = l < currentLimbs ? l : (l + specialOffset - currentLimbs);
                for (uint64_t i = 0ULL; i < n; ++i) {
                    out[static_cast<size_t>(((c * batch + b) * limbs + l) * n + i)] = EvalRefKsIpElem(
                        x, key, orig, factors, primes[l], b, l, kl, i, limbs, n, digits, keyLimbs, currentLimbs,
                        originalLimbs);
                }
            }
        }
    }
    return out;
}

} // namespace cann_crypto::rns_poly_fhe::test_ref

#endif // CANN_CRYPTO_RNS_POLY_FHE_TEST_REF_H
