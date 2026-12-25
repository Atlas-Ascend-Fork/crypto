/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_MLDSA_HOST_REF_KEYGEN_HPP
#define CANN_CRYPTO_MLDSA_HOST_REF_KEYGEN_HPP

#include "mldsa_host_ref_poly.hpp"

#include <array>
#include <cstdint>
#include <vector>

/* Host FIPS 204 KeyGen 参考，用于对照设备公钥与私钥。 */
namespace mldsa_host_ref {
inline void KeyGenExpand(const uint8_t seed[32], int k, int l, uint8_t expanded[128])
{
    uint8_t input[34];
    CopyBytes(input, seed, 32);
    input[32] = static_cast<uint8_t>(k);
    input[33] = static_cast<uint8_t>(l);
    Shake(expanded, 128, input, sizeof(input), 136);
}

inline void KeyGenSampleS(
    int k, int l, int eta, const uint8_t* rhoPrime, std::vector<std::array<int32_t, kN>>& s1,
    std::vector<std::array<int32_t, kN>>& s2, std::vector<std::array<int32_t, kN>>& s1hat)
{
    for (int i = 0; i < l; ++i) {
        SampleEta(s1[static_cast<size_t>(i)], rhoPrime, static_cast<uint16_t>(i), eta);
        s1hat[static_cast<size_t>(i)] = s1[static_cast<size_t>(i)];
        Ntt(s1hat[static_cast<size_t>(i)], false);
    }
    for (int i = 0; i < k; ++i) {
        SampleEta(s2[static_cast<size_t>(i)], rhoPrime, static_cast<uint16_t>(l + i), eta);
    }
}

inline void KeyGenPackEtaPoly(uint8_t* dst, const std::array<int32_t, kN>& poly, int eta, int etaBits)
{
    int32_t packed[kN];
    for (int c = 0; c < kN; ++c) {
        packed[c] = eta - poly[static_cast<size_t>(c)];
    }
    PackBits(dst, packed, etaBits, 0);
}

inline void KeyGenPackSecrets(
    uint8_t* sk, int k, int l, int eta, int etaBits, const std::vector<std::array<int32_t, kN>>& s1,
    const std::vector<std::array<int32_t, kN>>& s2)
{
    for (int i = 0; i < l; ++i) {
        KeyGenPackEtaPoly(sk + 128 + i * (etaBits * 32), s1[static_cast<size_t>(i)], eta, etaBits);
    }
    for (int i = 0; i < k; ++i) {
        KeyGenPackEtaPoly(sk + 128 + (l + i) * (etaBits * 32), s2[static_cast<size_t>(i)], eta, etaBits);
    }
}

inline void KeyGenMatVec(
    std::array<int32_t, kN>& acc, const uint8_t* rho, int row, int l, const std::vector<std::array<int32_t, kN>>& s1hat)
{
    for (int col = 0; col < l; ++col) {
        std::array<int32_t, kN> a{};
        SampleUniform(a, rho, static_cast<uint8_t>(row), static_cast<uint8_t>(col));
        for (int i = 0; i < kN; ++i) {
            acc[static_cast<size_t>(i)] = ModQ(
                acc[static_cast<size_t>(i)] +
                int64_t(a[static_cast<size_t>(i)]) * s1hat[static_cast<size_t>(col)][static_cast<size_t>(i)]);
        }
    }
    Ntt(acc, true);
}

inline void KeyGenPower2Round(
    const std::array<int32_t, kN>& acc, const std::array<int32_t, kN>& s2row, int32_t t1[kN], int32_t t0[kN])
{
    for (int i = 0; i < kN; ++i) {
        const int32_t t = ModQ(acc[static_cast<size_t>(i)] + s2row[static_cast<size_t>(i)]);
        int32_t r0 = t & 8191;
        if (r0 > 4096) {
            r0 -= 8192;
        }
        t0[i] = 4096 - r0;
        t1[i] = (t - r0) >> 13;
    }
}

inline void KeyGenPackT(
    uint8_t* pk, uint8_t* sk, int k, int l, int etaBits, const uint8_t* rho,
    const std::vector<std::array<int32_t, kN>>& s1hat, const std::vector<std::array<int32_t, kN>>& s2)
{
    const int t0Offset = 128 + (l + k) * (etaBits * 32);
    for (int row = 0; row < k; ++row) {
        std::array<int32_t, kN> acc{};
        KeyGenMatVec(acc, rho, row, l, s1hat);
        int32_t t1[kN];
        int32_t t0[kN];
        KeyGenPower2Round(acc, s2[static_cast<size_t>(row)], t1, t0);
        PackBits(pk + 32 + row * 320, t1, 10, 0);
        PackBits(sk + t0Offset + row * 416, t0, 13, 0);
    }
}

inline void KeyGen(
    int k, int l, int eta, const uint8_t seed[32], uint8_t* pk, uint8_t* sk, uint32_t pkBytes, uint32_t skBytes)
{
    uint8_t expanded[128];
    KeyGenExpand(seed, k, l, expanded);
    const uint8_t* rho = expanded;
    const uint8_t* rhoPrime = expanded + 32;
    const uint8_t* key = expanded + 96;
    std::vector<std::array<int32_t, kN>> s1(static_cast<size_t>(l));
    std::vector<std::array<int32_t, kN>> s2(static_cast<size_t>(k));
    std::vector<std::array<int32_t, kN>> s1hat(static_cast<size_t>(l));
    KeyGenSampleS(k, l, eta, rhoPrime, s1, s2, s1hat);
    FillBytes(pk, pkBytes, 0);
    FillBytes(sk, skBytes, 0);
    CopyBytes(pk, rho, 32);
    CopyBytes(sk, rho, 32);
    CopyBytes(sk + 32, key, 32);
    const int etaBits = eta == 2 ? 3 : 4;
    KeyGenPackSecrets(sk, k, l, eta, etaBits, s1, s2);
    KeyGenPackT(pk, sk, k, l, etaBits, rho, s1hat, s2);
    Shake(sk + 64, 64, pk, pkBytes, 136);
}
} // namespace mldsa_host_ref

#endif
