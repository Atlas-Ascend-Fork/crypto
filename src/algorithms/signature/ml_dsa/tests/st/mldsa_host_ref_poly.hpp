/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_MLDSA_HOST_REF_POLY_HPP
#define CANN_CRYPTO_MLDSA_HOST_REF_POLY_HPP

#include "mldsa_host_ref_keccak.hpp"

#include <array>
#include <cstdint>

/* FIPS 204 多项式：NTT、均匀采样、eta 采样、按位打包。 */
namespace mldsa_host_ref {
inline uint32_t ReverseEight(uint32_t value)
{
    uint32_t result = 0;
    for (int bit = 0; bit < 8; ++bit) {
        result = (result << 1) | ((value >> bit) & 1U);
    }
    return result;
}

inline int32_t PowQ(int32_t base, uint32_t exponent)
{
    int64_t result = 1;
    int64_t factor = base;
    while (exponent != 0) {
        if ((exponent & 1U) != 0) {
            result = (result * factor) % kQ;
        }
        factor = (factor * factor) % kQ;
        exponent >>= 1;
    }
    return static_cast<int32_t>(result);
}

inline void FillNttRoots(int32_t roots[256])
{
    for (uint32_t i = 1; i < 256; ++i) {
        roots[i] = PowQ(1753, ReverseEight(i));
    }
}

inline void NttButterfly(std::array<int32_t, kN>& a, int j, int len, int32_t root, bool inverse)
{
    const int32_t x = a[static_cast<size_t>(j)];
    const int32_t y = a[static_cast<size_t>(j + len)];
    if (inverse) {
        a[static_cast<size_t>(j)] = ModQ(int64_t(x) + y);
        a[static_cast<size_t>(j + len)] = ModQ(int64_t(x - y) * root);
        return;
    }
    const int32_t term = ModQ(int64_t(y) * root);
    a[static_cast<size_t>(j)] = ModQ(int64_t(x) + term);
    a[static_cast<size_t>(j + len)] = ModQ(int64_t(x) - term);
}

inline void NttStages(std::array<int32_t, kN>& a, const int32_t roots[256], bool inverse)
{
    int index = inverse ? 255 : 1;
    for (int len = inverse ? 1 : 128; inverse ? len <= 128 : len >= 1; len = inverse ? len * 2 : len / 2) {
        for (int start = 0; start < kN; start += 2 * len) {
            const int32_t root = inverse ? kQ - roots[index--] : roots[index++];
            for (int j = start; j < start + len; ++j) {
                NttButterfly(a, j, len, root, inverse);
            }
        }
    }
}

inline void Ntt(std::array<int32_t, kN>& a, bool inverse)
{
    int32_t roots[256] = {};
    FillNttRoots(roots);
    NttStages(a, roots, inverse);
    if (!inverse) {
        return;
    }
    for (auto& x : a) {
        x = ModQ(int64_t(x) * 8347681);
    }
}

inline void SampleUniform(std::array<int32_t, kN>& poly, const uint8_t rho[32], uint8_t row, uint8_t col)
{
    uint8_t seed[34];
    CopyBytes(seed, rho, 32);
    seed[32] = col;
    seed[33] = row;
    uint8_t stream[4096];
    Shake(stream, sizeof(stream), seed, sizeof(seed), 168);
    int count = 0;
    for (size_t i = 0; i + 2 < sizeof(stream) && count < kN; i += 3) {
        const uint32_t z =
            uint32_t(stream[i]) | (uint32_t(stream[i + 1]) << 8) | (uint32_t(stream[i + 2] & 0x7f) << 16);
        if (z < static_cast<uint32_t>(kQ)) {
            poly[static_cast<size_t>(count++)] = static_cast<int32_t>(z);
        }
    }
}

inline bool SampleEtaNibble(int z, int eta, int32_t* coeff)
{
    if (eta == 2) {
        if (z >= 15) {
            return false;
        }
        *coeff = 2 - (z % 5);
        return true;
    }
    if (z >= 9) {
        return false;
    }
    *coeff = 4 - z;
    return true;
}

inline void SampleEta(std::array<int32_t, kN>& poly, const uint8_t rhoPrime[64], uint16_t nonce, int eta)
{
    uint8_t seed[66];
    CopyBytes(seed, rhoPrime, 64);
    seed[64] = static_cast<uint8_t>(nonce);
    seed[65] = static_cast<uint8_t>(nonce >> 8);
    uint8_t stream[1024];
    Shake(stream, sizeof(stream), seed, sizeof(seed), 136);
    int count = 0;
    for (size_t i = 0; i < sizeof(stream) && count < kN; ++i) {
        int32_t coeff = 0;
        if (SampleEtaNibble(stream[i] & 0x0f, eta, &coeff) && count < kN) {
            poly[static_cast<size_t>(count++)] = coeff;
        }
        if (SampleEtaNibble(stream[i] >> 4, eta, &coeff) && count < kN) {
            poly[static_cast<size_t>(count++)] = coeff;
        }
    }
}

inline void PackBits(uint8_t* out, const int32_t* poly, int bits, int bias)
{
    FillBytes(out, static_cast<size_t>(bits * 32), 0);
    uint32_t acc = 0;
    int filled = 0;
    int cursor = 0;
    for (int i = 0; i < kN; ++i) {
        acc |= static_cast<uint32_t>(poly[i] + bias) << filled;
        filled += bits;
        while (filled >= 8) {
            out[cursor++] = static_cast<uint8_t>(acc);
            acc >>= 8;
            filled -= 8;
        }
    }
}

inline int32_t UnpackBits(const uint8_t* in, int index, int bits)
{
    const int bit = index * bits;
    uint32_t word = in[bit >> 3];
    word |= uint32_t(in[(bit >> 3) + 1]) << 8;
    word |= uint32_t(in[(bit >> 3) + 2]) << 16;
    return static_cast<int32_t>((word >> (bit & 7)) & ((1u << bits) - 1u));
}
} // namespace mldsa_host_ref

#endif
