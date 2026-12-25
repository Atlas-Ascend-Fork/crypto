/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_MLDSA_HOST_REF_KECCAK_HPP
#define CANN_CRYPTO_MLDSA_HOST_REF_KECCAK_HPP

#include <algorithm>
#include <cstdint>
#include <vector>

/* Host 参考实现的字节搬运与 SHAKE。仅用于对照设备公钥/签名，不作为产品 API。 */
namespace mldsa_host_ref {
constexpr int32_t kQ = 8380417;
constexpr int kN = 256;

inline void CopyBytes(uint8_t* dst, const uint8_t* src, size_t n)
{
    if (n == 0) {
        return;
    }
    std::copy(src, src + n, dst);
}

inline void FillBytes(uint8_t* dst, size_t n, uint8_t value) { std::fill(dst, dst + n, value); }

inline uint64_t LoadLe64(const uint8_t* src)
{
    uint64_t value = 0;
    for (int i = 0; i < 8; ++i) {
        value |= static_cast<uint64_t>(src[i]) << (8 * i);
    }
    return value;
}

inline void StoreLe64(uint8_t* dst, uint64_t value)
{
    for (int i = 0; i < 8; ++i) {
        dst[i] = static_cast<uint8_t>(value >> (8 * i));
    }
}

inline int32_t ModQ(int64_t x)
{
    x %= kQ;
    return static_cast<int32_t>(x < 0 ? x + kQ : x);
}

inline const uint64_t* KeccakRoundConstants()
{
    static const uint64_t rc[24] = {
        0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL, 0x8000000080008000ULL,
        0x000000000000808bULL, 0x0000000080000001ULL, 0x8000000080008081ULL, 0x8000000000008009ULL,
        0x000000000000008aULL, 0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
        0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL, 0x8000000000008003ULL,
        0x8000000000008002ULL, 0x8000000000000080ULL, 0x000000000000800aULL, 0x800000008000000aULL,
        0x8000000080008081ULL, 0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL};
    return rc;
}

inline void KeccakTheta(uint64_t state[25])
{
    uint64_t bc[5];
    for (int i = 0; i < 5; ++i) {
        bc[i] = state[i] ^ state[i + 5] ^ state[i + 10] ^ state[i + 15] ^ state[i + 20];
    }
    for (int i = 0; i < 5; ++i) {
        const uint64_t t = bc[(i + 4) % 5] ^ ((bc[(i + 1) % 5] << 1) | (bc[(i + 1) % 5] >> 63));
        for (int j = 0; j < 25; j += 5) {
            state[j + i] ^= t;
        }
    }
}

inline void KeccakRhoPi(uint64_t state[25])
{
    static const int rot[24] = {1,  3,  6,  10, 15, 21, 28, 36, 45, 55, 2,  14,
                                27, 41, 56, 8,  25, 43, 62, 18, 39, 61, 20, 44};
    static const int piln[24] = {10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4, 15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1};
    uint64_t t = state[1];
    for (int i = 0; i < 24; ++i) {
        const int j = piln[i];
        const uint64_t tmp = state[j];
        state[j] = (t << rot[i]) | (t >> (64 - rot[i]));
        t = tmp;
    }
}

inline void KeccakChi(uint64_t state[25])
{
    for (int j = 0; j < 25; j += 5) {
        uint64_t row[5];
        for (int i = 0; i < 5; ++i) {
            row[i] = state[j + i];
        }
        for (int i = 0; i < 5; ++i) {
            state[j + i] ^= (~row[(i + 1) % 5]) & row[(i + 2) % 5];
        }
    }
}

inline void KeccakF1600(uint64_t state[25])
{
    const uint64_t* rc = KeccakRoundConstants();
    for (int round = 0; round < 24; ++round) {
        KeccakTheta(state);
        KeccakRhoPi(state);
        KeccakChi(state);
        state[0] ^= rc[round];
    }
}

inline void ShakeAbsorbFull(uint64_t state[25], const uint8_t* in, size_t& offset, size_t inLen, size_t rate)
{
    while (inLen - offset >= rate) {
        for (size_t i = 0; i < rate / 8; ++i) {
            state[i] ^= LoadLe64(in + offset + i * 8);
        }
        KeccakF1600(state);
        offset += rate;
    }
}

inline void ShakePadAndAbsorb(uint64_t state[25], const uint8_t* in, size_t offset, size_t inLen, size_t rate)
{
    std::vector<uint8_t> block(rate, 0);
    FillBytes(block.data(), rate, 0);
    CopyBytes(block.data(), in + offset, inLen - offset);
    block[inLen - offset] ^= 0x1f;
    block[rate - 1] ^= 0x80;
    for (size_t i = 0; i < rate / 8; ++i) {
        state[i] ^= LoadLe64(block.data() + i * 8);
    }
    KeccakF1600(state);
}

inline void ShakeSqueeze(uint64_t state[25], uint8_t* out, size_t outLen, size_t rate)
{
    size_t produced = 0;
    while (produced < outLen) {
        std::vector<uint8_t> squeeze(rate);
        for (size_t i = 0; i < rate / 8; ++i) {
            StoreLe64(squeeze.data() + i * 8, state[i]);
        }
        const size_t take = outLen - produced < rate ? outLen - produced : rate;
        CopyBytes(out + produced, squeeze.data(), take);
        produced += take;
        if (produced < outLen) {
            KeccakF1600(state);
        }
    }
}

inline void Shake(uint8_t* out, size_t outLen, const uint8_t* in, size_t inLen, size_t rate)
{
    uint64_t state[25] = {};
    size_t offset = 0;
    ShakeAbsorbFull(state, in, offset, inLen, rate);
    ShakePadAndAbsorb(state, in, offset, inLen, rate);
    ShakeSqueeze(state, out, outLen, rate);
}
} // namespace mldsa_host_ref

#endif
