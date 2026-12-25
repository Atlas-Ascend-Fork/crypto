/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_MLDSA_DEVICE_KECCAK_HPP
#define CANN_CRYPTO_MLDSA_DEVICE_KECCAK_HPP

#include <algorithm>
#include <cstdint>
#include "pqc_host_bytes.hpp"

/* Host 侧 SHAKE256：供 KeyGen 种子展开与公钥哈希。实现按 theta/rho-pi/chi 拆步。 */
inline void DsaKeccakTheta(uint64_t state[25])
{
    uint64_t column[5];
    for (int x = 0; x < 5; ++x) {
        column[x] = state[x] ^ state[x + 5] ^ state[x + 10] ^ state[x + 15] ^ state[x + 20];
    }
    for (int x = 0; x < 5; ++x) {
        const uint64_t mix = column[(x + 4) % 5] ^ ((column[(x + 1) % 5] << 1) | (column[(x + 1) % 5] >> 63));
        for (int y = 0; y < 5; ++y) {
            state[y * 5 + x] ^= mix;
        }
    }
}

inline void DsaKeccakRhoPi(uint64_t state[25])
{
    static const int kRot[24] = {1,  3,  6,  10, 15, 21, 28, 36, 45, 55, 2,  14,
                                 27, 41, 56, 8,  25, 43, 62, 18, 39, 61, 20, 44};
    static const int kPi[24] = {10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4, 15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1};
    uint64_t t = state[1];
    for (int i = 0; i < 24; ++i) {
        const int j = kPi[i];
        const uint64_t tmp = state[j];
        state[j] = (t << kRot[i]) | (t >> (64 - kRot[i]));
        t = tmp;
    }
}

inline void DsaKeccakChiIota(uint64_t state[25], int round)
{
    static const uint64_t kRc[24] = {
        0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL, 0x8000000080008000ULL,
        0x000000000000808bULL, 0x0000000080000001ULL, 0x8000000080008081ULL, 0x8000000000008009ULL,
        0x000000000000008aULL, 0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
        0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL, 0x8000000000008003ULL,
        0x8000000000008002ULL, 0x8000000000000080ULL, 0x000000000000800aULL, 0x800000008000000aULL,
        0x8000000080008081ULL, 0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL};
    for (int j = 0; j < 25; j += 5) {
        uint64_t row[5];
        for (int i = 0; i < 5; ++i) {
            row[i] = state[j + i];
        }
        for (int i = 0; i < 5; ++i) {
            state[j + i] ^= (~row[(i + 1) % 5]) & row[(i + 2) % 5];
        }
    }
    state[0] ^= kRc[round];
}

inline void KeccakF1600(uint64_t state[25])
{
    for (int round = 0; round < 24; ++round) {
        DsaKeccakTheta(state);
        DsaKeccakRhoPi(state);
        DsaKeccakChiIota(state, round);
    }
}

inline void DsaShakeAbsorb(uint64_t state[25], const uint8_t* in, size_t inLen, size_t* offset)
{
    while (inLen - *offset >= 136) {
        for (int i = 0; i < 17; ++i) {
            state[i] ^= PqcLoadLe64(in + *offset + static_cast<size_t>(i) * 8);
        }
        KeccakF1600(state);
        *offset += 136;
    }
}

inline void DsaShakePad(uint64_t state[25], const uint8_t* in, size_t inLen, size_t offset)
{
    uint8_t block[136];
    PqcFillBytes(block, sizeof(block), 0);
    PqcCopyBytes(block, in + offset, inLen - offset);
    block[inLen - offset] ^= 0x1f;
    block[135] ^= 0x80;
    for (int i = 0; i < 17; ++i) {
        state[i] ^= PqcLoadLe64(block + static_cast<size_t>(i) * 8);
    }
    KeccakF1600(state);
}

inline void DsaShakeSqueeze(uint64_t state[25], uint8_t* out, size_t outLen)
{
    size_t produced = 0;
    while (produced < outLen) {
        uint8_t squeeze[136];
        for (int i = 0; i < 17; ++i) {
            PqcStoreLe64(squeeze + static_cast<size_t>(i) * 8, state[i]);
        }
        const size_t take = std::min(outLen - produced, sizeof(squeeze));
        PqcCopyBytes(out + produced, squeeze, take);
        produced += take;
        if (produced < outLen) {
            KeccakF1600(state);
        }
    }
}

inline void Shake256(uint8_t* out, size_t outLen, const uint8_t* in, size_t inLen)
{
    uint64_t state[25] = {};
    size_t offset = 0;
    DsaShakeAbsorb(state, in, inLen, &offset);
    DsaShakePad(state, in, inLen, offset);
    DsaShakeSqueeze(state, out, outLen);
}

#endif
