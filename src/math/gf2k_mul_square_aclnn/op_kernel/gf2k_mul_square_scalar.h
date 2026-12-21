/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GF2K_MUL_SQUARE_SCALAR_H
#define GF2K_MUL_SQUARE_SCALAR_H

#include <cstdint>

#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__) || defined(__DAV_C220__) || defined(__DAV_C220_VEC__) || \
    defined(__CCE__) || defined(__AICORE__) || defined(__aicore__)
#define GF2K_SCALAR_INLINE __aicore__ inline __attribute__((always_inline))
#else
#define GF2K_SCALAR_INLINE inline
#endif

namespace Gf2kScalar {

GF2K_SCALAR_INLINE uint8_t Mul8Mod11B(uint8_t a, uint8_t b)
{
    const uint32_t a0 = a & 0x49U;
    const uint32_t a1 = a & 0x92U;
    const uint32_t a2 = a & 0x24U;
    const uint32_t b0 = b & 0x49U;
    const uint32_t b1 = b & 0x92U;
    const uint32_t b2 = b & 0x24U;
    const uint32_t p0 = ((a0 * b0) ^ (a1 * b2) ^ (a2 * b1)) & 0x1249U;
    const uint32_t p1 = ((a0 * b1) ^ (a1 * b0) ^ (a2 * b2)) & 0x2492U;
    const uint32_t p2 = ((a0 * b2) ^ (a1 * b1) ^ (a2 * b0)) & 0x4924U;
    const uint32_t prod = p0 | p1 | p2;
    const uint32_t h = prod >> 8U;
    const uint32_t u = h ^ (h << 1U);
    const uint32_t v = u ^ (u << 3U);
    const uint32_t vh = u >> 5U;
    const uint32_t w = vh ^ (vh << 1U);
    const uint32_t ww = w ^ (w << 3U);
    return static_cast<uint8_t>((prod ^ v ^ ww) & 0xFFU);
}

GF2K_SCALAR_INLINE uint8_t Square8Mod11B(uint8_t a)
{
    const uint32_t v = static_cast<uint32_t>(a);
    const uint32_t a0 = (v >> 0U) & 1U;
    const uint32_t a1 = (v >> 1U) & 1U;
    const uint32_t a2 = (v >> 2U) & 1U;
    const uint32_t a3 = (v >> 3U) & 1U;
    const uint32_t a4 = (v >> 4U) & 1U;
    const uint32_t a5 = (v >> 5U) & 1U;
    const uint32_t a6 = (v >> 6U) & 1U;
    const uint32_t a7 = (v >> 7U) & 1U;
    const uint32_t t46 = a4 ^ a6;
    const uint32_t c7 = a6 ^ a7;
    const uint32_t c5 = a5 ^ a6;
    const uint32_t c2 = a1 ^ a5;
    const uint32_t c6 = a3 ^ a5;
    const uint32_t c0 = a0 ^ t46;
    const uint32_t c1 = t46 ^ a7;
    const uint32_t c3 = c1 ^ a5;
    const uint32_t c4 = a2 ^ a4 ^ a7;
    return static_cast<uint8_t>(
        (c0 << 0U) | (c1 << 1U) | (c2 << 2U) | (c3 << 3U) | (c4 << 4U) | (c5 << 5U) | (c6 << 6U) | (c7 << 7U));
}

GF2K_SCALAR_INLINE void Square128Mod87(uint64_t a0, uint64_t a1, uint64_t& c0, uint64_t& c1)
{
    const uint64_t t = a1 >> 61U;
    const uint64_t a127 = a1 >> 63U;
    const uint64_t wrapE = (t << 1U) ^ (t << 4U) ^ (a127 * 3ULL);
    const uint64_t wrapO = t ^ ((t << 1U) & 7ULL) ^ a127;

    uint64_t x = a0 ^ a1 ^ (a1 << 1U) ^ wrapE;
    uint64_t y = a1 ^ (a1 << 3U) ^ wrapO;

    uint64_t d = ((x >> 1U) ^ y) & 0x5555555555555555ULL;
    y ^= d;
    x ^= (d << 1U);
    d = ((x >> 2U) ^ y) & 0x3333333333333333ULL;
    y ^= d;
    x ^= (d << 2U);
    d = ((x >> 4U) ^ y) & 0x0F0F0F0F0F0F0F0FULL;
    y ^= d;
    x ^= (d << 4U);
    d = ((x >> 8U) ^ y) & 0x00FF00FF00FF00FFULL;
    y ^= d;
    x ^= (d << 8U);
    d = ((x >> 16U) ^ y) & 0x0000FFFF0000FFFFULL;
    y ^= d;
    x ^= (d << 16U);

    c0 = static_cast<uint64_t>(static_cast<uint32_t>(x)) | (y << 32U);
    c1 = (x >> 32U) | ((y >> 32U) << 32U);
}

GF2K_SCALAR_INLINE void Mul128Mod87WordStep(uint64_t bWord, uint64_t& a0, uint64_t& a1, uint64_t& z0, uint64_t& z1)
{
    for (uint32_t i = 0U; i < 64U; ++i) {
        const uint64_t mask = 0ULL - ((bWord >> i) & 1ULL);
        z0 ^= a0 & mask;
        z1 ^= a1 & mask;
        const uint64_t hi = a1 >> 63U;
        a1 = (a1 << 1U) | (a0 >> 63U);
        a0 = (a0 << 1U) ^ ((hi != 0ULL) ? 0x87ULL : 0ULL);
    }
}

GF2K_SCALAR_INLINE void Mul128Mod87(uint64_t a0, uint64_t a1, uint64_t b0, uint64_t b1, uint64_t& z0, uint64_t& z1)
{
    z0 = 0ULL;
    z1 = 0ULL;
    Mul128Mod87WordStep(b0, a0, a1, z0, z1);
    Mul128Mod87WordStep(b1, a0, a1, z0, z1);
}

} // namespace Gf2kScalar

#undef GF2K_SCALAR_INLINE

#endif
