/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once
#include <stdint.h>

#if defined(__NPU_DEVICE__) || defined(CANN_CRYPTO_SM4_ASCEND)
#define SM4_SBOX_INLINE __aicore__ inline
#else
#define SM4_SBOX_INLINE inline
#endif

namespace cann_crypto::sm4 {
// Evaluate four bytes in parallel: each byte holds one lane, and bit planes
// use bit 0 of every lane. All addresses and control flow are public.
constexpr uint32_t LaneBit = 0x01010101U;

template <unsigned Bit>
SM4_SBOX_INLINE uint32_t Plane(uint32_t x)
{
    return (x >> Bit) & LaneBit;
}

// Polynomial basis in GF(16), modulo t^4 + t + 1. Both operands have
// one 4-bit field element in the low nibble of each byte.
SM4_SBOX_INLINE uint32_t Gf16Mul(uint32_t a, uint32_t b)
{
    uint32_t product = 0;
    for (unsigned i = 0; i < 4; ++i) {
        const uint32_t bit = b & LaneBit;
        const uint32_t pair = bit | (bit << 1);
        product ^= a & (pair | (pair << 2));
        const uint32_t carry = Plane<3>(a);
        a = ((a << 1) & 0x0e0e0e0eU) ^ (carry | (carry << 1));
        b >>= 1;
    }
    return product;
}

// Squaring followed by multiplication by delta = t^3 + 1. The
// images of 1,t,t^2,t^3 under this GF(2) map are 9,2,8,6.
SM4_SBOX_INLINE uint32_t Gf16DeltaSquare(uint32_t x)
{
    const auto a = Plane<0>(x), b = Plane<1>(x), c = Plane<2>(x), d = Plane<3>(x);
    return a | ((b ^ d) << 1) | (d << 2) | ((a ^ c) << 3);
}

// Boolean polynomials for z^14 in GF(16), including 0 -> 0.
SM4_SBOX_INLINE uint32_t Gf16Inverse(uint32_t x)
{
    const auto a = Plane<0>(x), b = Plane<1>(x), c = Plane<2>(x), d = Plane<3>(x);
    const auto ab = a & b, ac = a & c, ad = a & d, bc = b & c, bd = b & d;
    const auto bcd = bc & d;
    const auto r0 = a ^ b ^ c ^ d ^ ac ^ bc ^ (ab & c) ^ bcd;
    const auto r1 = ab ^ ac ^ bc ^ d ^ bd ^ (ab & d);
    const auto r2 = ab ^ c ^ ac ^ d ^ ad ^ (ac & d);
    const auto r3 = b ^ c ^ d ^ ad ^ bd ^ (c & d) ^ bcd;
    return r0 | (r1 << 1) | (r2 << 2) | (r3 << 3);
}

// SM4 affine map followed by conversion into the tower basis (a + b*y).
// In the SM4 polynomial basis, t = 0x0c and y = 0xbf. The modulus of
// the degree-2 extension of GF(16) is y^2 + y + (t^3 + 1).
SM4_SBOX_INLINE uint32_t ToSm4Tower(uint32_t x)
{
    const auto p0 = Plane<0>(x), p1 = Plane<1>(x), p2 = Plane<2>(x), p3 = Plane<3>(x);
    const auto p4 = Plane<4>(x), p5 = Plane<5>(x), p6 = Plane<6>(x), p7 = Plane<7>(x);
    const auto r0 = p4 ^ p5 ^ p6 ^ p7;
    const auto r1 = p1 ^ p4 ^ p5 ^ p6;
    const auto r2 = p1 ^ p2 ^ p4 ^ p6 ^ p7;
    const auto r3 = p3 ^ p4;
    const auto r4 = p0 ^ p1 ^ p4 ^ p7;
    const auto r5 = p6;
    const auto r6 = p2 ^ p6 ^ p7;
    const auto r7 = p0 ^ p1 ^ p2 ^ p3 ^ p4 ^ p5 ^ p6;
    return (r0 | (r1 << 1) | (r2 << 2) | (r3 << 3) | (r4 << 4) | (r5 << 5) | (r6 << 6) | (r7 << 7)) ^ 0xafafafafU;
}

// Convert from the tower back to the SM4 polynomial basis and apply
// the second SM4 affine map.
SM4_SBOX_INLINE uint32_t FromSm4Tower(uint32_t x)
{
    const auto p0 = Plane<0>(x), p1 = Plane<1>(x), p2 = Plane<2>(x), p3 = Plane<3>(x);
    const auto p4 = Plane<4>(x), p5 = Plane<5>(x), p6 = Plane<6>(x), p7 = Plane<7>(x);
    const auto r0 = p0 ^ p1 ^ p4 ^ p5;
    const auto r1 = p0 ^ p2 ^ p5 ^ p6;
    const auto r2 = p2 ^ p4;
    const auto r3 = p0 ^ p2 ^ p4 ^ p5 ^ p7;
    const auto r4 = p1 ^ p3 ^ p7;
    const auto r5 = p1 ^ p3 ^ p5;
    const auto r6 = p0 ^ p1 ^ p2;
    const auto r7 = p0 ^ p3 ^ p5;
    return (r0 | (r1 << 1) | (r2 << 2) | (r3 << 3) | (r4 << 4) | (r5 << 5) | (r6 << 6) | (r7 << 7)) ^ 0xd3d3d3d3U;
}

SM4_SBOX_INLINE uint32_t Substitute(uint32_t x)
{
    const uint32_t packed = ToSm4Tower(x);
    const uint32_t a = packed & 0x0f0f0f0fU;
    const uint32_t b = (packed >> 4) & 0x0f0f0f0fU;
    // (a+b*y)^-1 = ((a+b)+b*y) / (a*(a+b) + delta*b^2).
    const uint32_t sum = a ^ b;
    const uint32_t inverseNorm = Gf16Inverse(Gf16Mul(a, sum) ^ Gf16DeltaSquare(b));
    return FromSm4Tower(Gf16Mul(sum, inverseNorm) | (Gf16Mul(b, inverseNorm) << 4));
}
} // namespace cann_crypto::sm4

#undef SM4_SBOX_INLINE
