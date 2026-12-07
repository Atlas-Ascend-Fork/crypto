/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// P1: independently derived from B^8 = B^7 + B^3 - B^2 + 1 (mod p).
// Variable-time arithmetic for public verification data; see docs in the delivery.
#ifndef CANN_CRYPTO_SM2_P_CORE_H
#define CANN_CRYPTO_SM2_P_CORE_H
#ifndef SM2_P_INLINE
#define SM2_P_INLINE inline
#endif
namespace cann_crypto::math::sm2_p {
template <class W>
SM2_P_INLINE bool IsPrime(const W& p) noexcept
{
    return p[0] == 0xffffffffU && p[1] == 0xffffffffU && p[2] == 0U && p[3] == 0xffffffffU && p[4] == 0xffffffffU &&
           p[5] == 0xffffffffU && p[6] == 0xffffffffU && p[7] == 0xfffffffeU;
}
// Full 256-bit input. Since 2^256 < 2p, one subtraction suffices.
template <class W>
SM2_P_INLINE W Canonical(W a, const W& p) noexcept
{
    bool ge = true;
    for (int i = 7; i >= 0; --i) {
        if (a[i] != p[i]) {
            ge = a[i] > p[i];
            break;
        }
    }
    if (ge) {
        uint64_t borrow = 0;
        for (int i = 0; i < 8; ++i) {
            uint64_t q = static_cast<uint64_t>(p[i]) + borrow;
            uint64_t v = a[i];
            a[i] = static_cast<uint32_t>(v - q);
            borrow = v < q;
        }
    }
    return a;
}
// Full 512-bit input, not only products of canonical field elements.
// Signed coefficients avoid silently discarding negative terms of the identity.
template <class W, class D>
SM2_P_INLINE W Reduce(const D& a, const W& p) noexcept
{
    int64_t t[16]{};
    for (int i = 0; i < 16; ++i)
        t[i] = a[i];
    for (int i = 15; i >= 8; --i) {
        int64_t h = t[i];
        t[i] = 0;
        t[i - 1] += h;
        t[i - 5] += h;
        t[i - 6] -= h;
        t[i - 8] += h;
    }
    int64_t carry = 0;
    do {
        // Fold the previous normalization's signed 257th+ bits.
        t[7] += carry;
        t[3] += carry;
        t[2] -= carry;
        t[0] += carry;
        carry = 0;
        for (int i = 0; i < 8; ++i) {
            int64_t v = t[i] + carry;
            // C++ division truncates toward zero; explicitly compute floor(v/B).
            carry = v / 0x100000000LL;
            int64_t rem = v % 0x100000000LL;
            if (rem < 0) {
                rem += 0x100000000LL;
                --carry;
            }
            t[i] = rem;
        }
    } while (carry != 0);
    W out{};
    for (int i = 0; i < 8; ++i)
        out[i] = static_cast<uint32_t>(t[i]);
    return Canonical(out, p);
}
} // namespace cann_crypto::math::sm2_p
#endif
