/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef CANN_CRYPTO_UINT256_DEVICE_INTERNAL_H
#define CANN_CRYPTO_UINT256_DEVICE_INTERNAL_H
#include "../../../common/device_qualifiers.h"
#ifndef SM2_P_FAST_ADD
#define SM2_P_FAST_ADD 1
#endif
#ifndef SM2_P_FAST_REDUCE
#define SM2_P_FAST_REDUCE 1
#endif
#define SM2_P_INLINE CANN_CRYPTO_DEVICE_INLINE
#include "../sm2_p_core.h"

#define CANN_CRYPTO_UINT256_BASELINE_FN CANN_CRYPTO_DEVICE_INLINE
#define CANN_CRYPTO_UINT256_BASELINE_ONE One()
namespace cann_crypto::math::uint256::device {
// Internal scalar correctness baseline; eight limbs, least-significant first.
// Raw integers, not reduction modulo SM2 p or n. Output may alias either input.
CANN_CRYPTO_DEVICE_INLINE uint32_t Add(const uint32_t* a, const uint32_t* b, uint32_t* output)
{
    uint64_t carry = 0;
    for (uint32_t i = 0; i < 8; ++i) {
        const uint64_t sum = static_cast<uint64_t>(a[i]) + b[i] + carry;
        output[i] = static_cast<uint32_t>(sum);
        carry = sum >> 32;
    }
    return static_cast<uint32_t>(carry);
}
CANN_CRYPTO_DEVICE_INLINE uint32_t Subtract(const uint32_t* a, const uint32_t* b, uint32_t* output)
{
    uint64_t borrow = 0;
    for (uint32_t i = 0; i < 8; ++i) {
        const uint64_t left = a[i];
        const uint64_t right = static_cast<uint64_t>(b[i]) + borrow;
        output[i] = static_cast<uint32_t>(left - right);
        borrow = left < right ? 1 : 0;
    }
    return static_cast<uint32_t>(borrow);
}

// Fixed-size POD storage avoids standard-library calls in AI Core code.
template <size_t N>
struct Words {
    uint32_t limbs[N];
    CANN_CRYPTO_DEVICE_INLINE uint32_t& operator[](size_t i) { return limbs[i]; }
    CANN_CRYPTO_DEVICE_INLINE const uint32_t& operator[](size_t i) const { return limbs[i]; }
    CANN_CRYPTO_DEVICE_INLINE size_t size() const { return N; }
    CANN_CRYPTO_DEVICE_INLINE uint32_t* begin() { return limbs; }
    CANN_CRYPTO_DEVICE_INLINE uint32_t* end() { return limbs + N; }
    CANN_CRYPTO_DEVICE_INLINE const uint32_t* begin() const { return limbs; }
    CANN_CRYPTO_DEVICE_INLINE const uint32_t* end() const { return limbs + N; }
};
template <size_t N>
CANN_CRYPTO_DEVICE_INLINE bool operator==(const Words<N>& a, const Words<N>& b)
{
    for (size_t i = 0; i < N; ++i)
        if (a[i] != b[i])
            return false;
    return true;
}
using Uint256 = Words<8>;
using Uint512 = Words<16>;
template <size_t N>
using BaselineWords = Words<N>;
enum class Status : uint32_t { Success, InvalidModulus, NotInvertible };
CANN_CRYPTO_DEVICE_INLINE bool IsZero(const Uint256& value) noexcept;
CANN_CRYPTO_DEVICE_INLINE int Compare(const Uint256& a, const Uint256& b) noexcept;
CANN_CRYPTO_DEVICE_INLINE uint32_t Add(const Uint256& a, const Uint256& b, Uint256& out) noexcept;
CANN_CRYPTO_DEVICE_INLINE uint32_t Subtract(const Uint256& a, const Uint256& b, Uint256& out) noexcept;
CANN_CRYPTO_DEVICE_INLINE Uint256 One() { return {{1}}; }
#include "../uint256_mod_helpers.inc"

#include "../uint256_word_ops.inc"

// The destination is distinct from both inputs. Private callers can supply
// an owning, erasing buffer without an unprotected returned-product copy.
CANN_CRYPTO_DEVICE_INLINE void MultiplyInto(const Uint256& a, const Uint256& b, Uint512& result) noexcept
{
    for (size_t i = 0; i < result.size(); ++i)
        result[i] = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        uint64_t carry = 0;
        for (size_t j = 0; j < b.size(); ++j) {
            // Maximum is (2^32-1)^2 + 2*(2^32-1) = 2^64-1.
            const uint64_t sum = static_cast<uint64_t>(a[i]) * b[j] + result[i + j] + carry;
            result[i + j] = static_cast<uint32_t>(sum);
            carry = sum >> 32;
        }
        result[i + b.size()] = static_cast<uint32_t>(carry);
    }
}

CANN_CRYPTO_DEVICE_INLINE Uint512 Multiply(const Uint256& a, const Uint256& b) noexcept
{
    Uint512 result{};
    MultiplyInto(a, b, result);
    return result;
}

#include "../uint256_mod_ops.inc"

CANN_CRYPTO_DEVICE_INLINE Status
MultiplyMod(const Uint256& a, const Uint256& b, const Uint256& modulus, Uint256& output) noexcept
{
    return Reduce(Multiply(a, b), modulus, output);
}

CANN_CRYPTO_DEVICE_INLINE Status SquareMod(const Uint256& a, const Uint256& modulus, Uint256& output) noexcept
{
    return MultiplyMod(a, a, modulus, output);
}

} // namespace cann_crypto::math::uint256::device

#undef CANN_CRYPTO_UINT256_BASELINE_ONE
#undef CANN_CRYPTO_UINT256_BASELINE_FN
#endif
