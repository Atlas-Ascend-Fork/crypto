/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef CANN_CRYPTO_SM2_SECRET_MONTGOMERY_H
#define CANN_CRYPTO_SM2_SECRET_MONTGOMERY_H
#include "uint256_device_internal.h"
#include "../sm2_modulus_words.h"
#include "../../../common/device_erase.h"
// Reuses the existing 8x32 representation and raw add/subtract operations.
// Fixed Montgomery loops and fixed exponentiation supplement the public-input
// reference API, whose comparison, division and inverse have variable paths.
#if defined(CANN_CRYPTO_DEVICE_MODEL)
#define SM2_SECRET_FN inline
#define SM2_SECRET_LOOP
#define SM2_SECRET_SMALL_LOOP
#else
#define SM2_SECRET_FN __aicore__ inline __attribute__((always_inline))
#define SM2_SECRET_LOOP _Pragma("clang loop unroll(disable)")
#define SM2_SECRET_SMALL_LOOP _Pragma("clang loop unroll(full)")
#endif
namespace cann_crypto::math::sm2_secret {
namespace raw = uint256::device;
// Preserve the raw 8x32 representation and arithmetic. Owning private values
// erase their limbs on every scope exit, including returned temporary copies.
template <size_t N>
struct SecretWords : raw::Words<N> {
    SM2_SECRET_FN SecretWords() noexcept : raw::Words<N>{} {}
    SM2_SECRET_FN SecretWords(const raw::Words<N>& value) noexcept : raw::Words<N>(value) {}
    SM2_SECRET_FN SecretWords(const SecretWords&) noexcept = default;
    SM2_SECRET_FN SecretWords& operator=(const SecretWords&) noexcept = default;
    SM2_SECRET_FN ~SecretWords() noexcept { cann_crypto::device::Erase(this->limbs); }
};
using Number = SecretWords<8>;
struct Modulus {
    uint32_t order;
};
SM2_SECRET_FN Modulus Prime() { return {0}; }
SM2_SECRET_FN Modulus Order() { return {1}; }
SM2_SECRET_FN Number Value(const Modulus& m)
{
    if (m.order)
        return {{CANN_SM2_N_WORDS}};
    return {{CANN_SM2_P_WORDS}};
}
SM2_SECRET_FN Number RSquared(const Modulus& m)
{
    if (m.order)
        return {
            {0x7c114f20U, 0x901192afU, 0xde6fa2faU, 0x3464504aU, 0x3affe0d4U, 0x620fc84cU, 0xa22b3d3bU, 0x1eb5e412U}};
    return {{0x00000003U, 0x00000002U, 0xffffffffU, 0x00000002U, 0x00000001U, 0x00000001U, 0x00000002U, 0x00000004U}};
}
SM2_SECRET_FN Number MontOne(const Modulus& m)
{
    if (m.order)
        return {
            {0xc62abeddU, 0xac440bf6U, 0xde39fad4U, 0x8dfc2094U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000001U}};
    return {{0x00000001U, 0x00000000U, 0xffffffffU, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000001U}};
}
SM2_SECRET_FN uint32_t NegativeInverse(const Modulus& m) { return m.order ? 1916078453U : 1U; }
SM2_SECRET_FN Number One() { return raw::One(); }
SM2_SECRET_FN uint32_t ZeroBit(const Number& a) { return static_cast<uint32_t>(raw::IsZero(a)); }
SM2_SECRET_FN Number Select(uint32_t bit, const Number& yes, const Number& no)
{
    Number out{};
    const uint32_t mask = 0U - bit;
    SM2_SECRET_SMALL_LOOP for (uint32_t j = 0; j < 8; ++j) out[j] = (yes[j] & mask) | (no[j] & ~mask);
    return out;
}
SM2_SECRET_FN uint32_t EqualBit(const Number& a, const Number& b)
{
    Number diff{};
    SM2_SECRET_SMALL_LOOP for (uint32_t j = 0; j < 8; ++j) diff[j] = a[j] ^ b[j];
    return ZeroBit(diff);
}
SM2_SECRET_FN Number Difference(const Number& a, const Number& b, uint32_t& borrow)
{
    Number out{};
    borrow = raw::Subtract(a, b, out);
    return out;
}
SM2_SECRET_FN uint32_t LessBit(const Number& a, const Number& b)
{
    uint32_t borrow;
    Difference(a, b, borrow);
    return borrow;
}
SM2_SECRET_FN Number Canonical(const Number& a, const Modulus& m)
{
    uint32_t borrow;
    const auto reduced = Difference(a, Value(m), borrow);
    return Select(borrow, a, reduced);
}
SM2_SECRET_FN Number Add(const Number& a, const Number& b, const Modulus& m)
{
    Number sum{};
    const auto carry = raw::Add(a, b, sum);
    uint32_t borrow;
    const auto reduced = Difference(sum, Value(m), borrow);
    return Select(carry | (borrow ^ 1U), reduced, sum);
}
SM2_SECRET_FN Number Subtract(const Number& a, const Number& b, const Modulus& m)
{
    uint32_t borrow;
    const auto difference = Difference(a, b, borrow);
    Number corrected{};
    raw::Add(difference, Value(m), corrected);
    return Select(borrow, corrected, difference);
}
SM2_SECRET_FN Number Multiply(const Number& a, const Number& b, const Modulus& m)
{
    const auto modulus = Value(m);
    SecretWords<16> product{};
    raw::MultiplyInto(a, b, product);
    // REDC radix 2^16, R=2^256. Keep the established 8x32 storage and
    // full product; only reduction digits use 16 bits. Every multiply-add
    // is <=(B-1)^2+2*(B-1)=2^32-1, so no wide multiply-add is required.
    alignas(32) volatile uint32_t work[40];
    cann_crypto::device::EraseOnExit<decltype(work)> eraseWork(work);
    SM2_SECRET_SMALL_LOOP for (uint32_t j = 0; j < 40; ++j) work[j] =
        j < 32 ? ((product[j / 2] >> (16 * (j % 2))) & 65535U) : 0;
    SM2_SECRET_SMALL_LOOP for (uint32_t i = 0; i < 16; ++i)
    {
        const uint32_t factor = (work[i] * NegativeInverse(m)) & 65535U;
        uint32_t carry = 0;
        SM2_SECRET_SMALL_LOOP for (uint32_t j = 0; j < 16; ++j)
        {
            const uint32_t digit = (modulus[j / 2] >> (16 * (j % 2))) & 65535U;
            const uint32_t sum = factor * digit + work[i + j] + carry;
            work[i + j] = sum & 65535U;
            carry = sum >> 16;
        }
        SM2_SECRET_SMALL_LOOP for (uint32_t j = 0; j < 33; ++j)
        {
            const uint32_t mask = 0U - uint32_t(j >= i + 16);
            const uint32_t sum = work[j] + (carry & mask);
            work[j] = sum & 65535U;
            carry = ((sum >> 16) & mask) | (carry & ~mask);
        }
    }
    Number out{};
    SM2_SECRET_SMALL_LOOP for (uint32_t j = 0; j < 8; ++j) out[j] = work[16 + 2 * j] | (work[17 + 2 * j] << 16);
    uint32_t borrow;
    const auto reduced = Difference(out, modulus, borrow);
    return Select(work[32] | (borrow ^ 1U), reduced, out);
}
SM2_SECRET_FN Number Encode(const Number& a, const Modulus& m) { return Multiply(Canonical(a, m), RSquared(m), m); }
SM2_SECRET_FN Number Decode(const Number& a, const Modulus& m) { return Multiply(a, One(), m); }
SM2_SECRET_FN Number Inverse(const Number& a, const Modulus& m)
{
    uint32_t borrow;
    const auto exponent = Difference(Value(m), Number{{2}}, borrow);
    auto result = MontOne(m);
    SM2_SECRET_LOOP for (uint32_t bit = 256; bit-- > 0;)
    {
        result = Multiply(result, result, m);
        const auto product = Multiply(result, a, m);
        result = Select((exponent[bit / 32] >> (bit % 32)) & 1U, product, result);
    }
    return result;
}
template <class Reader>
SM2_SECRET_FN Number Read(const Reader& bytes, uint32_t offset)
{
    Number out{};
    SM2_SECRET_SMALL_LOOP for (uint32_t j = 0; j < 32; ++j) out[(31 - j) / 4] |= uint32_t(bytes.GetValue(offset + j))
                                                                                 << (8 * ((31 - j) % 4));
    return out;
}
SM2_SECRET_FN uint8_t Byte(const Number& number, uint32_t index)
{
    const uint32_t at = 31 - index;
    return static_cast<uint8_t>(number[at / 4] >> (8 * (at % 4)));
}
} // namespace cann_crypto::math::sm2_secret
#endif
