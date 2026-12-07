/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "uint256_internal.h"
#include <cstddef>

#ifndef SM2_P_FAST_ADD
#define SM2_P_FAST_ADD 1
#endif
#ifndef SM2_P_FAST_REDUCE
#define SM2_P_FAST_REDUCE 1
#endif
#include "../sm2_p_core.h"

#define CANN_CRYPTO_UINT256_BASELINE_FN
#define CANN_CRYPTO_UINT256_BASELINE_ONE ONE
namespace cann_crypto::math::uint256 {
namespace {
constexpr Uint256 ONE{1};

template <size_t N>
using BaselineWords = std::array<uint32_t, N>;

template <size_t N>
std::array<uint8_t, N * 4> Encode(const std::array<uint32_t, N>& value) noexcept
{
    std::array<uint8_t, N * 4> bytes{};
    for (size_t i = 0; i < N * 4; ++i) {
        bytes[N * 4 - 1 - i] = static_cast<uint8_t>(value[i / 4] >> (8 * (i % 4)));
    }
    return bytes;
}

#include "../uint256_mod_helpers.inc"

} // namespace

Uint256 FromBigEndian(const Bytes32& bytes) noexcept
{
    Uint256 value{};
    for (size_t i = 0; i < bytes.size(); ++i) {
        value[i / 4] |= static_cast<uint32_t>(bytes[bytes.size() - 1 - i]) << (8 * (i % 4));
    }
    return value;
}

Bytes32 ToBigEndian(const Uint256& value) noexcept { return Encode(value); }
Bytes64 ToBigEndian(const Uint512& value) noexcept { return Encode(value); }

#include "../uint256_word_ops.inc"

Uint512 Multiply(const Uint256& a, const Uint256& b) noexcept
{
    Uint512 result{};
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
    return result;
}

#include "../uint256_mod_ops.inc"

Status MultiplyMod(const Uint256& a, const Uint256& b, const Uint256& modulus, Uint256& output) noexcept
{
    return Reduce(Multiply(a, b), modulus, output);
}

Status SquareMod(const Uint256& a, const Uint256& modulus, Uint256& output) noexcept
{
    return MultiplyMod(a, a, modulus, output);
}

} // namespace cann_crypto::math::uint256

#undef CANN_CRYPTO_UINT256_BASELINE_ONE
#undef CANN_CRYPTO_UINT256_BASELINE_FN
