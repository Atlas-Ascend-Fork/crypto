/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef CANN_CRYPTO_UINT256_INTERNAL_H
#define CANN_CRYPTO_UINT256_INTERNAL_H

#include <array>
#include <cstdint>

namespace cann_crypto::math::uint256 {

// Internal, variable-time CPU reference. Not a stable ABI or a secret-key implementation.
// Limbs are least-significant first; external byte arrays are big-endian.
using Uint256 = std::array<uint32_t, 8>;
using Uint512 = std::array<uint32_t, 16>;
using Bytes32 = std::array<uint8_t, 32>;
using Bytes64 = std::array<uint8_t, 64>;

enum class Status : uint32_t { Success, InvalidModulus, NotInvertible };

Uint256 FromBigEndian(const Bytes32& bytes) noexcept;
Bytes32 ToBigEndian(const Uint256& value) noexcept;
Bytes64 ToBigEndian(const Uint512& value) noexcept;
bool IsZero(const Uint256& value) noexcept;
int Compare(const Uint256& a, const Uint256& b) noexcept; // -1, 0, or 1

// Low 256 bits plus carry/borrow (0 or 1). Output may alias either input.
uint32_t Add(const Uint256& a, const Uint256& b, Uint256& output) noexcept;
uint32_t Subtract(const Uint256& a, const Uint256& b, Uint256& output) noexcept;
Uint512 Multiply(const Uint256& a, const Uint256& b) noexcept;

// All modular inputs may be noncanonical. Successful outputs are in [0, modulus).
// Zero modulus is invalid. Modulus 1 is supported except by InverseMod.
// Output may alias any Uint256 input, including modulus; errors preserve output.
Status Reduce(const Uint256& value, const Uint256& modulus, Uint256& output) noexcept;
Status Reduce(const Uint512& value, const Uint256& modulus, Uint256& output) noexcept;
Status AddMod(const Uint256& a, const Uint256& b, const Uint256& modulus, Uint256& output) noexcept;
Status SubtractMod(const Uint256& a, const Uint256& b, const Uint256& modulus, Uint256& output) noexcept;
Status MultiplyMod(const Uint256& a, const Uint256& b, const Uint256& modulus, Uint256& output) noexcept;
Status SquareMod(const Uint256& a, const Uint256& modulus, Uint256& output) noexcept;
// Binary extended GCD: accepts odd moduli > 1, including composites.
// Returns NotInvertible when gcd(a, modulus) != 1. Even moduli are InvalidModulus.
Status InverseMod(const Uint256& a, const Uint256& modulus, Uint256& output) noexcept;

} // namespace cann_crypto::math::uint256
#endif
