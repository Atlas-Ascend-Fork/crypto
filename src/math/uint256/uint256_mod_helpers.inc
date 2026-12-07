/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Shared scalar uint256 definitions; included in the backend namespace.

// Inputs are canonical. The mathematical sum is < 2*modulus, even if it carries.
CANN_CRYPTO_UINT256_BASELINE_FN Uint256
AddCanonical(const Uint256& a, const Uint256& b, const Uint256& modulus) noexcept
{
    Uint256 result{};
    const uint32_t carry = Add(a, b, result);
    if (carry != 0 || Compare(result, modulus) >= 0) {
        Subtract(result, modulus, result);
    }
    return result;
}

CANN_CRYPTO_UINT256_BASELINE_FN Uint256
SubtractCanonical(const Uint256& a, const Uint256& b, const Uint256& modulus) noexcept
{
    Uint256 result{};
    if (Subtract(a, b, result) != 0) {
        Add(result, modulus, result);
    }
    return result;
}

// Long division invariant: remainder < modulus before each incoming bit.
// The temporary 257th bit is kept explicitly; dropping it corrupts large moduli.
template <size_t N>
CANN_CRYPTO_UINT256_BASELINE_FN Uint256 Remainder(const BaselineWords<N>& value, const Uint256& modulus) noexcept
{
    Uint256 remainder{};
    for (size_t bit = N * 32; bit-- > 0;) {
        uint32_t carry = (value[bit / 32] >> (bit % 32)) & 1U;
        for (auto& limb : remainder) {
            const uint32_t next = limb >> 31;
            limb = (limb << 1) | carry;
            carry = next;
        }
        if (carry != 0 || Compare(remainder, modulus) >= 0) {
            Subtract(remainder, modulus, remainder);
        }
    }
    return remainder;
}

CANN_CRYPTO_UINT256_BASELINE_FN void ShiftRight(Uint256& value, uint32_t highBit = 0) noexcept
{
    for (size_t i = value.size(); i-- > 0;) {
        const uint32_t next = value[i] & 1U;
        value[i] = (value[i] >> 1) | (highBit << 31);
        highBit = next;
    }
}

// Division by 2 in an odd-modulus ring; preserve carry from x + modulus.
CANN_CRYPTO_UINT256_BASELINE_FN void HalfCoefficient(Uint256& x, const Uint256& modulus) noexcept
{
    uint32_t carry = 0;
    if ((x[0] & 1U) != 0) {
        carry = Add(x, modulus, x);
    }
    ShiftRight(x, carry);
}
