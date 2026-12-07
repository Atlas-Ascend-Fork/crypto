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

CANN_CRYPTO_UINT256_BASELINE_FN Status Reduce(const Uint256& value, const Uint256& modulus, Uint256& output) noexcept
{
    if (IsZero(modulus)) {
        return Status::InvalidModulus;
    }
#if SM2_P_FAST_REDUCE
    if (sm2_p::IsPrime(modulus)) {
        output = sm2_p::Canonical(value, modulus);
        return Status::Success;
    }
#endif
    output = Remainder(value, modulus);
    return Status::Success;
}

CANN_CRYPTO_UINT256_BASELINE_FN Status Reduce(const Uint512& value, const Uint256& modulus, Uint256& output) noexcept
{
    if (IsZero(modulus)) {
        return Status::InvalidModulus;
    }
#if SM2_P_FAST_REDUCE
    if (sm2_p::IsPrime(modulus)) {
        output = sm2_p::Reduce(value, modulus);
        return Status::Success;
    }
#endif
    output = Remainder(value, modulus);
    return Status::Success;
}

CANN_CRYPTO_UINT256_BASELINE_FN Status
AddMod(const Uint256& a, const Uint256& b, const Uint256& modulus, Uint256& output) noexcept
{
    if (IsZero(modulus)) {
        return Status::InvalidModulus;
    }
#if SM2_P_FAST_ADD
    if (sm2_p::IsPrime(modulus)) {
        output = AddCanonical(sm2_p::Canonical(a, modulus), sm2_p::Canonical(b, modulus), modulus);
        return Status::Success;
    }
#endif
    output = AddCanonical(Remainder(a, modulus), Remainder(b, modulus), modulus);
    return Status::Success;
}

CANN_CRYPTO_UINT256_BASELINE_FN Status
SubtractMod(const Uint256& a, const Uint256& b, const Uint256& modulus, Uint256& output) noexcept
{
    if (IsZero(modulus)) {
        return Status::InvalidModulus;
    }
#if SM2_P_FAST_ADD
    if (sm2_p::IsPrime(modulus)) {
        output = SubtractCanonical(sm2_p::Canonical(a, modulus), sm2_p::Canonical(b, modulus), modulus);
        return Status::Success;
    }
#endif
    output = SubtractCanonical(Remainder(a, modulus), Remainder(b, modulus), modulus);
    return Status::Success;
}

CANN_CRYPTO_UINT256_BASELINE_FN Status InverseMod(const Uint256& a, const Uint256& modulus, Uint256& output) noexcept
{
    if ((modulus[0] & 1U) == 0 || Compare(modulus, CANN_CRYPTO_UINT256_BASELINE_ONE) <= 0) {
        return Status::InvalidModulus;
    }
    Uint256 u = Remainder(a, modulus);
    Uint256 v = modulus;
    Uint256 x = CANN_CRYPTO_UINT256_BASELINE_ONE;
    Uint256 y{};
    // Invariants: u == a*x (mod modulus), v == a*y (mod modulus).
    // Each subtraction strictly decreases the larger positive operand.
    while (!IsZero(u) && !IsZero(v)) {
        if (u == CANN_CRYPTO_UINT256_BASELINE_ONE) {
            output = x;
            return Status::Success;
        }
        if (v == CANN_CRYPTO_UINT256_BASELINE_ONE) {
            output = y;
            return Status::Success;
        }
        while ((u[0] & 1U) == 0) {
            ShiftRight(u);
            HalfCoefficient(x, modulus);
        }
        while ((v[0] & 1U) == 0) {
            ShiftRight(v);
            HalfCoefficient(y, modulus);
        }
        if (Compare(u, v) >= 0) {
            Subtract(u, v, u);
            x = SubtractCanonical(x, y, modulus);
        } else {
            Subtract(v, u, v);
            y = SubtractCanonical(y, x, modulus);
        }
    }
    // Equal odd operands may become (0, 1) or (1, 0) in the final subtraction.
    if (u == CANN_CRYPTO_UINT256_BASELINE_ONE || v == CANN_CRYPTO_UINT256_BASELINE_ONE) {
        output = u == CANN_CRYPTO_UINT256_BASELINE_ONE ? x : y;
        return Status::Success;
    }
    return Status::NotInvertible;
}
