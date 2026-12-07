/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef CANN_CRYPTO_EC256_INTERNAL_H
#define CANN_CRYPTO_EC256_INTERNAL_H

#include "uint256_internal.h"

namespace cann_crypto::math::ec256 {
using uint256::Uint256;

// Internal variable-time CPU reference for y^2 = x^3 + a*x + b.
// Caller must supply a known prime p > 3. Primality is not tested here.
#include "ec256_affine_types.inc"
struct JacobianPoint {
    Uint256 x{1};
    Uint256 y{1};
    Uint256 z{}; // Canonical infinity is (1, 1, 0); finite: x/Z^2, y/Z^3.
};
enum class Status : uint32_t { Success, InvalidCurve, InvalidPoint, ArithmeticError };

// Checks odd p > 3, canonical coefficients, and nonzero discriminant; not primality.
bool IsValidCurve(const Curve& curve) noexcept;
// Coordinates must be canonical (< p); off-curve or malformed infinity returns false.
bool IsOnCurve(const Curve& curve, const AffinePoint& point) noexcept;
bool IsOnCurve(const Curve& curve, const JacobianPoint& point) noexcept;

// All operations validate curve and input points. Errors preserve output.
// Output may alias an input of the same point type; no dynamic allocation.
Status ToJacobian(const Curve& curve, const AffinePoint& point, JacobianPoint& output) noexcept;
Status ToAffine(const Curve& curve, const JacobianPoint& point, AffinePoint& output) noexcept;
Status Negate(const Curve& curve, const AffinePoint& point, AffinePoint& output) noexcept;
Status Negate(const Curve& curve, const JacobianPoint& point, JacobianPoint& output) noexcept;
Status Double(const Curve& curve, const AffinePoint& point, AffinePoint& output) noexcept;
Status Double(const Curve& curve, const JacobianPoint& point, JacobianPoint& output) noexcept;
Status Add(const Curve& curve, const AffinePoint& a, const AffinePoint& b, AffinePoint& output) noexcept;
Status Add(const Curve& curve, const JacobianPoint& a, const JacobianPoint& b, JacobianPoint& output) noexcept;
// Full unsigned 256-bit scalar, not reduced modulo a group order.
// Branches depend on scalar bits: suitable for public verification/reference work only.
Status ScalarMultiply(
    const Curve& curve, const AffinePoint& point, const Uint256& scalar, AffinePoint& output) noexcept;
Status ScalarMultiply(
    const Curve& curve, const JacobianPoint& point, const Uint256& scalar, JacobianPoint& output) noexcept;
} // namespace cann_crypto::math::ec256
#endif
