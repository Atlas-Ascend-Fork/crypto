/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef CANN_CRYPTO_EC256_DEVICE_INTERNAL_H
#define CANN_CRYPTO_EC256_DEVICE_INTERNAL_H
#include "../../uint256/op_kernel/uint256_device_internal.h"
#define CANN_CRYPTO_EC256_BASELINE_FN CANN_CRYPTO_DEVICE_INLINE
#define CANN_CRYPTO_EC256_POINT_FN CANN_CRYPTO_DEVICE_INLINE __attribute__((noinline))
#define CANN_CRYPTO_EC256_BASELINE_ONE One()
#define CANN_CRYPTO_EC256_BASELINE_ZERO Zero()
#define CANN_CRYPTO_EC256_MIXED_ADD

namespace cann_crypto::math::ec256::device {

using uint256::device::Uint256;

// Internal variable-time device baseline for y^2 = x^3 + a*x + b.
// Caller must supply a known prime p > 3. Primality is not tested here.
#include "../ec256_affine_types.inc"
struct JacobianPoint {
    Uint256 x{{1}};
    Uint256 y{{1}};
    Uint256 z{}; // Canonical infinity is (1, 1, 0); finite: x/Z^2, y/Z^3.
};
enum class Status : uint32_t { Success, InvalidCurve, InvalidPoint, ArithmeticError };

// Checks odd p > 3, canonical coefficients, and nonzero discriminant; not primality.
CANN_CRYPTO_DEVICE_INLINE bool IsValidCurve(const Curve& curve) noexcept;
// Coordinates must be canonical (< p); off-curve or malformed infinity returns false.
CANN_CRYPTO_DEVICE_INLINE bool IsOnCurve(const Curve& curve, const AffinePoint& point) noexcept;
CANN_CRYPTO_DEVICE_INLINE bool IsOnCurve(const Curve& curve, const JacobianPoint& point) noexcept;

// All operations validate curve and input points. Errors preserve output.
// Output may alias an input of the same point type; no dynamic allocation.
CANN_CRYPTO_DEVICE_INLINE Status
ToJacobian(const Curve& curve, const AffinePoint& point, JacobianPoint& output) noexcept;
CANN_CRYPTO_DEVICE_INLINE Status ToAffine(const Curve& curve, const JacobianPoint& point, AffinePoint& output) noexcept;
CANN_CRYPTO_DEVICE_INLINE Status Negate(const Curve& curve, const AffinePoint& point, AffinePoint& output) noexcept;
CANN_CRYPTO_DEVICE_INLINE Status Negate(const Curve& curve, const JacobianPoint& point, JacobianPoint& output) noexcept;
CANN_CRYPTO_DEVICE_INLINE Status Double(const Curve& curve, const AffinePoint& point, AffinePoint& output) noexcept;
CANN_CRYPTO_DEVICE_INLINE Status Double(const Curve& curve, const JacobianPoint& point, JacobianPoint& output) noexcept;
CANN_CRYPTO_DEVICE_INLINE Status
Add(const Curve& curve, const AffinePoint& a, const AffinePoint& b, AffinePoint& output) noexcept;
CANN_CRYPTO_DEVICE_INLINE Status
Add(const Curve& curve, const JacobianPoint& a, const JacobianPoint& b, JacobianPoint& output) noexcept;
// Full unsigned 256-bit scalar, not reduced modulo a group order.
// Branches depend on scalar bits: suitable for public verification/reference work only.
CANN_CRYPTO_DEVICE_INLINE Status
ScalarMultiply(const Curve& curve, const AffinePoint& point, const Uint256& scalar, AffinePoint& output) noexcept;
CANN_CRYPTO_DEVICE_INLINE Status
ScalarMultiply(const Curve& curve, const JacobianPoint& point, const Uint256& scalar, JacobianPoint& output) noexcept;

namespace {
namespace u = uint256::device;
CANN_CRYPTO_DEVICE_INLINE Uint256 Zero() { return {}; }
CANN_CRYPTO_DEVICE_INLINE Uint256 One() { return {{1}}; }

#include "../ec256_point_ops.inc"
} // namespace

CANN_CRYPTO_DEVICE_INLINE bool IsValidCurve(const Curve& curve) noexcept
{
    if (u::Compare(curve.p, Uint256{{3}}) <= 0 || (curve.p[0] & 1U) == 0 || !Canonical(curve.a, curve) ||
        !Canonical(curve.b, curve)) {
        return false;
    }
    const Field f{curve.p};
    const auto a3 = f.Product(f.Square(curve.a), curve.a);
    const auto b2 = f.Square(curve.b);
    const auto discriminant = f.Sum(f.Product(Uint256{{4}}, a3), f.Product(Uint256{{27}}, b2));
    return !u::IsZero(discriminant);
}

CANN_CRYPTO_DEVICE_INLINE bool IsOnCurve(const Curve& curve, const AffinePoint& point) noexcept
{
    return IsValidCurve(curve) && ValidPoint(curve, point);
}
CANN_CRYPTO_DEVICE_INLINE bool IsOnCurve(const Curve& curve, const JacobianPoint& point) noexcept
{
    return IsValidCurve(curve) && ValidPoint(curve, point);
}

CANN_CRYPTO_DEVICE_INLINE Status
ToJacobian(const Curve& curve, const AffinePoint& point, JacobianPoint& output) noexcept
{
    const Status status = Validate(curve, point);
    if (status == Status::Success) {
        output = Lift(point);
    }
    return status;
}
CANN_CRYPTO_DEVICE_INLINE Status ToAffine(const Curve& curve, const JacobianPoint& point, AffinePoint& output) noexcept
{
    const Status status = Validate(curve, point);
    return status == Status::Success ? Normalize(curve, point, output) : status;
}

CANN_CRYPTO_DEVICE_INLINE Status Negate(const Curve& curve, const AffinePoint& point, AffinePoint& output) noexcept
{
    const Status status = Validate(curve, point);
    if (status != Status::Success) {
        return status;
    }
    AffinePoint result = point;
    if (!point.infinity) {
        result.y = Field{curve.p}.Difference(Zero(), point.y);
    }
    output = result;
    return Status::Success;
}
CANN_CRYPTO_DEVICE_INLINE Status Negate(const Curve& curve, const JacobianPoint& point, JacobianPoint& output) noexcept
{
    const Status status = Validate(curve, point);
    if (status != Status::Success) {
        return status;
    }
    JacobianPoint result = point;
    if (!u::IsZero(point.z)) {
        result.y = Field{curve.p}.Difference(Zero(), point.y);
    }
    output = result;
    return Status::Success;
}
CANN_CRYPTO_DEVICE_INLINE Status Double(const Curve& curve, const JacobianPoint& point, JacobianPoint& output) noexcept
{
    const Status status = Validate(curve, point);
    if (status == Status::Success) {
        output = DoubleUnchecked(curve, point);
    }
    return status;
}
CANN_CRYPTO_DEVICE_INLINE Status Double(const Curve& curve, const AffinePoint& point, AffinePoint& output) noexcept
{
    const Status status = Validate(curve, point);
    return status == Status::Success ? Normalize(curve, DoubleUnchecked(curve, Lift(point)), output) : status;
}
#include "../ec256_checked_add.inc"

CANN_CRYPTO_DEVICE_INLINE Status
ScalarMultiply(const Curve& curve, const JacobianPoint& point, const Uint256& scalar, JacobianPoint& output) noexcept
{
    const Status status = Validate(curve, point);
    if (status == Status::Success) {
        output = MultiplyUnchecked(curve, point, scalar);
    }
    return status;
}
CANN_CRYPTO_DEVICE_INLINE Status
ScalarMultiply(const Curve& curve, const AffinePoint& point, const Uint256& scalar, AffinePoint& output) noexcept
{
    const Status status = Validate(curve, point);
    return status == Status::Success ? Normalize(curve, MultiplyUnchecked(curve, Lift(point), scalar), output) : status;
}
} // namespace cann_crypto::math::ec256::device

#undef CANN_CRYPTO_EC256_MIXED_ADD
#undef CANN_CRYPTO_EC256_BASELINE_ZERO
#undef CANN_CRYPTO_EC256_BASELINE_ONE
#undef CANN_CRYPTO_EC256_POINT_FN
#undef CANN_CRYPTO_EC256_BASELINE_FN
#endif
