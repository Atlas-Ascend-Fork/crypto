/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "ec256_internal.h"
#include <cstddef>

#define CANN_CRYPTO_EC256_BASELINE_FN
#define CANN_CRYPTO_EC256_POINT_FN
#define CANN_CRYPTO_EC256_BASELINE_ONE ONE
#define CANN_CRYPTO_EC256_BASELINE_ZERO ZERO

namespace cann_crypto::math::ec256 {
namespace {
namespace u = uint256;
const Uint256 ZERO{};
const Uint256 ONE{1};

#include "../ec256_point_ops.inc"
} // namespace

bool IsValidCurve(const Curve& curve) noexcept
{
    if (u::Compare(curve.p, Uint256{3}) <= 0 || (curve.p[0] & 1U) == 0 || !Canonical(curve.a, curve) ||
        !Canonical(curve.b, curve)) {
        return false;
    }
    const Field f{curve.p};
    const auto a3 = f.Product(f.Square(curve.a), curve.a);
    const auto b2 = f.Square(curve.b);
    const auto discriminant = f.Sum(f.Product(Uint256{4}, a3), f.Product(Uint256{27}, b2));
    return !u::IsZero(discriminant);
}

bool IsOnCurve(const Curve& curve, const AffinePoint& point) noexcept
{
    return IsValidCurve(curve) && ValidPoint(curve, point);
}
bool IsOnCurve(const Curve& curve, const JacobianPoint& point) noexcept
{
    return IsValidCurve(curve) && ValidPoint(curve, point);
}

Status ToJacobian(const Curve& curve, const AffinePoint& point, JacobianPoint& output) noexcept
{
    const Status status = Validate(curve, point);
    if (status == Status::Success) {
        output = Lift(point);
    }
    return status;
}
Status ToAffine(const Curve& curve, const JacobianPoint& point, AffinePoint& output) noexcept
{
    const Status status = Validate(curve, point);
    return status == Status::Success ? Normalize(curve, point, output) : status;
}

Status Negate(const Curve& curve, const AffinePoint& point, AffinePoint& output) noexcept
{
    const Status status = Validate(curve, point);
    if (status != Status::Success) {
        return status;
    }
    AffinePoint result = point;
    if (!point.infinity) {
        result.y = Field{curve.p}.Difference(ZERO, point.y);
    }
    output = result;
    return Status::Success;
}
Status Negate(const Curve& curve, const JacobianPoint& point, JacobianPoint& output) noexcept
{
    const Status status = Validate(curve, point);
    if (status != Status::Success) {
        return status;
    }
    JacobianPoint result = point;
    if (!u::IsZero(point.z)) {
        result.y = Field{curve.p}.Difference(ZERO, point.y);
    }
    output = result;
    return Status::Success;
}
Status Double(const Curve& curve, const JacobianPoint& point, JacobianPoint& output) noexcept
{
    const Status status = Validate(curve, point);
    if (status == Status::Success) {
        output = DoubleUnchecked(curve, point);
    }
    return status;
}
Status Double(const Curve& curve, const AffinePoint& point, AffinePoint& output) noexcept
{
    const Status status = Validate(curve, point);
    return status == Status::Success ? Normalize(curve, DoubleUnchecked(curve, Lift(point)), output) : status;
}
#include "../ec256_checked_add.inc"

Status ScalarMultiply(
    const Curve& curve, const JacobianPoint& point, const Uint256& scalar, JacobianPoint& output) noexcept
{
    const Status status = Validate(curve, point);
    if (status == Status::Success) {
        output = MultiplyUnchecked(curve, point, scalar);
    }
    return status;
}
Status ScalarMultiply(const Curve& curve, const AffinePoint& point, const Uint256& scalar, AffinePoint& output) noexcept
{
    const Status status = Validate(curve, point);
    return status == Status::Success ? Normalize(curve, MultiplyUnchecked(curve, Lift(point), scalar), output) : status;
}
} // namespace cann_crypto::math::ec256

#undef CANN_CRYPTO_EC256_BASELINE_ZERO
#undef CANN_CRYPTO_EC256_BASELINE_ONE
#undef CANN_CRYPTO_EC256_POINT_FN
#undef CANN_CRYPTO_EC256_BASELINE_FN
