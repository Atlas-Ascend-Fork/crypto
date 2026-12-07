/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Variable-time scalar point operations. The device keeps its Z=1 fast path.

// Constructed only after modulus validation; modular operations cannot fail here.
struct Field {
    const Uint256& p;
    CANN_CRYPTO_EC256_BASELINE_FN Uint256 Sum(const Uint256& a, const Uint256& b) const noexcept
    {
        Uint256 result{};
        u::AddMod(a, b, p, result);
        return result;
    }
    CANN_CRYPTO_EC256_BASELINE_FN Uint256 Difference(const Uint256& a, const Uint256& b) const noexcept
    {
        Uint256 result{};
        u::SubtractMod(a, b, p, result);
        return result;
    }
    CANN_CRYPTO_EC256_BASELINE_FN Uint256 Product(const Uint256& a, const Uint256& b) const noexcept
    {
        Uint256 result{};
        u::MultiplyMod(a, b, p, result);
        return result;
    }
    CANN_CRYPTO_EC256_BASELINE_FN Uint256 Square(const Uint256& a) const noexcept { return Product(a, a); }
    CANN_CRYPTO_EC256_BASELINE_FN Uint256 Twice(const Uint256& a) const noexcept { return Sum(a, a); }
};

CANN_CRYPTO_EC256_BASELINE_FN bool Canonical(const Uint256& value, const Curve& curve) noexcept
{
    return u::Compare(value, curve.p) < 0;
}

CANN_CRYPTO_EC256_BASELINE_FN bool ValidPoint(const Curve& curve, const AffinePoint& point) noexcept
{
    if (point.infinity) {
        return point.x == CANN_CRYPTO_EC256_BASELINE_ZERO && point.y == CANN_CRYPTO_EC256_BASELINE_ZERO;
    }
    if (!Canonical(point.x, curve) || !Canonical(point.y, curve)) {
        return false;
    }
    const Field f{curve.p};
    const auto rhs = f.Sum(f.Sum(f.Product(f.Square(point.x), point.x), f.Product(curve.a, point.x)), curve.b);
    return f.Square(point.y) == rhs;
}

CANN_CRYPTO_EC256_BASELINE_FN bool ValidPoint(const Curve& curve, const JacobianPoint& point) noexcept
{
    if (!Canonical(point.x, curve) || !Canonical(point.y, curve) || !Canonical(point.z, curve)) {
        return false;
    }
    if (u::IsZero(point.z)) {
        return point.x == CANN_CRYPTO_EC256_BASELINE_ONE && point.y == CANN_CRYPTO_EC256_BASELINE_ONE;
    }
    const Field f{curve.p};
    const auto z2 = f.Square(point.z);
    const auto z4 = f.Square(z2);
    const auto z6 = f.Product(z4, z2);
    const auto rhs = f.Sum(
        f.Sum(f.Product(f.Square(point.x), point.x), f.Product(curve.a, f.Product(point.x, z4))),
        f.Product(curve.b, z6));
    return f.Square(point.y) == rhs;
}

CANN_CRYPTO_EC256_BASELINE_FN JacobianPoint Lift(const AffinePoint& point) noexcept
{
    return point.infinity ? JacobianPoint{} : JacobianPoint{point.x, point.y, CANN_CRYPTO_EC256_BASELINE_ONE};
}

CANN_CRYPTO_EC256_BASELINE_FN Status
Normalize(const Curve& curve, const JacobianPoint& point, AffinePoint& output) noexcept
{
    AffinePoint result{};
    if (!u::IsZero(point.z)) {
        Uint256 inverse{};
        if (u::InverseMod(point.z, curve.p, inverse) != u::Status::Success) {
            return Status::ArithmeticError;
        }
        const Field f{curve.p};
        const auto inverse2 = f.Square(inverse);
        result = {f.Product(point.x, inverse2), f.Product(point.y, f.Product(inverse2, inverse)), false};
    }
    output = result;
    return Status::Success;
}

// Jacobian doubling for general a. Independently expressed from the group-law identities.
CANN_CRYPTO_EC256_POINT_FN JacobianPoint DoubleUnchecked(const Curve& curve, const JacobianPoint& point) noexcept
{
    if (u::IsZero(point.z) || u::IsZero(point.y)) {
        return {};
    }
    const Field f{curve.p};
    const auto xx = f.Square(point.x);
    const auto yy = f.Square(point.y);
    const auto yyyy = f.Square(yy);
    const auto z2 = f.Square(point.z);
    const auto s = f.Twice(f.Twice(f.Product(point.x, yy)));
    const auto m = f.Sum(f.Sum(f.Twice(xx), xx), f.Product(curve.a, f.Square(z2)));
    const auto x = f.Difference(f.Square(m), f.Twice(s));
    const auto y = f.Difference(f.Product(m, f.Difference(s, x)), f.Twice(f.Twice(f.Twice(yyyy))));
    return {x, y, f.Twice(f.Product(point.y, point.z))};
}

// General Jacobian addition; explicitly handle infinity, equal and opposite points.
CANN_CRYPTO_EC256_POINT_FN JacobianPoint
AddUnchecked(const Curve& curve, const JacobianPoint& a, const JacobianPoint& b) noexcept
{
    if (u::IsZero(a.z)) {
        return b;
    }
    if (u::IsZero(b.z)) {
        return a;
    }
    const Field f{curve.p};
#if defined(CANN_CRYPTO_EC256_MIXED_ADD)
    // Validated finite b with Z=1 permits mixed Jacobian-affine addition (8M + 3S).
    if (b.z == CANN_CRYPTO_EC256_BASELINE_ONE) {
        const auto az2 = f.Square(a.z);
        const auto u2 = f.Product(b.x, az2);
        const auto s2 = f.Product(b.y, f.Product(a.z, az2));
        if (a.x == u2) {
            return a.y == s2 ? DoubleUnchecked(curve, a) : JacobianPoint{};
        }
        const auto h = f.Difference(u2, a.x);
        const auto r = f.Difference(s2, a.y);
        const auto hh = f.Square(h);
        const auto hhh = f.Product(h, hh);
        const auto v = f.Product(a.x, hh);
        const auto x = f.Difference(f.Difference(f.Square(r), hhh), f.Twice(v));
        const auto y = f.Difference(f.Product(r, f.Difference(v, x)), f.Product(a.y, hhh));
        return {x, y, f.Product(a.z, h)};
    }
#endif
    const auto az2 = f.Square(a.z);
    const auto bz2 = f.Square(b.z);
    const auto u1 = f.Product(a.x, bz2);
    const auto u2 = f.Product(b.x, az2);
    const auto s1 = f.Product(a.y, f.Product(b.z, bz2));
    const auto s2 = f.Product(b.y, f.Product(a.z, az2));
    if (u1 == u2) {
        return s1 == s2 ? DoubleUnchecked(curve, a) : JacobianPoint{};
    }
    const auto h = f.Difference(u2, u1);
    const auto r = f.Difference(s2, s1);
    const auto hh = f.Square(h);
    const auto hhh = f.Product(h, hh);
    const auto v = f.Product(u1, hh);
    const auto x = f.Difference(f.Difference(f.Square(r), hhh), f.Twice(v));
    const auto y = f.Difference(f.Product(r, f.Difference(v, x)), f.Product(s1, hhh));
    return {x, y, f.Product(f.Product(a.z, b.z), h)};
}

CANN_CRYPTO_EC256_BASELINE_FN JacobianPoint
MultiplyUnchecked(const Curve& curve, const JacobianPoint& point, const Uint256& scalar) noexcept
{
    JacobianPoint result{};
    for (size_t bit = 256; bit-- > 0;) {
        result = DoubleUnchecked(curve, result);
        if (((scalar[bit / 32] >> (bit % 32)) & 1U) != 0) {
            result = AddUnchecked(curve, result, point);
        }
    }
    return result;
}

template <typename Point>
CANN_CRYPTO_EC256_BASELINE_FN Status Validate(const Curve& curve, const Point& point) noexcept
{
    if (!IsValidCurve(curve)) {
        return Status::InvalidCurve;
    }
    return ValidPoint(curve, point) ? Status::Success : Status::InvalidPoint;
}
