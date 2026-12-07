/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef CANN_CRYPTO_SM2_SECRET_POINT_H
#define CANN_CRYPTO_SM2_SECRET_POINT_H
#include "../../uint256/op_kernel/sm2_secret_montgomery.h"
#include "../sm2_curve_words.h"
#include "ec256_device_internal.h"
namespace cann_crypto::math::sm2_secret {
// Montgomery coordinates are deliberately distinct from ordinary points.
struct Point {
    Number x, y, z;
};
struct AffinePoint {
    Number x, y;
    bool infinity = false;
};
SM2_SECRET_FN Number CurveB() { return {{CANN_SM2_B_WORDS}}; }
SM2_SECRET_FN Number GeneratorX() { return {{CANN_SM2_GX_WORDS}}; }
SM2_SECRET_FN Number GeneratorY() { return {{CANN_SM2_GY_WORDS}}; }
SM2_SECRET_FN Point Infinity(const Modulus& p)
{
    Point result{};
    result.x = MontOne(p);
    result.y = MontOne(p);
    return result;
}
SM2_SECRET_FN Point Choose(uint32_t bit, const Point& yes, const Point& no)
{
    Point result{};
    result.x = Select(bit, yes.x, no.x);
    result.y = Select(bit, yes.y, no.y);
    result.z = Select(bit, yes.z, no.z);
    return result;
}
SM2_SECRET_FN Point NormalizeInfinity(const Point& a, const Modulus& p) { return Choose(ZeroBit(a.z), Infinity(p), a); }
SM2_SECRET_FN Point Lift(const Number& x, const Number& y, const Modulus& p)
{
    Point result{};
    result.x = Encode(x, p);
    result.y = Encode(y, p);
    result.z = MontOne(p);
    return result;
}
SM2_SECRET_FN Point Generator(const Modulus& p) { return Lift(GeneratorX(), GeneratorY(), p); }
SM2_SECRET_FN Point Double(const Point& a, const Modulus& p)
{
    const auto yy = Multiply(a.y, a.y, p);
    const auto yyyy = Multiply(yy, yy, p);
    const auto z2 = Multiply(a.z, a.z, p);
    auto s = Multiply(a.x, yy, p);
    s = Add(s, s, p);
    s = Add(s, s, p);
    const auto z4 = Multiply(Subtract(a.x, z2, p), Add(a.x, z2, p), p);
    const auto m = Add(Add(z4, z4, p), z4, p);
    const auto x = Subtract(Multiply(m, m, p), Add(s, s, p), p);
    auto v = Add(yyyy, yyyy, p);
    v = Add(v, v, p);
    v = Add(v, v, p);
    const auto y = Subtract(Multiply(m, Subtract(s, x, p), p), v, p);
    const auto t = Multiply(a.y, a.z, p);
    return NormalizeInfinity({x, y, Add(t, t, p)}, p);
}
SM2_SECRET_FN Point AddPoint(const Point& a, const Point& b, const Modulus& p)
{
    const auto az2 = Multiply(a.z, a.z, p), bz2 = Multiply(b.z, b.z, p);
    const auto u1 = Multiply(a.x, bz2, p), u2 = Multiply(b.x, az2, p);
    const auto s1 = Multiply(a.y, Multiply(b.z, bz2, p), p), s2 = Multiply(b.y, Multiply(a.z, az2, p), p);
    const auto h = Subtract(u2, u1, p), r = Subtract(s2, s1, p), hh = Multiply(h, h, p), hhh = Multiply(h, hh, p),
               v = Multiply(u1, hh, p);
    const auto x = Subtract(Subtract(Multiply(r, r, p), hhh, p), Add(v, v, p), p);
    const auto y = Subtract(Multiply(r, Subtract(v, x, p), p), Multiply(s1, hhh, p), p);
    const auto z = Multiply(Multiply(a.z, b.z, p), h, p);
    auto out = Choose(ZeroBit(h) & ZeroBit(r), Double(a, p), Point{x, y, z});
    out = Choose(ZeroBit(b.z), a, out);
    out = Choose(ZeroBit(a.z), b, out);
    return NormalizeInfinity(out, p);
}
SM2_SECRET_FN Point MultiplyPoint(const Point& point, const Number& scalar, const Modulus& p)
{
    auto result = Infinity(p);
    // Fixed 256 rounds. No secret-indexed table or skipped point operation.
    SM2_SECRET_LOOP for (uint32_t bit = 256; bit-- > 0;)
    {
        const auto doubled = Double(result, p);
        const auto added = AddPoint(doubled, point, p);
        result = Choose((scalar[bit / 32] >> (bit % 32)) & 1U, added, doubled);
    }
    return result;
}
SM2_SECRET_FN uint32_t OnCurve(const Number& x, const Number& y, const Modulus& p)
{
    const auto mx = Encode(x, p), my = Encode(y, p), xx = Multiply(mx, mx, p);
    const auto rhs = Add(Subtract(Multiply(xx, mx, p), Add(Add(mx, mx, p), mx, p), p), Encode(CurveB(), p), p);
    return LessBit(x, Value(p)) & LessBit(y, Value(p)) & EqualBit(Multiply(my, my, p), rhs);
}
// Normal x coordinate of a finite Montgomery Jacobian point.
SM2_SECRET_FN Number AffineX(const Point& a, const Modulus& p)
{
    const auto inverse = Inverse(a.z, p);
    const auto inverse2 = Multiply(inverse, inverse, p);
    const auto scaled = Multiply(a.x, inverse2, p);
    return Decode(scaled, p);
}
SM2_SECRET_FN AffinePoint Affine(const Point& a, const Modulus& p)
{
    const auto inverse = Inverse(a.z, p), inverse2 = Multiply(inverse, inverse, p);
    const auto inverse3 = Multiply(inverse2, inverse, p);
    AffinePoint result{};
    result.x = Decode(Multiply(a.x, inverse2, p), p);
    result.y = Decode(Multiply(a.y, inverse3, p), p);
    result.infinity = ZeroBit(a.z) != 0;
    return result;
}
} // namespace cann_crypto::math::sm2_secret
#endif
