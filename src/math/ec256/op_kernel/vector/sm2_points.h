/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once
#include "../../../uint256/op_kernel/vector/sm2_field.h"
namespace cann_crypto::math::sm2_vector {
struct Point {
    Vec x, y, z;
};
class Points {
public:
    Field f;
    V2_INLINE explicit Points(const Field& field) : f(field) {}
    V2_INLINE Point At(uint32_t slot) const { return {f.At(slot), f.At(slot + 1), f.At(slot + 2)}; }
    V2_INLINE void Copy(Point out, Point a)
    {
        f.Copy(out.x, a.x);
        f.Copy(out.y, a.y);
        f.Copy(out.z, a.z);
    }
    V2_INLINE void Infinity(Point p)
    {
        f.Constant(p.x, u::Uint256{{1}});
        f.Constant(p.y, u::Uint256{{1}});
        f.Constant(p.z, u::Uint256{});
    }
    V2_INLINE void Select(Point out, Point yes, Point no, Vec mask)
    {
        f.Select(out.x, yes.x, no.x, mask);
        f.Select(out.y, yes.y, no.y, mask);
        f.Select(out.z, yes.z, no.z, mask);
    }
    V2_INLINE void CanonicalInfinity(Point p)
    {
        f.ZeroMask(f.Mask(10), p.z);
        f.Select(p.x, f.At(29), p.x, f.Mask(10));
        f.Select(p.y, f.At(29), p.y, f.Mask(10));
    }
    // SM2-specific a=-3: 3*(X^2-Z^4)=3*(X-Z^2)*(X+Z^2).
    // Retain beta/Y/Z construction: 4M+4S, no modular halving.
    // Slots 9..16 are temporary; output is disjoint from inputs.
    V2_INLINE __attribute__((always_inline)) void DoubleTo(Point out, Point a)
    {
        auto yy = f.At(10), yyyy = f.At(11), z2 = f.At(12), s = f.At(13), m = f.At(14), t = f.At(15), v = f.At(16);
        f.Square(yy, a.y);
        f.Square(yyyy, yy);
        f.Square(z2, a.z);
        f.Multiply(s, a.x, yy);
        f.Add(s, s, s);
        f.Add(s, s, s);
        f.Subtract(t, a.x, z2);
        f.Add(v, a.x, z2);
        f.Multiply(z2, t, v);
        f.Add(m, z2, z2);
        f.Add(m, m, z2);
        f.Square(out.x, m);
        f.Add(t, s, s);
        f.Subtract(out.x, out.x, t);
        f.Subtract(t, s, out.x);
        f.Multiply(out.y, m, t);
        f.Add(v, yyyy, yyyy);
        f.Add(v, v, v);
        f.Add(v, v, v);
        f.Subtract(out.y, out.y, v);
        f.Multiply(out.z, a.y, a.z);
        f.Add(out.z, out.z, out.z);
        CanonicalInfinity(out);
    }
    V2_INLINE void DoubleAccumulator()
    {
        DoubleTo(At(6), At(0));
        Copy(At(0), At(6));
    }

    // Adds point 3..5 to accumulator 0..2, result in accumulator.
    // Mixed mode requires b.z in {0,1}; b.z=0 is canonical infinity.
    // All lanes execute the generic formula; equality lanes select a doubling.
    V2_INLINE __attribute__((always_inline)) void AddAccumulator(bool mixed)
    {
        const auto a = At(0), b = At(3), out = At(6);
        auto u1 = f.At(11), u2 = f.At(12), s1 = f.At(13), s2 = f.At(14);
        auto h = f.At(15), r = f.At(16), hh = f.At(17), hhh = f.At(18), v = f.At(19), t = f.At(20);
        f.ZeroMask(f.Mask(0), a.z);
        f.ZeroMask(f.Mask(1), b.z);
        PrepareAddOperands(a, b, mixed);
        f.Subtract(h, u2, u1);
        f.Subtract(r, s2, s1);
        f.ZeroMask(f.Mask(2), h);
        f.ZeroMask(f.Mask(3), r);
        AscendC::Mul(f.Mask(4), f.Mask(2), f.Mask(3), f.q);
        Field::Barrier();
        AscendC::Sub(f.Mask(5), f.One(), f.Mask(0), f.q);
        Field::Barrier();
        AscendC::Mul(f.Mask(4), f.Mask(4), f.Mask(5), f.q);
        Field::Barrier();
        AscendC::Sub(f.Mask(5), f.One(), f.Mask(1), f.q);
        Field::Barrier();
        AscendC::Mul(f.Mask(4), f.Mask(4), f.Mask(5), f.q);
        Field::Barrier();
        f.Square(hh, h);
        f.Multiply(hhh, h, hh);
        f.Multiply(v, u1, hh);
        f.Square(out.x, r);
        f.Subtract(out.x, out.x, hhh);
        f.Add(t, v, v);
        f.Subtract(out.x, out.x, t);
        f.Subtract(t, v, out.x);
        f.Multiply(out.y, r, t);
        f.Multiply(t, s1, hhh);
        f.Subtract(out.y, out.y, t);
        if (mixed)
            f.Multiply(out.z, a.z, h);
        else {
            f.Multiply(t, a.z, b.z);
            f.Multiply(out.z, t, h);
        }
        if (f.Any(f.Mask(4))) {
            DoubleTo(At(21), a);
            Select(out, At(21), out, f.Mask(4));
        }
        Select(out, b, out, f.Mask(0));
        Select(out, a, out, f.Mask(1));
        CanonicalInfinity(out);
        Copy(a, out);
    }
    V2_INLINE void Store(Global dest, uint32_t fieldOffset, Point p)
    {
        f.Store(dest, fieldOffset * DIGITS * f.q, p.x);
        f.Store(dest, (fieldOffset + 1) * DIGITS * f.q, p.y);
        f.Store(dest, (fieldOffset + 2) * DIGITS * f.q, p.z);
    }
    V2_INLINE void Load(Point out, Global source, uint32_t fieldOffset)
    {
        f.Load(out.x, source, fieldOffset * DIGITS * f.q);
        f.Load(out.y, source, (fieldOffset + 1) * DIGITS * f.q);
        f.Load(out.z, source, (fieldOffset + 2) * DIGITS * f.q);
    }

private:
    // Slots 11..14 hold the prepared X/Y operands; slots 9, 10 and 20 are scratch.
    V2_HEAVY void PrepareAddOperands(const Point& a, const Point& b, bool mixed)
    {
        auto az2 = f.At(9), bz2 = f.At(10), u1 = f.At(11), u2 = f.At(12), s1 = f.At(13), s2 = f.At(14);
        auto t = f.At(20);
        f.Square(az2, a.z);
        if (mixed) {
            f.Copy(u1, a.x);
            f.Copy(s1, a.y);
            f.Multiply(u2, b.x, az2);
            f.Multiply(t, a.z, az2);
            f.Multiply(s2, b.y, t);
        } else {
            f.Square(bz2, b.z);
            f.Multiply(u1, a.x, bz2);
            f.Multiply(u2, b.x, az2);
            f.Multiply(t, b.z, bz2);
            f.Multiply(s1, a.y, t);
            f.Multiply(t, a.z, az2);
            f.Multiply(s2, b.y, t);
        }
    }
};
} // namespace cann_crypto::math::sm2_vector
