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
#include "fhe_u32_simd.h"

namespace litefhe_simd {
// uint64 represented as two uint32 coefficient vectors. No float approximation.
template <uint32_t T, bool Scheduled = false>
class Wide {
public:
    __aicore__ inline AscendC::LocalTensor<int32_t> PrivateStorageProbe(uint32_t i)
    {
        return i < 12 ? mod.PrivateStorageProbe(i) : v[(i - 12) * T];
    }
    __aicore__ inline void Init(AscendC::TPipe& pipe)
    {
        mod.Init(pipe);
        pipe.InitBuffer(buf, 13 * T * 4);
        v = buf.template Get<int32_t>();
    }
    __aicore__ inline void NormalizeTwo(
        AscendC::LocalTensor<int32_t> dst, AscendC::LocalTensor<int32_t> src, uint32_t q)
    {
        using namespace litefhe_u32_vec;
        if constexpr (Scheduled) {
            if (q < 0x80000000U) {
                mod.CSubUnsigned(dst, src, q);
                mod.CSubUnsigned(dst, dst, q);
                return;
            }
        }
        AscendC::Duplicate(v[12 * T], static_cast<int32_t>(q), T);
        AscendC::Duplicate(v[11 * T], int32_t(1), T);
        vector_barrier();
        for (uint32_t k = 0; k < 2; ++k) {
            auto a = k == 0 ? src : dst;
            mod.Less(v[10 * T], a, v[12 * T]);
            AscendC::Sub(v[10 * T], v[11 * T], v[10 * T], T);
            vector_barrier();
            AscendC::Mul(v[9 * T], v[10 * T], v[12 * T], T);
            vector_barrier();
            AscendC::Sub(dst, a, v[9 * T], T);
            vector_barrier();
        }
    }
    __aicore__ inline void Product(
        AscendC::LocalTensor<int32_t> lo, AscendC::LocalTensor<int32_t> hi, AscendC::LocalTensor<int32_t> a,
        AscendC::LocalTensor<int32_t> b)
    {
        mod.High(hi, a, b);
        AscendC::Mul(lo, a, b, T);
        litefhe_u32_vec::vector_barrier();
    }
    __aicore__ inline void Shoup(
        AscendC::LocalTensor<int32_t> dst, AscendC::LocalTensor<int32_t> src, uint32_t w, uint32_t ws, uint32_t q)
    {
        mod.Shoup(dst, src, w, ws, q);
    }
    __aicore__ inline void SubCanonical(
        AscendC::LocalTensor<int32_t> dst, AscendC::LocalTensor<int32_t> a, AscendC::LocalTensor<int32_t> b, uint32_t q)
    {
        mod.Sub(dst, a, b, q);
    }
    __aicore__ inline void ShoupVector(
        AscendC::LocalTensor<int32_t> dst, AscendC::LocalTensor<int32_t> src, AscendC::LocalTensor<int32_t> w,
        AscendC::LocalTensor<int32_t> ws, uint32_t q)
    {
        mod.ShoupVector(dst, src, w, ws, q);
    }
    __aicore__ inline void Mac(
        AscendC::LocalTensor<int32_t> lo, AscendC::LocalTensor<int32_t> hi, AscendC::LocalTensor<int32_t> a,
        AscendC::LocalTensor<int32_t> b)
    {
        using namespace litefhe_u32_vec;
        Product(v[T], v, a, b);
        AscendC::Add(v[2 * T], lo, v[T], T);
        vector_barrier();
        mod.Less(v[3 * T], v[2 * T], lo);
        AscendC::Add(hi, hi, v, T);
        vector_barrier();
        AscendC::Add(hi, hi, v[3 * T], T);
        AscendC::Adds(lo, v[2 * T], int32_t(0), T);
        vector_barrier();
    }
    // Exact shorter Barrett for a bounded nonnegative x=(hi<<32)|lo.
    // Let s=floor(log2(q))-1 and z=floor(x/2^s)<2^31. With
    // u=floor(2^(32+s)/q), the quotient underestimate is <
    // 2^s/q + z/2^32 < 1, hence the remainder is in [0,2q).
    // Requires canonical mu and 1<q<2^31; caller proves the bound.
    __aicore__ inline void ReduceBounded(
        AscendC::LocalTensor<int32_t> dst, AscendC::LocalTensor<int32_t> lo, AscendC::LocalTensor<int32_t> hi,
        uint32_t q, uint32_t mu0, uint32_t mu1)
    {
        using namespace litefhe_u32_vec;
        const uint32_t shift = 30U - uint32_t(__builtin_clz(q));
        const uint64_t mu = (uint64_t(mu1) << 32) | mu0;
        const uint32_t reciprocal = uint32_t(mu >> (32 - shift));
        if (shift) {
            AscendC::ShiftRight(
                v.template ReinterpretCast<uint32_t>(), lo.template ReinterpretCast<uint32_t>(), shift, T);
            AscendC::ShiftLeft(
                v[T].template ReinterpretCast<uint32_t>(), hi.template ReinterpretCast<uint32_t>(),
                uint32_t(32 - shift), T);
            vector_barrier();
            AscendC::Add(v, v, v[T], T);
            vector_barrier();
        } else {
            AscendC::Adds(v, lo, int32_t(0), T);
            vector_barrier();
        }
        // z < 2^31 by contract; reciprocal <= 2^31 by construction.
        mod.HighScalar31(v[T], v, reciprocal);
        AscendC::Muls(v[2 * T], v[T], static_cast<int32_t>(q), T);
        vector_barrier();
        AscendC::Sub(v[3 * T], lo, v[2 * T], T);
        vector_barrier();
        mod.CSubUnsigned(dst, v[3 * T], q);
    }

    // Canonical product x < q^2, q < 2^30. With s=floor(log2(q)),
    // z=floor(x/2^s)<2^31 and u=floor(2^(32+s)/q), the quotient
    // underestimate is < 2^s/q + z/2^32 < 1.5. Thus r < 3q < 2^32;
    // its low word is exact and two unsigned subtractions canonicalize it.
    __aicore__ inline void ReduceProduct30(
        AscendC::LocalTensor<int32_t> dst, AscendC::LocalTensor<int32_t> lo, AscendC::LocalTensor<int32_t> hi,
        uint32_t q, uint32_t mu0, uint32_t mu1)
    {
        using namespace litefhe_u32_vec;
        const uint32_t shift = 31U - uint32_t(__builtin_clz(q));
        const uint64_t mu = (uint64_t(mu1) << 32) | mu0;
        const uint32_t reciprocal = uint32_t(mu >> (32 - shift));
        AscendC::ShiftRight(v.template ReinterpretCast<uint32_t>(), lo.template ReinterpretCast<uint32_t>(), shift, T);
        AscendC::ShiftLeft(
            v[T].template ReinterpretCast<uint32_t>(), hi.template ReinterpretCast<uint32_t>(), uint32_t(32 - shift),
            T);
        vector_barrier();
        AscendC::Add(v, v, v[T], T);
        vector_barrier();
        mod.HighScalar(v[T], v, reciprocal);
        AscendC::Muls(v[2 * T], v[T], static_cast<int32_t>(q), T);
        vector_barrier();
        AscendC::Sub(v[3 * T], lo, v[2 * T], T);
        vector_barrier();
        mod.CSubUnsigned(dst, v[3 * T], q);
        mod.CSubUnsigned(dst, dst, q);
    }

    __aicore__ inline void ReducePartials(
        AscendC::LocalTensor<int32_t> lo, AscendC::LocalTensor<int32_t> hi, uint32_t mu0, uint32_t mu1,
        bool legacy_product)
    {
        using namespace litefhe_u32_vec;
        AscendC::Duplicate(v, static_cast<int32_t>(mu0), T);
        AscendC::Duplicate(v[T], static_cast<int32_t>(mu1), T);
        vector_barrier();
        if constexpr (Scheduled) {
            mod.HighScalar(v[2 * T], lo, mu0);
        } else {
            mod.High(v[2 * T], lo, v);
        }
        AscendC::Mul(v[3 * T], lo, v[T], T);
        AscendC::Mul(v[4 * T], hi, v, T);
        vector_barrier();
        AscendC::Add(v[11 * T], v[2 * T], v[3 * T], T);
        vector_barrier();
        mod.Less(v[5 * T], v[11 * T], v[2 * T]);
        AscendC::Add(v[9 * T], v[11 * T], v[4 * T], T);
        vector_barrier();
        mod.Less(v[6 * T], v[9 * T], v[11 * T]);
        AscendC::Add(v[5 * T], v[5 * T], v[6 * T], T);
        vector_barrier();
        if constexpr (Scheduled) {
            mod.HighScalar(v[7 * T], lo, mu1);
            mod.HighScalar(v[8 * T], hi, mu0);
        } else {
            mod.High(v[7 * T], lo, v[T]);
            mod.High(v[8 * T], hi, v);
        }
        AscendC::Mul(v[9 * T], hi, v[T], T);
        vector_barrier();
        if (legacy_product) {
            if constexpr (Scheduled) {
                mod.HighScalar(v[6 * T], hi, mu1);
            } else {
                mod.High(v[6 * T], hi, v[T]);
            }
        }
    }

    __aicore__ inline void ReduceLegacyAdjust(AscendC::LocalTensor<int32_t> dst, uint32_t q)
    {
        using namespace litefhe_u32_vec;
        AscendC::Duplicate(v[2 * T], int32_t(0), T);
        AscendC::Duplicate(v[4 * T], static_cast<int32_t>(2 * q), T);
        vector_barrier();
        mod.Less(v[3 * T], v[2 * T], v[6 * T]);
        AscendC::Sub(v[8 * T], v[8 * T], v[4 * T], T);
        vector_barrier();
        AscendC::Sub(v[8 * T], v[8 * T], dst, T);
        vector_barrier();
        AscendC::Mul(v[8 * T], v[8 * T], v[3 * T], T);
        vector_barrier();
        AscendC::Add(dst, dst, v[8 * T], T);
        vector_barrier();
    }

    // q in (1,2^31), mu=floor(2^64/q); inputs cover ALL uint64 values.
    // Only the low quotient word is needed: exact remainder < 2q < 2^32.
    __aicore__ inline void Reduce(
        AscendC::LocalTensor<int32_t> dst, AscendC::LocalTensor<int32_t> lo, AscendC::LocalTensor<int32_t> hi,
        uint32_t q, uint32_t mu0, uint32_t mu1, bool legacy_product = false)
    {
        using namespace litefhe_u32_vec;
        ReducePartials(lo, hi, mu0, mu1, legacy_product);
        for (uint32_t k = 0; k < 3; ++k) {
            const uint32_t idx = k == 0 ? 7 : (k == 1 ? 8 : 5);
            if (legacy_product) {
                AscendC::Adds(v[2 * T], v[9 * T], int32_t(0), T);
                vector_barrier();
            }
            AscendC::Add(v[9 * T], v[9 * T], v[idx * T], T);
            vector_barrier();
            if (legacy_product) {
                mod.Less(v[3 * T], v[9 * T], v[2 * T]);
                AscendC::Add(v[6 * T], v[6 * T], v[3 * T], T);
                vector_barrier();
            }
        }
        AscendC::Duplicate(v[12 * T], static_cast<int32_t>(q), T);
        vector_barrier();
        AscendC::Mul(v[9 * T], v[9 * T], v[12 * T], T);
        vector_barrier();
        AscendC::Sub(dst, lo, v[9 * T], T);
        vector_barrier();
        if (legacy_product) {
            AscendC::Adds(v[8 * T], dst, int32_t(0), T);
            vector_barrier();
        }
        NormalizeTwo(dst, dst, q);
        if (legacy_product) {
            ReduceLegacyAdjust(dst, q);
        }
    }
    __aicore__ inline void Add(
        AscendC::LocalTensor<int32_t> dst, AscendC::LocalTensor<int32_t> a, AscendC::LocalTensor<int32_t> b, uint32_t q)
    {
        mod.Add(dst, a, b, q);
    }
    __aicore__ inline void AddLegacy(
        AscendC::LocalTensor<int32_t> dst, AscendC::LocalTensor<int32_t> a, AscendC::LocalTensor<int32_t> b, uint32_t q)
    {
        using namespace litefhe_u32_vec;
        AscendC::Add(v, a, b, T);
        AscendC::Duplicate(v[3 * T], int32_t(1), T);
        AscendC::Duplicate(v[4 * T], static_cast<int32_t>(q), T);
        vector_barrier();
        mod.Less(v[T], v, a);
        mod.Less(v[2 * T], v, v[4 * T]);
        AscendC::Sub(v[2 * T], v[3 * T], v[2 * T], T);
        vector_barrier();
        auto carry = v[T], ge = v[2 * T];
        bitwise_or32(carry, carry, ge, T);
        vector_barrier();
        AscendC::Mul(v[T], v[T], v[4 * T], T);
        vector_barrier();
        AscendC::Sub(dst, v, v[T], T);
        vector_barrier();
    }

private:
    Mod<T, false, Scheduled> mod;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf;
    AscendC::LocalTensor<int32_t> v;
};
} // namespace litefhe_simd
