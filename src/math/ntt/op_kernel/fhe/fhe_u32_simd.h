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
#include "fhe_u32_vector.h"

namespace litefhe_simd {

// Scratch is private to a core. Arithmetic operates along contiguous coefficients.
// Shoup accepts any uint32 input, w < q, floor(w*2^32/q), and 0 < q < 2^31.
// Add requires a+b < 2q and modulus < 2^31. Sub requires reduced inputs
// whose mathematical difference fits int32; the modulus itself may exceed 2^31.
// In particular Sub(a,b,2q) is safe for canonical a,b < q < 2^31.
template <uint32_t T, bool Dynamic = false, bool Scheduled = false, bool ScalarTwiddle = false>
class Mod {
    static_assert(!ScalarTwiddle || Scheduled, "Compact scratch requires scheduled scalar twiddles");

public:
    __aicore__ inline AscendC::LocalTensor<int32_t> PrivateStorageProbe(uint32_t i)
    {
        return buf_.template Get<int32_t>()[i * T];
    }

    // Dynamic users may reserve only their maximum active lane count.
    // SetLength must not exceed storage_count; fixed-size callers use T.
    __aicore__ inline void Init(AscendC::TPipe& pipe, uint32_t storage_count = T)
    {
        pipe.InitBuffer(buf_, (ScalarTwiddle ? 6 : 12) * storage_count * sizeof(uint32_t));
        auto all = buf_.template Get<int32_t>();
        t0 = all[0 * storage_count];
        t1 = all[1 * storage_count];
        t2 = all[2 * storage_count];
        t3 = all[3 * storage_count];
        t4 = all[4 * storage_count];
        t5 = all[5 * storage_count];
        if constexpr (ScalarTwiddle) {
            // HighScalar never touches t2, so it can hold the high product.
            // t5 is dead after FinishHigh and then holds the low product.
            // Add/Sub use mv only after Shoup, allowing the same t5 storage.
            high = t2;
            low = t5;
            mv = t5;
        } else {
            wv = all[6 * storage_count];
            sv = all[7 * storage_count];
            qv = all[8 * storage_count];
            low = all[9 * storage_count];
            high = all[10 * storage_count];
            mv = all[11 * storage_count];
        }
    }

    // Explicit compact scratch binding for the isolated CRT source layout.
    // The original arithmetic and high/low/mv alias relationships are shared.
    __aicore__ inline void InitScalarLayout(AscendC::TPipe& pipe, uint32_t bytes, const uint32_t* offsets)
    {
        static_assert(ScalarTwiddle, "Explicit layout requires compact scalar scratch");
        pipe.InitBuffer(buf_, bytes);
        auto all = buf_.template Get<int32_t>();
        t0 = all[offsets[0]];
        t1 = all[offsets[1]];
        t2 = all[offsets[2]];
        t3 = all[offsets[3]];
        t4 = all[offsets[4]];
        t5 = all[offsets[5]];
        high = t2;
        low = t5;
        mv = t5;
    }

    // Untimed physical-address diagnostics for the compact CRT source scratch.
    __aicore__ inline AscendC::LocalTensor<int32_t> ScalarScratchForProbe(uint32_t i)
    {
        static_assert(ScalarTwiddle, "Probe requires compact scalar scratch");
        return i == 0 ? t0 : i == 1 ? t1 : i == 2 ? t2 : i == 3 ? t3 : i == 4 ? t4 : t5;
    }

    __aicore__ inline void SetLength(uint32_t count) { count_ = count; }

    __aicore__ inline void ExtractMulLimbs(
        AscendC::LocalTensor<int32_t> a, AscendC::LocalTensor<int32_t> b, uint32_t count)
    {
        using namespace litefhe_u32_vec;
        if constexpr (Scheduled) {
            AscendC::ShiftLeft(
                t0.template ReinterpretCast<uint32_t>(), a.template ReinterpretCast<uint32_t>(), uint32_t(16), count);
            AscendC::ShiftRight(
                t1.template ReinterpretCast<uint32_t>(), a.template ReinterpretCast<uint32_t>(), uint32_t(16), count);
            AscendC::ShiftLeft(
                t2.template ReinterpretCast<uint32_t>(), b.template ReinterpretCast<uint32_t>(), uint32_t(16), count);
            AscendC::ShiftRight(
                t3.template ReinterpretCast<uint32_t>(), b.template ReinterpretCast<uint32_t>(), uint32_t(16), count);
            vector_barrier();
            AscendC::ShiftRight(
                t0.template ReinterpretCast<uint32_t>(), t0.template ReinterpretCast<uint32_t>(), uint32_t(16), count);
            AscendC::ShiftRight(
                t2.template ReinterpretCast<uint32_t>(), t2.template ReinterpretCast<uint32_t>(), uint32_t(16), count);
            vector_barrier();
            return;
        }
        lo16(t0, a, count);
        hi16(t1, a, count);
        lo16(t2, b, count);
        hi16(t3, b, count);
    }

    __aicore__ inline void High(
        AscendC::LocalTensor<int32_t> dst, AscendC::LocalTensor<int32_t> a, AscendC::LocalTensor<int32_t> b)
    {
        static_assert(!ScalarTwiddle, "Per-lane high multiply needs full scratch");
        const uint32_t count = Dynamic ? count_ : T;
        using namespace litefhe_u32_vec;
        ExtractMulLimbs(a, b, count);
        AscendC::Mul(t4, t0, t2, count);  // p00
        AscendC::Mul(dst, t1, t3, count); // p11
        AscendC::Mul(t5, t0, t3, count);  // p01
        AscendC::Mul(t3, t1, t2, count);  // p10
        vector_barrier();
        if constexpr (Scheduled) {
            FinishHigh(dst, count);
            return;
        }
        hi16(t4, t4, count);
        lo16(t0, t5, count);
        hi16(t1, t5, count);
        lo16(t2, t3, count);
        hi16(t3, t3, count);
        AscendC::Add(t0, t0, t2, count);
        AscendC::Add(t1, t1, t3, count);
        vector_barrier();
        AscendC::Add(t0, t0, t4, count);
        vector_barrier();
        hi16(t0, t0, count);
        AscendC::Add(t1, t1, t0, count);
        vector_barrier();
        AscendC::Add(dst, dst, t1, count);
        vector_barrier();
    }

    // The cross terms are accumulated in two steps. With B=2^16,
    // p10 + (p00 >> 16) <= (B-1)^2 + B-2 < 2^32, and
    // p01 + low16(previous) <= (B-1)^2 + B-1 < 2^32.
    // Thus neither intermediate loses a carry, even for full-word operands.
    __aicore__ inline void FinishHigh(AscendC::LocalTensor<int32_t> dst, uint32_t count)
    {
        using namespace litefhe_u32_vec;
        hi16(t4, t4, count);
        AscendC::Add(t3, t3, t4, count);
        vector_barrier();
        AscendC::ShiftLeft(
            t0.template ReinterpretCast<uint32_t>(), t3.template ReinterpretCast<uint32_t>(), uint32_t(16), count);
        AscendC::ShiftRight(
            t1.template ReinterpretCast<uint32_t>(), t3.template ReinterpretCast<uint32_t>(), uint32_t(16), count);
        vector_barrier();
        AscendC::ShiftRight(
            t0.template ReinterpretCast<uint32_t>(), t0.template ReinterpretCast<uint32_t>(), uint32_t(16), count);
        vector_barrier();
        AscendC::Add(t5, t5, t0, count);
        AscendC::Add(dst, dst, t1, count);
        vector_barrier();
        hi16(t5, t5, count);
        AscendC::Add(dst, dst, t5, count);
        vector_barrier();
    }

    __aicore__ inline void SplitScalarOperands(AscendC::LocalTensor<int32_t> a, uint32_t count)
    {
        using namespace litefhe_u32_vec;
        AscendC::ShiftLeft(
            t0.template ReinterpretCast<uint32_t>(), a.template ReinterpretCast<uint32_t>(), uint32_t(16), count);
        AscendC::ShiftRight(
            t1.template ReinterpretCast<uint32_t>(), a.template ReinterpretCast<uint32_t>(), uint32_t(16), count);
        vector_barrier();
        AscendC::ShiftRight(
            t0.template ReinterpretCast<uint32_t>(), t0.template ReinterpretCast<uint32_t>(), uint32_t(16), count);
        vector_barrier();
    }

    // Both operands <= 2^31: the two radix-2^16 cross products plus
    // the low-product carry fit uint32, so no split carry chain is needed.
    __aicore__ inline void HighScalar31(AscendC::LocalTensor<int32_t> dst, AscendC::LocalTensor<int32_t> a, uint32_t b)
    {
        const uint32_t count = Dynamic ? count_ : T;
        using namespace litefhe_u32_vec;
        SplitScalarOperands(a, count);
        AscendC::Muls(t4, t0, int32_t(b & 65535U), count);
        AscendC::Muls(t5, t0, int32_t(b >> 16), count);
        AscendC::Muls(t3, t1, int32_t(b & 65535U), count);
        AscendC::Muls(dst, t1, int32_t(b >> 16), count);
        vector_barrier();
        AscendC::ShiftRight(
            t4.template ReinterpretCast<uint32_t>(), t4.template ReinterpretCast<uint32_t>(), uint32_t(16), count);
        AscendC::Add(t3, t3, t5, count);
        vector_barrier();
        AscendC::Add(t3, t3, t4, count);
        vector_barrier();
        AscendC::ShiftRight(
            t3.template ReinterpretCast<uint32_t>(), t3.template ReinterpretCast<uint32_t>(), uint32_t(16), count);
        vector_barrier();
        AscendC::Add(dst, dst, t3, count);
        vector_barrier();
    }

    // A shared twiddle does not need a vector broadcast and per-lane splitting.
    __aicore__ inline void HighScalar(AscendC::LocalTensor<int32_t> dst, AscendC::LocalTensor<int32_t> a, uint32_t b)
    {
        const uint32_t count = Dynamic ? count_ : T;
        using namespace litefhe_u32_vec;
        if (b <= 65535U) {
            lo16(t0, a, count);
            hi16(t1, a, count);
            AscendC::Muls(t4, t0, static_cast<int32_t>(b), count);
            AscendC::Muls(t5, t1, static_cast<int32_t>(b), count);
            vector_barrier();
            hi16(t4, t4, count);
            AscendC::Add(t5, t5, t4, count);
            vector_barrier();
            hi16(dst, t5, count);
            return;
        }
        SplitScalarOperands(a, count);
        AscendC::Muls(t4, t0, int32_t(b & 65535U), count);
        AscendC::Muls(dst, t1, int32_t(b >> 16), count);
        AscendC::Muls(t5, t0, int32_t(b >> 16), count);
        AscendC::Muls(t3, t1, int32_t(b & 65535U), count);
        vector_barrier();
        FinishHigh(dst, count);
    }

    __aicore__ inline void Shoup(
        AscendC::LocalTensor<int32_t> dst, AscendC::LocalTensor<int32_t> src, uint32_t w, uint32_t s, uint32_t q)
    {
        const uint32_t count = Dynamic ? count_ : T;
        using namespace litefhe_u32_vec;
        if constexpr (Scheduled) {
            HighScalar(high, src, s);
            AscendC::Muls(low, src, static_cast<int32_t>(w), count);
            AscendC::Muls(t4, high, static_cast<int32_t>(q), count);
            vector_barrier();
            AscendC::Sub(t0, low, t4, count);
            vector_barrier();
            AscendC::Adds(t1, t0, -static_cast<int32_t>(q), count);
            vector_barrier();
            AscendC::ShiftRight(
                t2.template ReinterpretCast<uint32_t>(), t1.template ReinterpretCast<uint32_t>(), uint32_t(31), count);
            vector_barrier();
            AscendC::Muls(t3, t2, static_cast<int32_t>(q), count);
            vector_barrier();
            AscendC::Add(dst, t1, t3, count);
            vector_barrier();
            return;
        } else {
            AscendC::Duplicate(wv, static_cast<int32_t>(w), count);
            AscendC::Duplicate(sv, static_cast<int32_t>(s), count);
            ShoupVector(dst, src, wv, sv, q);
        }
    }

    // Per-lane twiddles, disjoint from scratch; same exact arithmetic as Shoup.
    __aicore__ inline void ShoupVector(
        AscendC::LocalTensor<int32_t> dst, AscendC::LocalTensor<int32_t> src, AscendC::LocalTensor<int32_t> weights,
        AscendC::LocalTensor<int32_t> shoups, uint32_t q)
    {
        static_assert(!ScalarTwiddle, "Per-lane Shoup needs full scratch");
        const uint32_t count = Dynamic ? count_ : T;
        using namespace litefhe_u32_vec;
        AscendC::Duplicate(qv, static_cast<int32_t>(q), count);
        vector_barrier();
        High(high, src, shoups);
        AscendC::Mul(low, src, weights, count);
        AscendC::Mul(t4, high, qv, count);
        vector_barrier();
        AscendC::Sub(t0, low, t4, count);
        vector_barrier();
        AscendC::Sub(t1, t0, qv, count);
        vector_barrier();
        auto bits = t2.template ReinterpretCast<uint32_t>();
        AscendC::ShiftRight(bits, t1.template ReinterpretCast<uint32_t>(), uint32_t(31), count);
        vector_barrier();
        AscendC::Mul(t3, t2, qv, count);
        vector_barrier();
        AscendC::Add(dst, t1, t3, count);
        vector_barrier();
    }

    __aicore__ inline void Add(
        AscendC::LocalTensor<int32_t> dst, AscendC::LocalTensor<int32_t> a, AscendC::LocalTensor<int32_t> b, uint32_t q)
    {
        const uint32_t count = Dynamic ? count_ : T;
        using namespace litefhe_u32_vec;
        AscendC::Duplicate(mv, static_cast<int32_t>(q), count);
        AscendC::Add(t0, a, b, count);
        vector_barrier();
        AscendC::Sub(t1, t0, mv, count);
        vector_barrier();
        AscendC::ShiftRight(
            t2.template ReinterpretCast<uint32_t>(), t1.template ReinterpretCast<uint32_t>(), uint32_t(31), count);
        vector_barrier();
        AscendC::Mul(t3, t2, mv, count);
        vector_barrier();
        AscendC::Add(dst, t1, t3, count);
        vector_barrier();
    }

    __aicore__ inline void Sub(
        AscendC::LocalTensor<int32_t> dst, AscendC::LocalTensor<int32_t> a, AscendC::LocalTensor<int32_t> b, uint32_t q)
    {
        const uint32_t count = Dynamic ? count_ : T;
        using namespace litefhe_u32_vec;
        AscendC::Duplicate(mv, static_cast<int32_t>(q), count);
        AscendC::Sub(t0, a, b, count);
        vector_barrier();
        AscendC::ShiftRight(
            t1.template ReinterpretCast<uint32_t>(), t0.template ReinterpretCast<uint32_t>(), uint32_t(31), count);
        vector_barrier();
        AscendC::Mul(t2, t1, mv, count);
        vector_barrier();
        AscendC::Add(dst, t0, t2, count);
        vector_barrier();
    }

    __aicore__ inline void ComputeBorrow(
        AscendC::LocalTensor<int32_t> a, AscendC::LocalTensor<int32_t> b, uint32_t count)
    {
        using namespace litefhe_u32_vec;
        AscendC::Sub(t0, a, b, count);
        bitwise_not32(t1, a, count);
        vector_barrier();
        bitwise_and32(t2, t1, b, count);
        bitwise_or32(t3, t1, b, count);
        vector_barrier();
        bitwise_and32(t3, t3, t0, count);
        vector_barrier();
        bitwise_or32(t2, t2, t3, count);
        vector_barrier();
    }

    // Unsigned borrow correction: (a-b + (a<b ? modulus : 0)) mod 2^32.
    __aicore__ inline void SubUnsigned(
        AscendC::LocalTensor<int32_t> dst, AscendC::LocalTensor<int32_t> a, AscendC::LocalTensor<int32_t> b,
        uint32_t modulus)
    {
        const uint32_t count = Dynamic ? count_ : T;
        using namespace litefhe_u32_vec;
        ComputeBorrow(a, b, count);
        AscendC::ShiftRight(
            t2.template ReinterpretCast<uint32_t>(), t2.template ReinterpretCast<uint32_t>(), uint32_t(31), count);
        AscendC::Duplicate(mv, static_cast<int32_t>(modulus), count);
        vector_barrier();
        AscendC::Mul(t2, t2, mv, count);
        vector_barrier();
        AscendC::Add(dst, t0, t2, count);
        vector_barrier();
    }

    // One conditional subtraction for ANY uint32 a and q < 2^31.
    // A negative signed a is necessarily >=q. Otherwise (a-q)'s sign
    // identifies the borrow. Keep the original sign before writing dst.
    __aicore__ inline void CSubUnsigned(AscendC::LocalTensor<int32_t> dst, AscendC::LocalTensor<int32_t> a, uint32_t q)
    {
        const uint32_t count = Dynamic ? count_ : T;
        using namespace litefhe_u32_vec;
        AscendC::ShiftRight(
            t1.template ReinterpretCast<uint32_t>(), a.template ReinterpretCast<uint32_t>(), uint32_t(31), count);
        AscendC::Adds(t0, a, -static_cast<int32_t>(q), count);
        vector_barrier();
        AscendC::ShiftRight(
            t2.template ReinterpretCast<uint32_t>(), t0.template ReinterpretCast<uint32_t>(), uint32_t(31), count);
        AscendC::Adds(t1, t1, int32_t(-1), count);
        vector_barrier();
        bitwise_and32(t2, t2, t1, count);
        vector_barrier();
        AscendC::Muls(t3, t2, static_cast<int32_t>(q), count);
        vector_barrier();
        AscendC::Add(dst, t0, t3, count);
        vector_barrier();
    }

    // Full uint32 comparison; dst/inputs must be disjoint from private scratch.
    __aicore__ inline void Less(
        AscendC::LocalTensor<int32_t> dst, AscendC::LocalTensor<int32_t> a, AscendC::LocalTensor<int32_t> b)
    {
        const uint32_t count = Dynamic ? count_ : T;
        ComputeBorrow(a, b, count);
        AscendC::ShiftRight(
            dst.template ReinterpretCast<uint32_t>(), t2.template ReinterpretCast<uint32_t>(), uint32_t(31), count);
        litefhe_u32_vec::vector_barrier();
    }

    // Exact legacy centered switch, including uint32 wrap and one correction.
    // src and half < 2^31; diff may be ANY uint32. dst may alias src.
    __aicore__ inline void Switch(
        AscendC::LocalTensor<int32_t> dst, AscendC::LocalTensor<int32_t> src, uint32_t half, uint32_t diff, uint32_t q)
    {
        const uint32_t count = Dynamic ? count_ : T;
        using namespace litefhe_u32_vec;
        AscendC::Duplicate(sv, static_cast<int32_t>(half), count);
        AscendC::Duplicate(wv, static_cast<int32_t>(diff), count);
        AscendC::Duplicate(qv, static_cast<int32_t>(q), count);
        vector_barrier();
        AscendC::Sub(t0, sv, src, count);
        vector_barrier();
        AscendC::ShiftRight(
            t0.template ReinterpretCast<uint32_t>(), t0.template ReinterpretCast<uint32_t>(), uint32_t(31), count);
        vector_barrier();
        AscendC::Mul(low, t0, wv, count);
        vector_barrier();
        AscendC::Add(high, src, low, count);
        vector_barrier();
        Less(wv, high, src); // carry of the addition
        Less(sv, high, qv);
        AscendC::Duplicate(t4, int32_t(1), count);
        vector_barrier();
        AscendC::Sub(sv, t4, sv, count);
        vector_barrier();
        bitwise_or32(t4, wv, sv, count);
        vector_barrier();
        AscendC::Mul(t5, t4, qv, count);
        vector_barrier();
        AscendC::Sub(dst, high, t5, count);
        vector_barrier();
    }

    // Exact existing lazy butterfly for a,b in [0,2q), q < 2^31.
    // product is caller-owned scratch, disjoint from a and b.
    __aicore__ inline void Forward(
        AscendC::LocalTensor<int32_t> a, AscendC::LocalTensor<int32_t> b, AscendC::LocalTensor<int32_t> product,
        uint32_t w, uint32_t s, uint32_t q, bool canonical31 = false)
    {
        const uint32_t count = Dynamic ? count_ : T;
        using namespace litefhe_u32_vec;
        Shoup(product, b, w, s, q);
        if (canonical31 && q >= 0x40000000U) {
            // The ordinary-residue NTT keeps 31-bit rows canonical at every
            // stage. Both signed corrections fit int32; no unsigned borrow
            // or overflowing addition modulo 2q is necessary.
            Sub(b, a, product, q);
            Add(a, a, product, q);
        } else if (q < 0x40000000U) {
            Sub(b, a, product, 2 * q);
            Add(a, a, product, 2 * q);
        } else {
            SubUnsigned(b, a, product, 2 * q);
            // (a+product) mod 2q = (a-(2q-product)) mod 2q.
            // This avoids overflowing a uint32 addition for 31-bit P primes.
            AscendC::Duplicate(mv, static_cast<int32_t>(2 * q), count);
            vector_barrier();
            AscendC::Sub(product, mv, product, count);
            vector_barrier();
            SubUnsigned(a, a, product, 2 * q);
        }
    }

    __aicore__ inline void InverseHalfSumDiff(
        AscendC::LocalTensor<int32_t> a, AscendC::LocalTensor<int32_t> b, AscendC::LocalTensor<int32_t> difference,
        uint32_t q, bool canonical31)
    {
        const uint32_t count = Dynamic ? count_ : T;
        using namespace litefhe_u32_vec;
        if (canonical31 && q >= 0x40000000U) {
            Sub(difference, a, b, q);
            Add(a, a, b, q);
        } else if (q < 0x40000000U) {
            Sub(difference, a, b, 2 * q);
            Add(a, a, b, 2 * q);
        } else {
            SubUnsigned(difference, a, b, 2 * q);
            AscendC::Duplicate(mv, static_cast<int32_t>(2 * q), count);
            vector_barrier();
            AscendC::Sub(b, mv, b, count);
            vector_barrier();
            SubUnsigned(a, a, b, 2 * q);
        }
        AscendC::ShiftLeft(
            t0.template ReinterpretCast<uint32_t>(), a.template ReinterpretCast<uint32_t>(), uint32_t(31), count);
        vector_barrier();
        AscendC::ShiftRight(
            t0.template ReinterpretCast<uint32_t>(), t0.template ReinterpretCast<uint32_t>(), uint32_t(31), count);
        AscendC::ShiftRight(
            a.template ReinterpretCast<uint32_t>(), a.template ReinterpretCast<uint32_t>(), uint32_t(1), count);
        AscendC::Duplicate(mv, static_cast<int32_t>((q >> 1) + 1), count);
        vector_barrier();
        AscendC::Mul(t0, t0, mv, count);
        vector_barrier();
        AscendC::Add(a, a, t0, count);
        vector_barrier();
    }

    // Per-lane inverse twiddles. Caller tensors must not alias private scratch.
    __aicore__ inline void InverseVector(
        AscendC::LocalTensor<int32_t> a, AscendC::LocalTensor<int32_t> b, AscendC::LocalTensor<int32_t> difference,
        AscendC::LocalTensor<int32_t> weights, AscendC::LocalTensor<int32_t> shoups, uint32_t q,
        bool canonical31 = false)
    {
        InverseHalfSumDiff(a, b, difference, q, canonical31);
        ShoupVector(b, difference, weights, shoups, q);
    }

    // Same lazy inverse butterfly as butt_intt_scalar, including the parity
    // correction after halving. Inputs are in [0,2q), q < 2^31.
    __aicore__ inline void Inverse(
        AscendC::LocalTensor<int32_t> a, AscendC::LocalTensor<int32_t> b, AscendC::LocalTensor<int32_t> difference,
        uint32_t w, uint32_t s, uint32_t q, bool canonical31 = false)
    {
        InverseHalfSumDiff(a, b, difference, q, canonical31);
        Shoup(b, difference, w, s, q);
    }

private:
    uint32_t count_ = T;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf_;
    AscendC::LocalTensor<int32_t> t0, t1, t2, t3, t4, t5;
    AscendC::LocalTensor<int32_t> wv, sv, qv, low, high, mv;
};
} // namespace litefhe_simd
