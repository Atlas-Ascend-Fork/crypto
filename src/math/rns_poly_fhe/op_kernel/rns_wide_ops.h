/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_RNS_POLY_FHE_WIDE_OPS_H
#define CANN_CRYPTO_RNS_POLY_FHE_WIDE_OPS_H

#include "rns_vec_ops.h"

namespace cann_crypto_rns_vec {

// Exact 64-bit integer product, MAC, and Barrett reduction over (lo, hi) uint32 pairs.
// Total UB footprint: (6 + 11) * T * 4 bytes (68 KB at T=1024).
template <uint32_t T>
class RnsWideOps {
public:
    __aicore__ inline void Init(AscendC::TPipe& pipe)
    {
        mod_.Init(pipe);
        pipe.InitBuffer(buf_, 11U * T * sizeof(uint32_t));
        v_ = buf_.template Get<int32_t>();
    }

    __aicore__ inline RnsModOps<T>& Mod() { return mod_; }

    __aicore__ inline void Product(
        AscendC::LocalTensor<int32_t> lo, AscendC::LocalTensor<int32_t> hi, AscendC::LocalTensor<int32_t> a,
        AscendC::LocalTensor<int32_t> b)
    {
        mod_.High(hi, a, b);
        AscendC::Mul(lo, a, b, T);
        vec_barrier();
    }

    __aicore__ inline void Mac(
        AscendC::LocalTensor<int32_t> lo, AscendC::LocalTensor<int32_t> hi, AscendC::LocalTensor<int32_t> a,
        AscendC::LocalTensor<int32_t> b)
    {
        Product(v_[T], v_, a, b);
        AscendC::Add(v_[2U * T], lo, v_[T], T);
        vec_barrier();
        mod_.Less(v_[3U * T], v_[2U * T], lo);
        AscendC::Add(hi, hi, v_, T);
        vec_barrier();
        AscendC::Add(hi, hi, v_[3U * T], T);
        AscendC::Adds(lo, v_[2U * T], 0, T);
        vec_barrier();
    }

    // Short exact Barrett for x = (hi << 32) | lo with floor(x / 2^s) < 2^31, s = floor(log2(q)) - 1.
    // Valid for single canonical product with q <= 2^29, or up to 2 products with q <= 2^28.
    __aicore__ inline void ReduceBounded(
        AscendC::LocalTensor<int32_t> dst, AscendC::LocalTensor<int32_t> lo, AscendC::LocalTensor<int32_t> hi,
        uint32_t q, uint64_t mu)
    {
        const uint32_t shift = 30U - static_cast<uint32_t>(__builtin_clz(q));
        const uint32_t reciprocal = static_cast<uint32_t>(mu >> (32U - shift));
        ExtractShiftedLow(lo, hi, shift);
        mod_.HighScalar31(v_[T], v_, reciprocal);
        AscendC::Muls(v_[2U * T], v_[T], static_cast<int32_t>(q), T);
        vec_barrier();
        AscendC::Sub(v_[3U * T], lo, v_[2U * T], T);
        vec_barrier();
        mod_.CSubUnsigned(dst, v_[3U * T], q);
    }

    // Short exact Barrett for canonical product x < q^2 with q <= floor(2^32 / 3) = 0x55555555
    // and q not a power of 2 (all odd moduli in (2^29, 0x55555555]). Remainder < 3q < 2^32.
    __aicore__ inline void ReduceProduct30(
        AscendC::LocalTensor<int32_t> dst, AscendC::LocalTensor<int32_t> lo, AscendC::LocalTensor<int32_t> hi,
        uint32_t q, uint64_t mu)
    {
        const uint32_t shift = 31U - static_cast<uint32_t>(__builtin_clz(q));
        const uint32_t reciprocal = static_cast<uint32_t>(mu >> (32U - shift));
        ExtractShiftedLow(lo, hi, shift);
        mod_.HighScalar(v_[T], v_, reciprocal);
        AscendC::Muls(v_[2U * T], v_[T], static_cast<int32_t>(q), T);
        vec_barrier();
        AscendC::Sub(v_[3U * T], lo, v_[2U * T], T);
        vec_barrier();
        mod_.CSubUnsigned(dst, v_[3U * T], q);
        mod_.CSubUnsigned(dst, dst, q);
    }

    // Exact 64-bit Barrett reduction for ANY uint64 x and ANY 1 < q < 2^31.
    __aicore__ inline void Reduce(
        AscendC::LocalTensor<int32_t> dst, AscendC::LocalTensor<int32_t> lo, AscendC::LocalTensor<int32_t> hi,
        uint32_t q, uint64_t mu)
    {
        const uint32_t mu0 = static_cast<uint32_t>(mu);
        const uint32_t mu1 = static_cast<uint32_t>(mu >> 32U);
        ComputeQuotientLow(lo, hi, mu0, mu1);
        AscendC::Duplicate(v_[10U * T], static_cast<int32_t>(q), T);
        vec_barrier();
        AscendC::Mul(v_[9U * T], v_[9U * T], v_[10U * T], T);
        vec_barrier();
        AscendC::Sub(dst, lo, v_[9U * T], T);
        vec_barrier();
        mod_.CSubUnsigned(dst, dst, q);
        mod_.CSubUnsigned(dst, dst, q);
    }

    __aicore__ inline void ReduceSingleProduct(
        AscendC::LocalTensor<int32_t> dst, AscendC::LocalTensor<int32_t> lo, AscendC::LocalTensor<int32_t> hi,
        uint32_t q, uint64_t mu)
    {
        if (q <= 0x20000000U) {
            ReduceBounded(dst, lo, hi, q, mu);
        } else if (q <= 0x55555555U && (q & (q - 1U)) != 0U) {
            ReduceProduct30(dst, lo, hi, q, mu);
        } else {
            Reduce(dst, lo, hi, q, mu);
        }
    }

    __aicore__ inline void ReduceSum(
        AscendC::LocalTensor<int32_t> dst, AscendC::LocalTensor<int32_t> lo, AscendC::LocalTensor<int32_t> hi,
        uint32_t q, uint64_t mu, uint32_t term_count)
    {
        if (term_count <= 1U) {
            ReduceSingleProduct(dst, lo, hi, q, mu);
        } else if (q <= 0x10000000U && term_count <= 2U) {
            ReduceBounded(dst, lo, hi, q, mu);
        } else {
            Reduce(dst, lo, hi, q, mu);
        }
    }

    __aicore__ inline void Add(
        AscendC::LocalTensor<int32_t> dst, AscendC::LocalTensor<int32_t> a, AscendC::LocalTensor<int32_t> b, uint32_t q)
    {
        mod_.Add(dst, a, b, q);
    }

private:
    __aicore__ inline void ExtractShiftedLow(
        AscendC::LocalTensor<int32_t> lo, AscendC::LocalTensor<int32_t> hi, uint32_t shift)
    {
        if (shift != 0U) {
            AscendC::ShiftRight(
                v_.template ReinterpretCast<uint32_t>(), lo.template ReinterpretCast<uint32_t>(), shift, T);
            AscendC::ShiftLeft(
                v_[T].template ReinterpretCast<uint32_t>(), hi.template ReinterpretCast<uint32_t>(), 32U - shift, T);
            vec_barrier();
            AscendC::Add(v_, v_, v_[T], T);
            vec_barrier();
        } else {
            AscendC::Adds(v_, lo, 0, T);
            vec_barrier();
        }
    }

    // Computes low 32 bits of floor(((hi << 32) | lo) * ((mu1 << 32) | mu0) / 2^64) into v_[9 * T].
    __aicore__ inline void ComputeQuotientLow(
        AscendC::LocalTensor<int32_t> lo, AscendC::LocalTensor<int32_t> hi, uint32_t mu0, uint32_t mu1)
    {
        AscendC::Duplicate(v_, static_cast<int32_t>(mu0), T);
        AscendC::Duplicate(v_[T], static_cast<int32_t>(mu1), T);
        vec_barrier();
        mod_.HighScalar(v_[2U * T], lo, mu0);
        AscendC::Mul(v_[3U * T], lo, v_[T], T);
        AscendC::Mul(v_[4U * T], hi, v_, T);
        vec_barrier();
        AscendC::Add(v_[10U * T], v_[2U * T], v_[3U * T], T);
        vec_barrier();
        mod_.Less(v_[5U * T], v_[10U * T], v_[2U * T]);
        AscendC::Add(v_[9U * T], v_[10U * T], v_[4U * T], T);
        vec_barrier();
        mod_.Less(v_[6U * T], v_[9U * T], v_[10U * T]);
        AscendC::Add(v_[5U * T], v_[5U * T], v_[6U * T], T);
        vec_barrier();
        mod_.HighScalar(v_[7U * T], lo, mu1);
        mod_.HighScalar(v_[8U * T], hi, mu0);
        AscendC::Mul(v_[9U * T], hi, v_[T], T);
        vec_barrier();
        AscendC::Add(v_[9U * T], v_[9U * T], v_[7U * T], T);
        vec_barrier();
        AscendC::Add(v_[9U * T], v_[9U * T], v_[8U * T], T);
        vec_barrier();
        AscendC::Add(v_[9U * T], v_[9U * T], v_[5U * T], T);
        vec_barrier();
    }

    RnsModOps<T> mod_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf_;
    AscendC::LocalTensor<int32_t> v_;
};

} // namespace cann_crypto_rns_vec

#endif // CANN_CRYPTO_RNS_POLY_FHE_WIDE_OPS_H
