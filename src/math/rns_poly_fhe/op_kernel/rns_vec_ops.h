/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_RNS_POLY_FHE_VEC_OPS_H
#define CANN_CRYPTO_RNS_POLY_FHE_VEC_OPS_H

#include "kernel_operator.h"

namespace cann_crypto_rns_vec {

__aicore__ inline void vec_barrier() { AscendC::PipeBarrier<PIPE_V>(); }

__aicore__ inline void extract_lo16(
    AscendC::LocalTensor<int32_t> dst, AscendC::LocalTensor<int32_t> src, uint32_t count)
{
    auto dst_u32 = dst.template ReinterpretCast<uint32_t>();
    auto src_u32 = src.template ReinterpretCast<uint32_t>();
    AscendC::ShiftLeft(dst_u32, src_u32, static_cast<uint32_t>(16), count);
    vec_barrier();
    AscendC::ShiftRight(dst_u32, dst_u32, static_cast<uint32_t>(16), count);
    vec_barrier();
}

__aicore__ inline void extract_hi16(
    AscendC::LocalTensor<int32_t> dst, AscendC::LocalTensor<int32_t> src, uint32_t count)
{
    AscendC::ShiftRight(
        dst.template ReinterpretCast<uint32_t>(), src.template ReinterpretCast<uint32_t>(), static_cast<uint32_t>(16),
        count);
    vec_barrier();
}

__aicore__ inline void bit_and32(
    AscendC::LocalTensor<int32_t> dst, AscendC::LocalTensor<int32_t> lhs, AscendC::LocalTensor<int32_t> rhs,
    uint32_t count)
{
    AscendC::And(
        dst.template ReinterpretCast<uint16_t>(), lhs.template ReinterpretCast<uint16_t>(),
        rhs.template ReinterpretCast<uint16_t>(), count * 2U);
}

__aicore__ inline void bit_or32(
    AscendC::LocalTensor<int32_t> dst, AscendC::LocalTensor<int32_t> lhs, AscendC::LocalTensor<int32_t> rhs,
    uint32_t count)
{
    AscendC::Or(
        dst.template ReinterpretCast<uint16_t>(), lhs.template ReinterpretCast<uint16_t>(),
        rhs.template ReinterpretCast<uint16_t>(), count * 2U);
}

__aicore__ inline void bit_not32(AscendC::LocalTensor<int32_t> dst, AscendC::LocalTensor<int32_t> src, uint32_t count)
{
    AscendC::Not(dst.template ReinterpretCast<uint16_t>(), src.template ReinterpretCast<uint16_t>(), count * 2U);
}

// Compact 6-tile (24 KB at T=1024) exact 31-bit modular vector arithmetic unit.
// All operands are canonical uint32 residues in [0, q) with 1 < q < 2^31.
template <uint32_t T>
class RnsModOps {
public:
    __aicore__ inline void Init(AscendC::TPipe& pipe)
    {
        pipe.InitBuffer(buf_, 6U * T * sizeof(uint32_t));
        auto base = buf_.template Get<int32_t>();
        t0_ = base[0U * T];
        t1_ = base[1U * T];
        t2_ = base[2U * T];
        t3_ = base[3U * T];
        t4_ = base[4U * T];
        t5_ = base[5U * T];
    }

    // Unsigned high 32 bits of a * b. dst must be disjoint from internal scratch.
    __aicore__ inline void High(
        AscendC::LocalTensor<int32_t> dst, AscendC::LocalTensor<int32_t> a, AscendC::LocalTensor<int32_t> b)
    {
        AscendC::ShiftLeft(t0_.template ReinterpretCast<uint32_t>(), a.template ReinterpretCast<uint32_t>(), 16U, T);
        AscendC::ShiftRight(t1_.template ReinterpretCast<uint32_t>(), a.template ReinterpretCast<uint32_t>(), 16U, T);
        AscendC::ShiftLeft(t2_.template ReinterpretCast<uint32_t>(), b.template ReinterpretCast<uint32_t>(), 16U, T);
        AscendC::ShiftRight(t3_.template ReinterpretCast<uint32_t>(), b.template ReinterpretCast<uint32_t>(), 16U, T);
        vec_barrier();
        AscendC::ShiftRight(t0_.template ReinterpretCast<uint32_t>(), t0_.template ReinterpretCast<uint32_t>(), 16U, T);
        AscendC::ShiftRight(t2_.template ReinterpretCast<uint32_t>(), t2_.template ReinterpretCast<uint32_t>(), 16U, T);
        vec_barrier();
        AscendC::Mul(t4_, t0_, t2_, T);
        AscendC::Mul(dst, t1_, t3_, T);
        AscendC::Mul(t5_, t0_, t3_, T);
        AscendC::Mul(t3_, t1_, t2_, T);
        vec_barrier();
        FinishHigh(dst);
    }

    // Unsigned high 32 bits of a * b for a <= 2^31 and b <= 2^31 (single cross carry).
    // Never touches t2_.
    __aicore__ inline void HighScalar31(AscendC::LocalTensor<int32_t> dst, AscendC::LocalTensor<int32_t> a, uint32_t b)
    {
        SplitLimbs16(a);
        AscendC::Muls(t4_, t0_, static_cast<int32_t>(b & 65535U), T);
        AscendC::Muls(t5_, t0_, static_cast<int32_t>(b >> 16U), T);
        AscendC::Muls(t3_, t1_, static_cast<int32_t>(b & 65535U), T);
        AscendC::Muls(dst, t1_, static_cast<int32_t>(b >> 16U), T);
        vec_barrier();
        AscendC::ShiftRight(t4_.template ReinterpretCast<uint32_t>(), t4_.template ReinterpretCast<uint32_t>(), 16U, T);
        AscendC::Add(t3_, t3_, t5_, T);
        vec_barrier();
        AscendC::Add(t3_, t3_, t4_, T);
        vec_barrier();
        AscendC::ShiftRight(t3_.template ReinterpretCast<uint32_t>(), t3_.template ReinterpretCast<uint32_t>(), 16U, T);
        vec_barrier();
        AscendC::Add(dst, dst, t3_, T);
        vec_barrier();
    }

    // Unsigned high 32 bits of a * b for arbitrary uint32 a and scalar uint32 b.
    // Never touches t2_.
    __aicore__ inline void HighScalar(AscendC::LocalTensor<int32_t> dst, AscendC::LocalTensor<int32_t> a, uint32_t b)
    {
        if (b <= 65535U) {
            SplitLimbs16(a);
            AscendC::Muls(t4_, t0_, static_cast<int32_t>(b), T);
            AscendC::Muls(t5_, t1_, static_cast<int32_t>(b), T);
            vec_barrier();
            extract_hi16(t4_, t4_, T);
            AscendC::Add(t5_, t5_, t4_, T);
            vec_barrier();
            extract_hi16(dst, t5_, T);
            return;
        }
        SplitLimbs16(a);
        AscendC::Muls(t4_, t0_, static_cast<int32_t>(b & 65535U), T);
        AscendC::Muls(dst, t1_, static_cast<int32_t>(b >> 16U), T);
        AscendC::Muls(t5_, t0_, static_cast<int32_t>(b >> 16U), T);
        AscendC::Muls(t3_, t1_, static_cast<int32_t>(b & 65535U), T);
        vec_barrier();
        FinishHigh(dst);
    }

    // Exact Shoup modular constant multiply: (src * w) mod q for any uint32 src, w < q < 2^31.
    __aicore__ inline void Shoup(
        AscendC::LocalTensor<int32_t> dst, AscendC::LocalTensor<int32_t> src, uint32_t w, uint32_t w_shoup, uint32_t q)
    {
        HighScalar(t2_, src, w_shoup);
        AscendC::Muls(t5_, src, static_cast<int32_t>(w), T);
        AscendC::Muls(t4_, t2_, static_cast<int32_t>(q), T);
        vec_barrier();
        AscendC::Sub(t0_, t5_, t4_, T);
        vec_barrier();
        AscendC::Adds(t1_, t0_, -static_cast<int32_t>(q), T);
        vec_barrier();
        AscendC::ShiftRight(t2_.template ReinterpretCast<uint32_t>(), t1_.template ReinterpretCast<uint32_t>(), 31U, T);
        vec_barrier();
        AscendC::Muls(t3_, t2_, static_cast<int32_t>(q), T);
        vec_barrier();
        AscendC::Add(dst, t1_, t3_, T);
        vec_barrier();
    }

    // Exact canonical modular addition for a, b in [0, q) with q < 2^31.
    __aicore__ inline void Add(
        AscendC::LocalTensor<int32_t> dst, AscendC::LocalTensor<int32_t> a, AscendC::LocalTensor<int32_t> b, uint32_t q)
    {
        AscendC::Duplicate(t5_, static_cast<int32_t>(q), T);
        AscendC::Add(t0_, a, b, T);
        vec_barrier();
        AscendC::Sub(t1_, t0_, t5_, T);
        vec_barrier();
        AscendC::ShiftRight(t2_.template ReinterpretCast<uint32_t>(), t1_.template ReinterpretCast<uint32_t>(), 31U, T);
        vec_barrier();
        AscendC::Mul(t3_, t2_, t5_, T);
        vec_barrier();
        AscendC::Add(dst, t1_, t3_, T);
        vec_barrier();
    }

    // Exact canonical modular subtraction for a, b in [0, q) with q < 2^31.
    __aicore__ inline void Sub(
        AscendC::LocalTensor<int32_t> dst, AscendC::LocalTensor<int32_t> a, AscendC::LocalTensor<int32_t> b, uint32_t q)
    {
        AscendC::Duplicate(t5_, static_cast<int32_t>(q), T);
        AscendC::Sub(t0_, a, b, T);
        vec_barrier();
        AscendC::ShiftRight(t1_.template ReinterpretCast<uint32_t>(), t0_.template ReinterpretCast<uint32_t>(), 31U, T);
        vec_barrier();
        AscendC::Mul(t2_, t1_, t5_, T);
        vec_barrier();
        AscendC::Add(dst, t0_, t2_, T);
        vec_barrier();
    }

    // One conditional subtraction for any uint32 a and q < 2^31.
    __aicore__ inline void CSubUnsigned(AscendC::LocalTensor<int32_t> dst, AscendC::LocalTensor<int32_t> a, uint32_t q)
    {
        AscendC::ShiftRight(t1_.template ReinterpretCast<uint32_t>(), a.template ReinterpretCast<uint32_t>(), 31U, T);
        AscendC::Adds(t0_, a, -static_cast<int32_t>(q), T);
        vec_barrier();
        AscendC::ShiftRight(t2_.template ReinterpretCast<uint32_t>(), t0_.template ReinterpretCast<uint32_t>(), 31U, T);
        AscendC::Adds(t1_, t1_, static_cast<int32_t>(-1), T);
        vec_barrier();
        bit_and32(t2_, t2_, t1_, T);
        vec_barrier();
        AscendC::Muls(t3_, t2_, static_cast<int32_t>(q), T);
        vec_barrier();
        AscendC::Add(dst, t0_, t3_, T);
        vec_barrier();
    }

    // Unsigned comparison dst = (a < b ? 1 : 0).
    __aicore__ inline void Less(
        AscendC::LocalTensor<int32_t> dst, AscendC::LocalTensor<int32_t> a, AscendC::LocalTensor<int32_t> b)
    {
        AscendC::Sub(t0_, a, b, T);
        bit_not32(t1_, a, T);
        vec_barrier();
        bit_and32(t2_, t1_, b, T);
        bit_or32(t3_, t1_, b, T);
        vec_barrier();
        bit_and32(t3_, t3_, t0_, T);
        vec_barrier();
        bit_or32(t2_, t2_, t3_, T);
        vec_barrier();
        AscendC::ShiftRight(dst.template ReinterpretCast<uint32_t>(), t2_.template ReinterpretCast<uint32_t>(), 31U, T);
        vec_barrier();
    }

private:
    __aicore__ inline void SplitLimbs16(AscendC::LocalTensor<int32_t> a)
    {
        AscendC::ShiftLeft(t0_.template ReinterpretCast<uint32_t>(), a.template ReinterpretCast<uint32_t>(), 16U, T);
        AscendC::ShiftRight(t1_.template ReinterpretCast<uint32_t>(), a.template ReinterpretCast<uint32_t>(), 16U, T);
        vec_barrier();
        AscendC::ShiftRight(t0_.template ReinterpretCast<uint32_t>(), t0_.template ReinterpretCast<uint32_t>(), 16U, T);
        vec_barrier();
    }

    __aicore__ inline void FinishHigh(AscendC::LocalTensor<int32_t> dst)
    {
        extract_hi16(t4_, t4_, T);
        AscendC::Add(t3_, t3_, t4_, T);
        vec_barrier();
        AscendC::ShiftLeft(t0_.template ReinterpretCast<uint32_t>(), t3_.template ReinterpretCast<uint32_t>(), 16U, T);
        AscendC::ShiftRight(t1_.template ReinterpretCast<uint32_t>(), t3_.template ReinterpretCast<uint32_t>(), 16U, T);
        vec_barrier();
        AscendC::ShiftRight(t0_.template ReinterpretCast<uint32_t>(), t0_.template ReinterpretCast<uint32_t>(), 16U, T);
        vec_barrier();
        AscendC::Add(t5_, t5_, t0_, T);
        AscendC::Add(dst, dst, t1_, T);
        vec_barrier();
        extract_hi16(t5_, t5_, T);
        AscendC::Add(dst, dst, t5_, T);
        vec_barrier();
    }

    AscendC::TBuf<AscendC::TPosition::VECCALC> buf_;
    AscendC::LocalTensor<int32_t> t0_;
    AscendC::LocalTensor<int32_t> t1_;
    AscendC::LocalTensor<int32_t> t2_;
    AscendC::LocalTensor<int32_t> t3_;
    AscendC::LocalTensor<int32_t> t4_;
    AscendC::LocalTensor<int32_t> t5_;
};

} // namespace cann_crypto_rns_vec

#endif // CANN_CRYPTO_RNS_POLY_FHE_VEC_OPS_H
