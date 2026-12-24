/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_RNS_POLY_FHE_SMALL_MAC_H
#define CANN_CRYPTO_RNS_POLY_FHE_SMALL_MAC_H

#include "rns_common_u32.h"
#include "rns_vec_ops.h"

namespace cann_crypto_rns_vec {

// Short exact reduction for <= 8 canonical products with q <= 2^29 (or <= 32 with q <= 2^28).
// Remainder fits uint32 and is canonicalized by Shoup-by-1.
template <uint32_t T>
class RnsSumReducer {
public:
    __aicore__ inline void Init(AscendC::TPipe& pipe)
    {
        mod_.Init(pipe);
        pipe.InitBuffer(buf_, 4U * T * sizeof(uint32_t));
    }

    __aicore__ inline RnsModOps<T>& Mod() { return mod_; }

    __aicore__ inline void Reduce(
        AscendC::LocalTensor<int32_t> dst, AscendC::LocalTensor<int32_t> lo, AscendC::LocalTensor<int32_t> hi,
        uint32_t q, uint64_t mu)
    {
        if (q == 0U || q == 1U) {
            return;
        }
        auto z = buf_.template Get<int32_t>();
        auto zh = z[T];
        auto quot = z[2U * T];
        auto rem = z[3U * T];
        const uint32_t s = 30U - static_cast<uint32_t>(__builtin_clz(q));
        const uint32_t u = static_cast<uint32_t>(mu >> (32U - s));
        if (s != 0U) {
            AscendC::ShiftRight(z.template ReinterpretCast<uint32_t>(), lo.template ReinterpretCast<uint32_t>(), s, T);
            AscendC::ShiftLeft(
                quot.template ReinterpretCast<uint32_t>(), hi.template ReinterpretCast<uint32_t>(), 32U - s, T);
            AscendC::ShiftRight(zh.template ReinterpretCast<uint32_t>(), hi.template ReinterpretCast<uint32_t>(), s, T);
            vec_barrier();
            AscendC::Add(z, z, quot, T);
            vec_barrier();
        } else {
            AscendC::Adds(z, lo, 0, T);
            AscendC::Adds(zh, hi, 0, T);
            vec_barrier();
        }
        mod_.HighScalar(quot, z, u);
        AscendC::Muls(zh, zh, static_cast<int32_t>(u), T);
        vec_barrier();
        AscendC::Add(quot, quot, zh, T);
        vec_barrier();
        AscendC::Muls(quot, quot, static_cast<int32_t>(q), T);
        vec_barrier();
        AscendC::Sub(rem, lo, quot, T);
        vec_barrier();
        mod_.Shoup(dst, rem, 1U, cann_crypto_rns_u32::shoup_from_const_u32(1U, q), q);
    }

private:
    RnsModOps<T> mod_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf_;
};

// Radix-2^16 deferred-carry accumulator for up to 8 canonical products with q <= 2^29.
// Normalizes columns every 4 products so c0, c1, c2 never overflow uint32.
template <uint32_t T>
class RnsSmallMac {
public:
    __aicore__ inline void Init(AscendC::TPipe& pipe) { pipe.InitBuffer(buf_, 6U * T * sizeof(uint32_t)); }

    __aicore__ inline void Accumulate(
        AscendC::LocalTensor<int32_t> c0, AscendC::LocalTensor<int32_t> c1, AscendC::LocalTensor<int32_t> c2,
        AscendC::LocalTensor<int32_t> a, AscendC::LocalTensor<int32_t> b)
    {
        auto al = buf_.template Get<int32_t>();
        auto ah = al[T];
        auto bl = al[2U * T];
        auto bh = al[3U * T];
        auto cross = al[4U * T];
        auto p00 = al[5U * T];
        AscendC::ShiftLeft(al.template ReinterpretCast<uint32_t>(), a.template ReinterpretCast<uint32_t>(), 16U, T);
        AscendC::ShiftRight(ah.template ReinterpretCast<uint32_t>(), a.template ReinterpretCast<uint32_t>(), 16U, T);
        AscendC::ShiftLeft(bl.template ReinterpretCast<uint32_t>(), b.template ReinterpretCast<uint32_t>(), 16U, T);
        AscendC::ShiftRight(bh.template ReinterpretCast<uint32_t>(), b.template ReinterpretCast<uint32_t>(), 16U, T);
        vec_barrier();
        AscendC::ShiftRight(al.template ReinterpretCast<uint32_t>(), al.template ReinterpretCast<uint32_t>(), 16U, T);
        AscendC::ShiftRight(bl.template ReinterpretCast<uint32_t>(), bl.template ReinterpretCast<uint32_t>(), 16U, T);
        vec_barrier();
        AscendC::Mul(p00, al, bl, T);
        AscendC::Mul(cross, al, bh, T);
        vec_barrier();
        AscendC::Mul(al, ah, bl, T);
        AscendC::Mul(ah, ah, bh, T);
        vec_barrier();
        AscendC::Add(cross, cross, al, T);
        AscendC::ShiftRight(bl.template ReinterpretCast<uint32_t>(), p00.template ReinterpretCast<uint32_t>(), 16U, T);
        AscendC::ShiftLeft(p00.template ReinterpretCast<uint32_t>(), p00.template ReinterpretCast<uint32_t>(), 16U, T);
        vec_barrier();
        AscendC::ShiftRight(p00.template ReinterpretCast<uint32_t>(), p00.template ReinterpretCast<uint32_t>(), 16U, T);
        AscendC::Add(cross, cross, bl, T);
        AscendC::Add(c2, c2, ah, T);
        vec_barrier();
        AscendC::Add(c0, c0, p00, T);
        AscendC::Add(c1, c1, cross, T);
        vec_barrier();
    }

    __aicore__ inline void Normalize(
        AscendC::LocalTensor<int32_t> c0, AscendC::LocalTensor<int32_t> c1, AscendC::LocalTensor<int32_t> c2)
    {
        auto tmp = buf_.template Get<int32_t>();
        AscendC::ShiftRight(tmp.template ReinterpretCast<uint32_t>(), c0.template ReinterpretCast<uint32_t>(), 16U, T);
        AscendC::ShiftLeft(c0.template ReinterpretCast<uint32_t>(), c0.template ReinterpretCast<uint32_t>(), 16U, T);
        vec_barrier();
        AscendC::Add(c1, c1, tmp, T);
        AscendC::ShiftRight(c0.template ReinterpretCast<uint32_t>(), c0.template ReinterpretCast<uint32_t>(), 16U, T);
        vec_barrier();
        AscendC::ShiftRight(tmp.template ReinterpretCast<uint32_t>(), c1.template ReinterpretCast<uint32_t>(), 16U, T);
        AscendC::ShiftLeft(c1.template ReinterpretCast<uint32_t>(), c1.template ReinterpretCast<uint32_t>(), 16U, T);
        vec_barrier();
        AscendC::Add(c2, c2, tmp, T);
        AscendC::ShiftRight(c1.template ReinterpretCast<uint32_t>(), c1.template ReinterpretCast<uint32_t>(), 16U, T);
        vec_barrier();
    }

    __aicore__ inline void Finish(
        AscendC::LocalTensor<int32_t> dst, AscendC::LocalTensor<int32_t> c0, AscendC::LocalTensor<int32_t> c1,
        AscendC::LocalTensor<int32_t> c2, uint32_t q, uint64_t mu, RnsSumReducer<T>& reducer)
    {
        auto lo = buf_.template Get<int32_t>();
        auto hi = lo[T];
        auto middle = lo[2U * T];
        auto tmp = lo[3U * T];
        AscendC::ShiftRight(
            middle.template ReinterpretCast<uint32_t>(), c0.template ReinterpretCast<uint32_t>(), 16U, T);
        AscendC::ShiftLeft(lo.template ReinterpretCast<uint32_t>(), c0.template ReinterpretCast<uint32_t>(), 16U, T);
        vec_barrier();
        AscendC::Add(middle, middle, c1, T);
        AscendC::ShiftRight(lo.template ReinterpretCast<uint32_t>(), lo.template ReinterpretCast<uint32_t>(), 16U, T);
        vec_barrier();
        AscendC::ShiftRight(
            hi.template ReinterpretCast<uint32_t>(), middle.template ReinterpretCast<uint32_t>(), 16U, T);
        AscendC::ShiftLeft(
            tmp.template ReinterpretCast<uint32_t>(), middle.template ReinterpretCast<uint32_t>(), 16U, T);
        vec_barrier();
        AscendC::Add(hi, hi, c2, T);
        AscendC::Add(lo, lo, tmp, T);
        vec_barrier();
        reducer.Reduce(dst, lo, hi, q, mu);
    }

private:
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf_;
};

template <uint32_t T>
struct RnsSmallMacPipe {
    AscendC::TPipe pipe;
    RnsSmallMac<T> mac;
    RnsSumReducer<T> reducer;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> inq;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> outq;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sums;
    AscendC::LocalTensor<int32_t> acc;

    __aicore__ inline void Init()
    {
        mac.Init(pipe);
        reducer.Init(pipe);
        pipe.InitBuffer(inq, 1U, 3U * T * sizeof(uint32_t));
        pipe.InitBuffer(outq, 1U, 2U * T * sizeof(uint32_t));
        pipe.InitBuffer(sums, 6U * T * sizeof(uint32_t));
        acc = sums.template Get<int32_t>();
    }
};

} // namespace cann_crypto_rns_vec

#endif // CANN_CRYPTO_RNS_POLY_FHE_SMALL_MAC_H
