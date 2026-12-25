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

#include "kernel_operator.h"

namespace litefhe_u32_vec {

__aicore__ inline void vector_barrier() { AscendC::PipeBarrier<PIPE_V>(); }

__aicore__ inline bool signed_correction_safe(uint32_t q) { return q < 0x80000000U; }

__aicore__ inline void lo16(
    AscendC::LocalTensor<int32_t>& out, const AscendC::LocalTensor<int32_t>& in, uint32_t length)
{
    auto in_u32 = in.template ReinterpretCast<uint32_t>();
    auto out_u32 = out.template ReinterpretCast<uint32_t>();
    AscendC::ShiftLeft(out_u32, in_u32, static_cast<uint32_t>(16), length);
    vector_barrier();
    AscendC::ShiftRight(out_u32, out_u32, static_cast<uint32_t>(16), length);
    vector_barrier();
}

__aicore__ inline void hi16(
    AscendC::LocalTensor<int32_t>& out, const AscendC::LocalTensor<int32_t>& in, uint32_t length)
{
    auto in_u32 = in.template ReinterpretCast<uint32_t>();
    auto out_u32 = out.template ReinterpretCast<uint32_t>();
    AscendC::ShiftRight(out_u32, in_u32, static_cast<uint32_t>(16), length);
    vector_barrier();
}

__aicore__ inline void bitwise_and32(
    AscendC::LocalTensor<int32_t>& dst, const AscendC::LocalTensor<int32_t>& lhs,
    const AscendC::LocalTensor<int32_t>& rhs, uint32_t length)
{
    AscendC::And(
        dst.template ReinterpretCast<uint16_t>(), lhs.template ReinterpretCast<uint16_t>(),
        rhs.template ReinterpretCast<uint16_t>(), length * 2U);
}

__aicore__ inline void bitwise_or32(
    AscendC::LocalTensor<int32_t>& dst, const AscendC::LocalTensor<int32_t>& lhs,
    const AscendC::LocalTensor<int32_t>& rhs, uint32_t length)
{
    AscendC::Or(
        dst.template ReinterpretCast<uint16_t>(), lhs.template ReinterpretCast<uint16_t>(),
        rhs.template ReinterpretCast<uint16_t>(), length * 2U);
}

__aicore__ inline void bitwise_not32(
    AscendC::LocalTensor<int32_t>& dst, const AscendC::LocalTensor<int32_t>& src, uint32_t length)
{
    AscendC::Not(dst.template ReinterpretCast<uint16_t>(), src.template ReinterpretCast<uint16_t>(), length * 2U);
}

__aicore__ inline void add_u32_carry_out(
    AscendC::LocalTensor<int32_t>& carry, const AscendC::LocalTensor<int32_t>& a,
    const AscendC::LocalTensor<int32_t>& b, AscendC::LocalTensor<int32_t>& sum, AscendC::LocalTensor<int32_t>& tmp,
    uint32_t length)
{
    AscendC::Add(sum, a, b, length);
    vector_barrier();
    bitwise_and32(carry, a, b, length);
    bitwise_or32(tmp, a, b, length);
    bitwise_not32(sum, sum, length);
    vector_barrier();
    bitwise_and32(tmp, tmp, sum, length);
    vector_barrier();
    bitwise_or32(carry, carry, tmp, length);
    vector_barrier();
    auto carry_u32 = carry.template ReinterpretCast<uint32_t>();
    AscendC::ShiftRight(carry_u32, carry_u32, static_cast<uint32_t>(31), length);
    vector_barrier();
}

// AscendFHE-style unsigned high-half multiply. All products are vector-vector,
// avoiding the device-specific scalar Muls behaviour for large constants.
__aicore__ inline void mul_hi_u32_vv(
    AscendC::LocalTensor<int32_t>& hi_out, const AscendC::LocalTensor<int32_t>& lhs,
    const AscendC::LocalTensor<int32_t>& rhs, AscendC::LocalTensor<int32_t>& t0, AscendC::LocalTensor<int32_t>& t1,
    AscendC::LocalTensor<int32_t>& t2, AscendC::LocalTensor<int32_t>& t3, AscendC::LocalTensor<int32_t>& t4,
    AscendC::LocalTensor<int32_t>& t5, uint32_t length)
{
    lo16(t0, lhs, length);
    hi16(t1, lhs, length);
    lo16(t2, rhs, length);
    hi16(t3, rhs, length);
    AscendC::Mul(t4, t0, t2, length);
    AscendC::Mul(hi_out, t1, t3, length);
    AscendC::Mul(t5, t0, t3, length);
    AscendC::Mul(t3, t1, t2, length);
    vector_barrier();

    lo16(t0, t5, length);
    hi16(t1, t5, length);
    lo16(t2, t3, length);
    hi16(t3, t3, length);
    vector_barrier();

    AscendC::Add(t2, t2, t0, length);
    vector_barrier();
    lo16(t0, t2, length);
    auto t2_u32 = t2.template ReinterpretCast<uint32_t>();
    AscendC::ShiftRight(t2_u32, t2_u32, static_cast<uint32_t>(16), length);
    AscendC::Add(t1, t1, t3, length);
    vector_barrier();
    AscendC::Add(t1, t1, t2, length);
    auto t0_u32 = t0.template ReinterpretCast<uint32_t>();
    AscendC::ShiftLeft(t0_u32, t0_u32, static_cast<uint32_t>(16), length);
    vector_barrier();

    add_u32_carry_out(t3, t4, t0, t2, t5, length);
    AscendC::Add(hi_out, hi_out, t1, length);
    vector_barrier();
    AscendC::Add(hi_out, hi_out, t3, length);
    vector_barrier();
}

// t6/t7/t8 hold duplicated multiplier, Shoup multiplier and q. t9 is a
// post-multiply scratch. The first six tensors are used by mul_hi_u32_vv.
__aicore__ inline void mul_const_shoup(
    AscendC::LocalTensor<int32_t>& dst, const AscendC::LocalTensor<int32_t>& src, uint32_t multiplier,
    uint32_t multiplier_shoup, uint32_t q, AscendC::LocalTensor<int32_t>& t0, AscendC::LocalTensor<int32_t>& t1,
    AscendC::LocalTensor<int32_t>& t2, AscendC::LocalTensor<int32_t>& t3, AscendC::LocalTensor<int32_t>& t4,
    AscendC::LocalTensor<int32_t>& t5, AscendC::LocalTensor<int32_t>& t6, AscendC::LocalTensor<int32_t>& t7,
    AscendC::LocalTensor<int32_t>& t8, AscendC::LocalTensor<int32_t>& t9, uint32_t length)
{
    AscendC::Duplicate(t6, static_cast<int32_t>(multiplier), length);
    AscendC::Duplicate(t7, static_cast<int32_t>(multiplier_shoup), length);
    AscendC::Duplicate(t8, static_cast<int32_t>(q), length);
    vector_barrier();
    mul_hi_u32_vv(dst, src, t7, t0, t1, t2, t3, t4, t5, length);
    AscendC::Mul(t9, src, t6, length);
    AscendC::Mul(t4, dst, t8, length);
    vector_barrier();
    AscendC::Sub(t0, t9, t4, length);
    vector_barrier();
    AscendC::Sub(t1, t0, t8, length);
    vector_barrier();
    auto t1_u32 = t1.template ReinterpretCast<uint32_t>();
    auto t2_u32 = t2.template ReinterpretCast<uint32_t>();
    AscendC::ShiftRight(t2_u32, t1_u32, static_cast<uint32_t>(31), length);
    vector_barrier();
    AscendC::Mul(t3, t2, t8, length);
    vector_barrier();
    AscendC::Add(dst, t1, t3, length);
    vector_barrier();
}

__aicore__ inline void add_mod(
    AscendC::LocalTensor<int32_t>& dst, const AscendC::LocalTensor<int32_t>& lhs,
    const AscendC::LocalTensor<int32_t>& rhs, uint32_t q, AscendC::LocalTensor<int32_t>& t0,
    AscendC::LocalTensor<int32_t>& t1, uint32_t length)
{
    AscendC::Add(t0, lhs, rhs, length);
    vector_barrier();
    AscendC::Adds(t1, t0, -static_cast<int32_t>(q), length);
    vector_barrier();
    auto t1_u32 = t1.template ReinterpretCast<uint32_t>();
    auto dst_u32 = dst.template ReinterpretCast<uint32_t>();
    AscendC::ShiftRight(dst_u32, t1_u32, static_cast<uint32_t>(31), length);
    vector_barrier();
    AscendC::Muls(dst, dst, static_cast<int32_t>(q), length);
    vector_barrier();
    AscendC::Add(dst, t1, dst, length);
    vector_barrier();
}

// Frequently reused gather maps are vector arithmetic, not scalar UB stores.
__aicore__ inline void transpose32_map(AscendC::LocalTensor<uint32_t> offsets, AscendC::LocalTensor<int32_t> scratch)
{
    auto index = scratch.ReinterpretCast<uint32_t>();
    AscendC::CreateVecIndex(scratch, int32_t(0), uint32_t(1024));
    vector_barrier();
    AscendC::ShiftRight(offsets, index, uint32_t(5), uint32_t(1024));
    AscendC::ShiftLeft(index, index, uint32_t(27), uint32_t(1024));
    vector_barrier();
    AscendC::ShiftLeft(offsets, offsets, uint32_t(2), uint32_t(1024));
    AscendC::ShiftRight(index, index, uint32_t(20), uint32_t(1024));
    vector_barrier();
    AscendC::Add(offsets.ReinterpretCast<int32_t>(), offsets.ReinterpretCast<int32_t>(), scratch, uint32_t(1024));
    vector_barrier();
}
template <uint32_t T, uint32_t D = 256>
__aicore__ inline void cube_column_maps(AscendC::LocalTensor<uint32_t> offsets, AscendC::LocalTensor<uint32_t> columns)
{
    static_assert(D == 64 || D == 128 || D == 256, "Unsupported Cube column width");
    constexpr uint32_t mask_shift = 28 - __builtin_ctz(D);
    AscendC::CreateVecIndex(offsets.template ReinterpretCast<int32_t>(), int32_t(0), T);
    vector_barrier();
    AscendC::ShiftLeft(offsets, offsets, uint32_t(4), T);
    vector_barrier();
    AscendC::ShiftLeft(columns, offsets, mask_shift, T);
    vector_barrier();
    AscendC::ShiftRight(columns, columns, mask_shift, T);
    vector_barrier();
}

} // namespace litefhe_u32_vec
