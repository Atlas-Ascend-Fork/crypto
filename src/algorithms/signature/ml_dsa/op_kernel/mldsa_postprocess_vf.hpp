/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * ML-DSA post-process VF (hints, packing, status finalize).
 */
#pragma once
#include "mldsa_ascend950_batch_math_constants.hpp"
#include "mldsa_ascend950_batch_mod_arith_vf.hpp"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace ascend_pqc {
__simd_callee__ inline void MlDsaDecomposeReg(
    AscendC::Reg::RegTensor<int32_t>& low, AscendC::Reg::RegTensor<int32_t>& high,
    AscendC::Reg::RegTensor<int32_t>& value, int32_t gamma2, AscendC::Reg::MaskReg& mask)
{
    using namespace AscendC::Reg;
    RegTensor<int32_t> t, c;
    Adds(high, value, int32_t(127), mask);
    ShiftRights(high, high, int16_t(7), mask);
    if (gamma2 == 95232) {
        Duplicate(c, 11275);
        Mul(high, high, c, mask);
        Adds(high, high, int32_t(1 << 23), mask);
        ShiftRights(high, high, int16_t(24), mask);
        Duplicate(t, 43);
        Sub(t, t, high, mask);
        ShiftRights(t, t, int16_t(31), mask);
        Duplicate(c, -1);
        Xor(t, t, c, mask);
        And(high, high, t, mask);
    } else {
        Duplicate(c, 1025);
        Mul(high, high, c, mask);
        Adds(high, high, int32_t(1 << 21), mask);
        ShiftRights(high, high, int16_t(22), mask);
        Duplicate(c, 15);
        And(high, high, c, mask);
    }
    Duplicate(c, 2 * gamma2);
    Mul(t, high, c, mask);
    Sub(low, value, t, mask);
    Duplicate(c, 4190208);
    Sub(t, c, low, mask);
    ShiftRights(t, t, int16_t(31), mask);
    Duplicate(c, kMlDsaModulus);
    And(t, t, c, mask);
    Sub(low, low, t, mask);
}
// mode 0: split into low/high; mode 1: apply the already validated hint.
__simd_vf__ inline void MlDsaRoundVF(
    __ubuf__ int32_t* values, __ubuf__ int32_t* lowOut, __ubuf__ int32_t* highOrHint, int32_t gamma2, uint32_t mode)
{
    using namespace AscendC::Reg;
    MaskReg mask = CreateMask<int32_t>();
#pragma nounroll
    for (uint16_t offset = 0; offset < 256; offset += 64) {
        RegTensor<int32_t> a, lo, hi, t, u, c, h;
        LoadAlign(a, values + offset);
        MlDsaDecomposeReg(lo, hi, a, gamma2, mask);
        if (mode == 0) {
            StoreAlign(lowOut + offset, lo, mask);
            StoreAlign(highOrHint + offset, hi, mask);
        } else {
            Duplicate(t, 0);
            Sub(t, t, lo, mask);
            ShiftRights(t, t, int16_t(31), mask);
            Duplicate(c, 2);
            And(t, t, c, mask);
            Adds(t, t, int32_t(-1), mask);
            Add(u, hi, t, mask);
            const int32_t modulus = gamma2 == 95232 ? 44 : 16;
            ShiftRights(t, u, int16_t(31), mask);
            Duplicate(c, modulus);
            And(t, t, c, mask);
            Add(u, u, t, mask);
            Duplicate(t, modulus - 1);
            Sub(t, t, u, mask);
            ShiftRights(t, t, int16_t(31), mask);
            And(t, t, c, mask);
            Sub(u, u, t, mask);
            LoadAlign(h, highOrHint + offset);
            Duplicate(c, 0);
            Sub(h, c, h, mask);
            Xor(t, u, hi, mask);
            And(t, t, h, mask);
            Xor(hi, hi, t, mask);
            StoreAlign(values + offset, hi, mask);
        }
    }
}
// Decode the little-endian bit stream using word gathers, avoiding bytewise
// scalar UB accesses. The extra high word is inside the padded packed buffer;
// it is masked out whenever the coefficient ends at the preceding word.
// bits=10 decodes t1*2^13; bits=18/20 decodes gamma1-z and its max norm.
__simd_vf__ inline void MlDsaUnpackVF(
    __ubuf__ int32_t* polynomial, __ubuf__ uint32_t* packed, __ubuf__ int32_t* maximum, uint32_t bits)
{
    using namespace AscendC::Reg;
    MaskReg mask = CreateMask<int32_t>();
    RegTensor<int32_t> largest;
    Duplicate(largest, 0);
#pragma nounroll
    for (uint16_t offset = 0; offset < 256; offset += 64) {
        RegTensor<uint32_t> lane, bit, index, shift, other, a, b, c, t, u;
        RegTensor<int32_t> value, magnitude;
        Arange((RegTensor<int32_t>&)lane, int32_t(0));
        Adds(lane, lane, uint32_t(offset), mask);
        Duplicate(c, bits);
        Mul(bit, lane, c, mask);
        ShiftRights(index, bit, int16_t(5), mask);
        Duplicate(c, 31U);
        And(shift, bit, c, mask);
        Adds(other, index, 1U, mask);
        Gather(a, packed, index, mask);
        Gather(b, packed, other, mask);
        ShiftRight(a, a, (RegTensor<int32_t>&)shift, mask);
        Duplicate(c, 32U);
        Sub(t, c, shift, mask);
        ShiftLeft(b, b, (RegTensor<int32_t>&)t, mask);
        Duplicate(t, 0U);
        Sub(t, t, shift, mask);
        ShiftRights((RegTensor<int32_t>&)t, (RegTensor<int32_t>&)t, int16_t(31), mask);
        And(b, b, t, mask);
        Or(a, a, b, mask);
        Duplicate(c, (1U << bits) - 1);
        And(a, a, c, mask);
        if (bits == 10)
            ShiftLefts(value, (RegTensor<int32_t>&)a, int16_t(13), mask);
        else {
            Duplicate(value, int32_t(1U << (bits - 1)));
            Sub(value, value, (RegTensor<int32_t>&)a, mask);
        }
        Abs(magnitude, value, mask);
        Max(largest, largest, magnitude, mask);
        StoreAlign(polynomial + offset, value, mask);
    }
    Reduce<AscendC::Reg::ReduceType::MAX>(largest, largest, mask);
    StoreAlign(maximum, largest, mask);
}
// Pack high bits directly into aligned little-endian words. For 6-bit values,
// 48 output words consume exactly 256 coefficients; for 4-bit values, 32 words.
__simd_vf__ inline void MlDsaPackW1VF(__ubuf__ uint32_t* packed, __ubuf__ int32_t* polynomial, uint32_t bits)
{
    using namespace AscendC::Reg;
    uint32_t remaining = bits == 6 ? 48 : 32;
    MaskReg mask = UpdateMask<int32_t>(remaining);
    RegTensor<uint32_t> lane, bit, index, shift, a, out, c, t, idx;
    Arange((RegTensor<int32_t>&)lane, int32_t(0));
    ShiftLefts(bit, lane, int16_t(5), mask);
    // Exact floor division by six on the small public range [0,1504].
    if (bits == 6) {
        Duplicate(c, 43691U);
        Mul(index, bit, c, mask);
        ShiftRights(index, index, int16_t(18), mask);
    } else
        ShiftRights(index, bit, int16_t(2), mask);
    Duplicate(c, bits);
    Mul(t, index, c, mask);
    Sub(shift, bit, t, mask);
    Gather(a, (__ubuf__ uint32_t*)polynomial, index, mask);
    ShiftRight(out, a, (RegTensor<int32_t>&)shift, mask);
#pragma nounroll
    for (uint16_t j = 1; j < (bits == 6 ? 6 : 8); ++j) {
        Adds(idx, index, uint32_t(j), mask);
        Gather(a, (__ubuf__ uint32_t*)polynomial, idx, mask);
        Duplicate(t, uint32_t(j * bits));
        Sub(t, t, shift, mask);
        ShiftLeft(a, a, (RegTensor<int32_t>&)t, mask);
        Or(out, out, a, mask);
    }
    StoreAlign(packed, out, mask);
}
} // namespace ascend_pqc
#endif
