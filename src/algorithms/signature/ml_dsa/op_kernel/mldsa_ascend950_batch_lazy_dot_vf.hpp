/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "mldsa_ascend950_batch_math_constants.hpp"

/**
 * ML-DSA lazy dot-product / delayed-reduction VF.
 */
#pragma once
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace ascend_pqc {
// Accumulate the complete row product as a low/high unsigned pair, then reduce
// once. For l<=7, P<7*q^2<2^49. With h=P>>23, Q=h+(h>>10)+(h>>20),
// -7q<P-Qq<4q. Wrapping low-word subtraction recovers that signed residual;
// reduce32 and one conditional add yield the exact canonical residue.
/** 延迟约减：把 64 位累加对还原为规范剩余。 */
__simd_callee__ inline AscendC::Reg::RegTensor<int32_t> MlDsaLazyDotReduce(
    AscendC::Reg::RegTensor<uint32_t>& sl, AscendC::Reg::RegTensor<uint32_t>& sh, AscendC::Reg::MaskReg& m)
{
    using namespace AscendC::Reg;
    RegTensor<uint32_t> h, t, u, c;
    RegTensor<int32_t> r, rs;
    ShiftRights(h, sl, int16_t(23), m);
    ShiftLefts(t, sh, int16_t(9), m);
    Or(h, h, t, m);
    ShiftRights(t, h, int16_t(10), m);
    ShiftRights(u, h, int16_t(20), m);
    Add(h, h, t, m);
    Add(h, h, u, m);
    Duplicate(c, kMlDsaModulusU);
    Mul(t, h, c, m);
    Sub(r, (RegTensor<int32_t>&)sl, (RegTensor<int32_t>&)t, m);
    Adds(rs, r, int32_t(1 << 22), m);
    ShiftRights(rs, rs, int16_t(23), m);
    ShiftLefts(u, (RegTensor<uint32_t>&)rs, int16_t(23), m);
    Duplicate(c, 8191U);
    Mul(t, (RegTensor<uint32_t>&)rs, c, m);
    Sub(u, u, t, m);
    Sub(r, r, (RegTensor<int32_t>&)u, m);
    ShiftRights(rs, r, int16_t(31), m);
    Duplicate(c, kMlDsaModulusU);
    And(t, (RegTensor<uint32_t>&)rs, c, m);
    Add(r, r, (RegTensor<int32_t>&)t, m);
    return r;
}

__simd_vf__ inline void MlDsaLazyDotVF(
    __ubuf__ int32_t* out, __ubuf__ int32_t* matrix, __ubuf__ int32_t* vector, uint32_t columns)
{
    using namespace AscendC::Reg;
    MaskReg m = CreateMask<uint32_t>();
#pragma nounroll
    for (uint16_t off = 0; off < 256; off += 64) {
        RegTensor<uint32_t> sl, sh, a, b, lo, hi, next, carry, one, zero;
        Duplicate(sl, 0U);
        Duplicate(sh, 0U);
        Duplicate(one, 1U);
        Duplicate(zero, 0U);
#pragma nounroll
        for (uint16_t col = 0; col < columns; ++col) {
            LoadAlign(a, (__ubuf__ uint32_t*)matrix + col * 256 + off);
            LoadAlign(b, (__ubuf__ uint32_t*)vector + col * 256 + off);
            Mull(lo, hi, a, b, m);
            Add(next, sl, lo, m);
            MaskReg overflow;
            Compare<uint32_t, AscendC::CMPMODE::LT>(overflow, next, sl, m);
            Select(carry, one, zero, overflow);
            Add(sh, sh, hi, m);
            Add(sh, sh, carry, m);
            sl = next;
        }
        RegTensor<int32_t> reduced = MlDsaLazyDotReduce(sl, sh, m);
        StoreAlign(out + off, reduced, m);
    }
}
} // namespace ascend_pqc
#endif
