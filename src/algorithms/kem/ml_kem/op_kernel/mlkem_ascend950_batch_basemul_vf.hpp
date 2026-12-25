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
 * ML-KEM base-ring multiplication (basemul) vector primitive for one polynomial pair.
 *
 * Differences from mlkem_ascend950_batch_matrix_dot_vf.hpp:
 *   - this file multiplies one (a,b) pair in the NTT domain and accumulates into packedAcc;
 *   - matrix_dot sums BaseMul(A[row,col], v[col]) across a matrix row using a gather-interleaved layout.
 *
 * Coefficient layout (unlike the i/j interleave used by matrix_dot):
 *   a[0..127] / a[128..255] store the even/odd halves contiguously for LoadAlign.
 * The formula is still the quadratic extension:
 *   e = a0*b0 + a1*b1*zeta    (even part)
 *   o = a0*b1 + a1*b0      (odd part)
 * Montgomery throughout: first scale b by R^2 (=kMlKemMontgomeryR2) and reduce, then Montgomery-reduce after each Mul.
 *
 * q=3329; the Montgomery constant -q^{-1} mod 2^{16} is -3327 (see MlKemMontgomeryReg).
 */
#pragma once
#include "mlkem_ascend950_batch_math_constants.hpp"
#include "kernel_operator.h"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace ascend_pqc {

/**
 * One Montgomery reduction step (register form): value <- mont(value).
 * Implementation: t = (value * (-q^{-1})) mod 2^{16}; value <- (value - t*q) >> 16.
 * Calling convention: the input is already a Montgomery-domain product or a value awaiting scaling.
 */
__simd_callee__ inline void MlKemMontgomeryReg(AscendC::Reg::RegTensor<int32_t>& value, AscendC::Reg::MaskReg& mask)
{
    using namespace AscendC::Reg;
    RegTensor<int32_t> t, c;
    Duplicate(c, -3327); // -q^{-1} mod 2^16
    Mul(t, value, c, mask);
    ShiftLefts(t, t, int16_t(16), mask); // keep the low 16 bits, then sign-extend
    ShiftRights(t, t, int16_t(16), mask);
    Duplicate(c, kMlKemModulus); // q
    Mul(t, t, c, mask);
    Sub(value, value, t, mask);
    ShiftRights(value, value, int16_t(16), mask);
}

// Inputs are canonical [0,q); all products fit int32. Convert B with R^2,
// multiply in Montgomery form, then return canonical ordinary coefficients.
/**
 * MlKemBaseMulReg: a * b accumulated into packedAcc (even@0..127 / odd@128..).
 * roots[offset] supplies zeta for the even half of this batch.
 */
__simd_callee__ inline void MlKemBaseMulMontProducts(
    AscendC::Reg::RegTensor<int32_t>& e, AscendC::Reg::RegTensor<int32_t>& o, AscendC::Reg::RegTensor<int32_t>& a0,
    AscendC::Reg::RegTensor<int32_t>& a1, AscendC::Reg::RegTensor<int32_t>& b0, AscendC::Reg::RegTensor<int32_t>& b1,
    AscendC::Reg::RegTensor<int32_t>& r, AscendC::Reg::MaskReg& mask)
{
    using namespace AscendC::Reg;
    RegTensor<int32_t> u, v, c;
    Duplicate(c, kMlKemMontgomeryR2); // R² mod q
    Mul(b0, b0, c, mask);
    MlKemMontgomeryReg(b0, mask);
    Mul(b1, b1, c, mask);
    MlKemMontgomeryReg(b1, mask);
    Mul(e, a0, b0, mask);
    MlKemMontgomeryReg(e, mask);
    Mul(u, a1, b1, mask);
    MlKemMontgomeryReg(u, mask);
    Mul(u, u, r, mask);
    MlKemMontgomeryReg(u, mask);
    Add(e, e, u, mask);
    Mul(o, a0, b1, mask);
    MlKemMontgomeryReg(o, mask);
    Mul(v, a1, b0, mask);
    MlKemMontgomeryReg(v, mask);
    Add(o, o, v, mask);
}
__simd_callee__ inline void MlKemBaseMulBarrettPair(
    AscendC::Reg::RegTensor<int32_t>& e, AscendC::Reg::RegTensor<int32_t>& o, AscendC::Reg::MaskReg& mask)
{
    using namespace AscendC::Reg;
    RegTensor<int32_t> u, v, c;
    Duplicate(c, kMlKemBarrettMu);
    Mul(u, e, c, mask);
    Mul(v, o, c, mask);
    Duplicate(c, 1 << 25);
    Add(u, u, c, mask);
    Add(v, v, c, mask);
    ShiftRights(u, u, int16_t(26), mask);
    ShiftRights(v, v, int16_t(26), mask);
    Duplicate(c, kMlKemModulus);
    Mul(u, u, c, mask);
    Mul(v, v, c, mask);
    Sub(e, e, u, mask);
    Sub(o, o, v, mask);
    ShiftRights(u, e, int16_t(31), mask); // sign mask
    ShiftRights(v, o, int16_t(31), mask);
    And(u, u, c, mask);
    And(v, v, c, mask);
    Add(e, e, u, mask);
    Add(o, o, v, mask);
}
__simd_callee__ inline void MlKemBaseMulRegChunk(
    __ubuf__ int32_t* a, __ubuf__ int32_t* b, __ubuf__ int32_t* roots, __ubuf__ int32_t* packedAcc, uint16_t offset,
    AscendC::Reg::MaskReg& mask)
{
    using namespace AscendC::Reg;
    RegTensor<int32_t> a0, a1, b0, b1, r, e, o, old;
    LoadAlign(a0, a + offset);
    LoadAlign(a1, a + 128 + offset);
    LoadAlign(b0, b + offset);
    LoadAlign(b1, b + 128 + offset);
    LoadAlign(r, roots + offset);
    MlKemBaseMulMontProducts(e, o, a0, a1, b0, b1, r, mask);
    LoadAlign(old, packedAcc + offset);
    Add(e, e, old, mask);
    LoadAlign(old, packedAcc + 128 + offset);
    Add(o, o, old, mask);
    MlKemBaseMulBarrettPair(e, o, mask);
    StoreAlign(packedAcc + offset, e, mask);
    StoreAlign(packedAcc + 128 + offset, o, mask);
}
__simd_vf__ inline void MlKemBaseMulReg(
    __ubuf__ int32_t* a, __ubuf__ int32_t* b, __ubuf__ int32_t* roots, __ubuf__ int32_t* packedAcc)
{
    using namespace AscendC::Reg;
    MaskReg mask = CreateMask<int32_t>();
#pragma nounroll
    for (uint16_t offset = 0; offset < 128; offset += 64)
        MlKemBaseMulRegChunk(a, b, roots, packedAcc, offset, mask);
}

} // namespace ascend_pqc
#endif
