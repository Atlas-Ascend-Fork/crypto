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
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace ascend_pqc {
__simd_callee__ inline void MlKemMontgomeryReg(AscendC::Reg::RegTensor<int32_t>& value, AscendC::Reg::MaskReg& mask)
{
    using namespace AscendC::Reg;
    RegTensor<int32_t> t, c;
    Duplicate(c, -3327);
    Mul(t, value, c, mask);
    ShiftLefts(t, t, int16_t(16), mask);
    ShiftRights(t, t, int16_t(16), mask);
    Duplicate(c, 3329);
    Mul(t, t, c, mask);
    Sub(value, value, t, mask);
    ShiftRights(value, value, int16_t(16), mask);
}
__simd_callee__ inline void KemCanonicalPair(
    AscendC::Reg::RegTensor<int32_t>& a, AscendC::Reg::RegTensor<int32_t>& b, bool inverse, AscendC::Reg::MaskReg& m)
{
    using namespace AscendC::Reg;
    RegTensor<int32_t> c, t, u;
    if (!inverse) {
        Duplicate(c, 20159);
        Mul(t, a, c, m);
        Mul(u, b, c, m);
        Adds(t, t, int32_t(1 << 25), m);
        Adds(u, u, int32_t(1 << 25), m);
        ShiftRights(t, t, int16_t(26), m);
        ShiftRights(u, u, int16_t(26), m);
        Duplicate(c, 3329);
        Mul(t, t, c, m);
        Mul(u, u, c, m);
        Sub(a, a, t, m);
        Sub(b, b, u, m);
    }
    ShiftRights(t, a, int16_t(31), m);
    ShiftRights(u, b, int16_t(31), m);
    Duplicate(c, 3329);
    And(t, t, c, m);
    And(u, u, c, m);
    Add(a, a, t, m);
    Add(b, b, u, m);
}
// Inputs are canonical [0,q); all products fit int32. Convert B with R^2,
// multiply in Montgomery form, then return canonical ordinary coefficients.
__simd_vf__ inline void MlKemBaseMulReg(
    __ubuf__ int32_t* a, __ubuf__ int32_t* b, __ubuf__ int32_t* roots, __ubuf__ int32_t* packedAcc)
{
    using namespace AscendC::Reg;
    MaskReg mask = CreateMask<int32_t>();
#pragma nounroll
    for (uint16_t offset = 0; offset < 128; offset += 64) {
        RegTensor<int32_t> a0, a1, b0, b1, r, u, v, e, o, c, old;
        LoadAlign(a0, a + offset);
        LoadAlign(a1, a + 128 + offset);
        LoadAlign(b0, b + offset);
        LoadAlign(b1, b + 128 + offset);
        LoadAlign(r, roots + offset);
        Duplicate(c, 1353);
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
        LoadAlign(old, packedAcc + offset);
        Add(e, e, old, mask);
        LoadAlign(old, packedAcc + 128 + offset);
        Add(o, o, old, mask);
        KemCanonicalPair(e, o, false, mask);
        StoreAlign(packedAcc + offset, e, mask);
        StoreAlign(packedAcc + 128 + offset, o, mask);
    }
}
} // namespace ascend_pqc
#endif
