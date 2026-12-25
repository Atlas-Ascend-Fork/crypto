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
 * ML-DSA batch device/host component (950).
 * Cross-request batch throughput path.
 */
#pragma once
#include "mldsa_ascend950_batch_math_constants.hpp"
#include "mldsa_ascend950_batch_mod_arith_vf.hpp"

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace ascend_pqc {
// Approximate Shoup preconditioner, with exact signed residual correction.
// For canonical b: -5.1 < S-b*2^32/q < 1. Therefore the quotient
// differs by at most one for canonical a, and -q < residual < 2q.
__simd_vf__ inline void MldsaPreparePreconVF(__ubuf__ uint32_t* dst, __ubuf__ uint32_t* src, uint32_t count)
{
    using namespace AscendC::Reg;
    MaskReg m = CreateMask<uint32_t>();
#pragma nounroll
    for (uint16_t off = 0; off < count; off += 64) {
        RegTensor<uint32_t> b, s, t;
        LoadAlign(b, src + off);
        ShiftLefts(s, b, int16_t(9), m);
        ShiftRights(t, b, int16_t(1), m);
        Add(s, s, t, m);
        ShiftRights(t, b, int16_t(11), m);
        Add(s, s, t, m);
        ShiftRights(t, b, int16_t(14), m);
        Sub(s, s, t, m);
        StoreAlign(dst + off, s, m);
    }
}
__simd_callee__ inline void MldsaPreconMul(
    AscendC::Reg::RegTensor<int32_t>& p, AscendC::Reg::RegTensor<int32_t>& a, AscendC::Reg::RegTensor<int32_t>& b,
    AscendC::Reg::RegTensor<uint32_t>& s, AscendC::Reg::MaskReg& m)
{
    using namespace AscendC::Reg;
    RegTensor<uint32_t> lo, hi;
    RegTensor<int32_t> t, c;
    Mull(lo, hi, (RegTensor<uint32_t>&)a, s, m);
    Mul(p, a, b, m);
    Duplicate(c, kMlDsaModulus);
    Mul(t, (RegTensor<int32_t>&)hi, c, m);
    Sub(p, p, t, m);
    // Signed residuals accumulate across the complete row.
}
__simd_vf__ inline void MldsaMatrixRowDotVF(
    __ubuf__ int32_t* matrix, __ubuf__ int32_t* secret, __ubuf__ uint32_t* precon, uint32_t columns,
    uint32_t matrixStride)
{
    using namespace AscendC::Reg;
    MaskReg mask = CreateMask<int32_t>();
#pragma nounroll
    for (uint16_t off = 0; off < 256; off += 64) {
        RegTensor<int32_t> a, b, sum, p, t, u, c;
        RegTensor<uint32_t> s;
        LoadAlign(a, matrix + off);
        LoadAlign(b, secret + off);
        LoadAlign(s, precon + off);
        MldsaPreconMul(sum, a, b, s, mask);
#pragma nounroll
        for (uint16_t col = 1; col < columns; ++col) {
            LoadAlign(a, matrix + col * matrixStride + off);
            LoadAlign(b, secret + col * 256 + off);
            LoadAlign(s, precon + col * 256 + off);
            MldsaPreconMul(p, a, b, s, mask);
            Add(sum, sum, p, mask);
        }
        Adds(t, sum, int32_t(1 << 22), mask);
        ShiftRights(t, t, int16_t(23), mask);
        ShiftLefts(u, t, int16_t(23), mask);
        Duplicate(c, 8191);
        Mul(t, t, c, mask);
        Sub(u, u, t, mask);
        Sub(sum, sum, u, mask);
        ShiftRights(t, sum, int16_t(31), mask);
        Duplicate(c, kMlDsaModulus);
        And(t, t, c, mask);
        Add(sum, sum, t, mask);
        StoreAlign(matrix + off, sum, mask);
    }
}
} // namespace ascend_pqc
#endif
