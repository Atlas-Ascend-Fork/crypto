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
 * Matrix sampling helpers used inline by this component's batch matrix kernels.
 * Defines UB/GM addressing, transpose, or grouped sampling helpers called by matrix_batch.
 */
#pragma once
#include "pqc_matrix_poly_layout.hpp"
#include "mldsa_ascend950_batch_math_constants.hpp"

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace ascend_pqc {
template <uint32_t Modulus, uint32_t Bits>
__simd_callee__ inline void MatrixAcceptGrouped(
    __ubuf__ uint32_t* poly, AscendC::Reg::RegTensor<uint32_t>& value, AscendC::Reg::RegTensor<uint32_t>& count,
    AscendC::Reg::RegTensor<uint32_t>& stream, AscendC::Reg::MaskReg& mask)
{
    using namespace AscendC::Reg;
    MaskReg valid, unfinished;
    RegTensor<uint32_t> c, index, one, zero, increment, candidate;
    Duplicate(c, Bits);
    // 只掩本地副本。调用方后面还要从原寄存器取出跨字候选，不能把传入的 value 就地改掉。
    And(candidate, value, c, mask);
    Compares<uint32_t, AscendC::CMPMODE::LT>(unfinished, count, 256U, mask);
    Compares<uint32_t, AscendC::CMPMODE::LT>(valid, candidate, Modulus, mask);
    And(valid, unfinished, valid, mask);
    MatrixPolyIndex(index, count, stream, mask);
    Scatter(poly, candidate, index, valid);
    Duplicate(zero, 0U);
    Duplicate(one, 1U);
    Select(increment, one, zero, valid);
    Add(count, count, increment, mask);
}

__simd_callee__ inline void MatrixEmitGrouped(
    __ubuf__ uint32_t* poly, AscendC::Reg::RegTensor<uint32_t>& value, AscendC::Reg::RegTensor<uint32_t>& count,
    AscendC::Reg::RegTensor<uint32_t>& stream, AscendC::Reg::MaskReg& mask)
{
    MatrixAcceptGrouped<kMlDsaModulusU, 0x7fffffU>(poly, value, count, stream, mask);
}

// Four successive 3-byte groups share three little-endian words. Keep those
// words in registers, preserving the exact rejection order in every stream.
__simd_callee__ inline void MatrixSampleGroupedBody(
    __ubuf__ uint32_t* state, __ubuf__ uint32_t* poly, __ubuf__ uint32_t* cursors, uint32_t active)
{
    using namespace AscendC::Reg;
    uint32_t n = active;
    RegTensor<uint32_t> count, stream;
    MaskReg mask = UpdateMask<uint32_t>(n);
    Arange((RegTensor<int32_t>&)stream, int32_t(0));
    LoadAlign(count, cursors);
#pragma nounroll
    for (uint16_t word = 0; word < 42; word += 3) {
        RegTensor<uint32_t> a, b, c, u, v;
        LoadAlign(c, state + (word + 2) * 64);
        LoadAlign(a, state + word * 64);
        LoadAlign(b, state + (word + 1) * 64);
        MatrixEmitGrouped(poly, a, count, stream, mask);
        ShiftLefts(v, b, int16_t(8), mask);
        ShiftRights(u, a, int16_t(24), mask);
        Or(u, v, u, mask);
        MatrixEmitGrouped(poly, u, count, stream, mask);
        ShiftLefts(v, c, int16_t(16), mask);
        ShiftRights(u, b, int16_t(16), mask);
        Or(u, v, u, mask);
        MatrixEmitGrouped(poly, u, count, stream, mask);
        ShiftRights(u, c, int16_t(8), mask);
        MatrixEmitGrouped(poly, u, count, stream, mask);
    }
    StoreAlign(cursors, count, mask);
}
__simd_vf__ inline void DsaMatrixSampleGrouped(
    __ubuf__ uint32_t* state, __ubuf__ uint32_t* poly, __ubuf__ uint32_t* cursors, uint32_t active)
{
    MatrixSampleGroupedBody(state, poly, cursors, active);
}
} // namespace ascend_pqc
#endif
