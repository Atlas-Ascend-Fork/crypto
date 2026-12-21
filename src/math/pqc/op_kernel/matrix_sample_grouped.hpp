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
#include "matrix_poly_layout.hpp"

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace ascend_pqc {
template <uint32_t Modulus, uint32_t Bits>
__simd_callee__ inline void MatrixAcceptGrouped(
    __ubuf__ uint32_t* poly, AscendC::Reg::RegTensor<uint32_t>& value, AscendC::Reg::RegTensor<uint32_t>& count,
    AscendC::Reg::RegTensor<uint32_t>& stream, AscendC::Reg::MaskReg& mask)
{
    using namespace AscendC::Reg;
    RegTensor<uint32_t> c, index, one, zero, increment;
    MaskReg valid, unfinished;
    Duplicate(c, Bits);
    And(value, value, c, mask);
    Compares<uint32_t, AscendC::CMPMODE::LT>(valid, value, Modulus, mask);
    Compares<uint32_t, AscendC::CMPMODE::LT>(unfinished, count, 256U, mask);
    And(valid, valid, unfinished, mask);
    MatrixPolyIndex(index, count, stream, mask);
    Scatter(poly, value, index, valid);
    Duplicate(one, 1U);
    Duplicate(zero, 0U);
    Select(increment, one, zero, valid);
    Add(count, count, increment, mask);
}

template <bool Kem>
__simd_callee__ inline void MatrixEmitGrouped(
    __ubuf__ uint32_t* poly, AscendC::Reg::RegTensor<uint32_t>& value, AscendC::Reg::RegTensor<uint32_t>& count,
    AscendC::Reg::RegTensor<uint32_t>& stream, AscendC::Reg::MaskReg& mask)
{
    using namespace AscendC::Reg;
    if constexpr (Kem) {
        RegTensor<uint32_t> upper;
        ShiftRights(upper, value, int16_t(12), mask);
        MatrixAcceptGrouped<3329U, 4095U>(poly, value, count, stream, mask);
        MatrixAcceptGrouped<3329U, 4095U>(poly, upper, count, stream, mask);
    } else {
        MatrixAcceptGrouped<8380417U, 0x7fffffU>(poly, value, count, stream, mask);
    }
}

// Four successive 3-byte groups share three little-endian words. Keep those
// words in registers, preserving the exact rejection order in every stream.
template <bool Kem>
__simd_callee__ inline void MatrixSampleGroupedBody(
    __ubuf__ uint32_t* state, __ubuf__ uint32_t* poly, __ubuf__ uint32_t* cursors, uint32_t active)
{
    using namespace AscendC::Reg;
    uint32_t n = active;
    MaskReg mask = UpdateMask<uint32_t>(n);
    RegTensor<uint32_t> count, stream;
    LoadAlign(count, cursors);
    Arange((RegTensor<int32_t>&)stream, int32_t(0));
#pragma nounroll
    for (uint16_t word = 0; word < 42; word += 3) {
        RegTensor<uint32_t> a, b, c, u, v;
        LoadAlign(a, state + word * 64);
        LoadAlign(b, state + (word + 1) * 64);
        LoadAlign(c, state + (word + 2) * 64);
        u = a;
        MatrixEmitGrouped<Kem>(poly, u, count, stream, mask);
        ShiftRights(u, a, int16_t(24), mask);
        ShiftLefts(v, b, int16_t(8), mask);
        Or(u, u, v, mask);
        MatrixEmitGrouped<Kem>(poly, u, count, stream, mask);
        ShiftRights(u, b, int16_t(16), mask);
        ShiftLefts(v, c, int16_t(16), mask);
        Or(u, u, v, mask);
        MatrixEmitGrouped<Kem>(poly, u, count, stream, mask);
        ShiftRights(u, c, int16_t(8), mask);
        MatrixEmitGrouped<Kem>(poly, u, count, stream, mask);
    }
    StoreAlign(cursors, count, mask);
}
__simd_vf__ inline void DsaMatrixSampleGrouped(
    __ubuf__ uint32_t* state, __ubuf__ uint32_t* poly, __ubuf__ uint32_t* cursors, uint32_t active)
{
    MatrixSampleGroupedBody<false>(state, poly, cursors, active);
}
__simd_vf__ inline void KemMatrixSampleGrouped(
    __ubuf__ uint32_t* state, __ubuf__ uint32_t* poly, __ubuf__ uint32_t* cursors, uint32_t active)
{
    MatrixSampleGroupedBody<true>(state, poly, cursors, active);
}
} // namespace ascend_pqc
#endif
