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
 * Shared SampleNTT VF helpers for mlkem_matrix_batch.cpp and mlkem_matrix_consume.hpp.
 */
#pragma once
#include "mlkem_ascend950_batch_math_constants.hpp"
#include "kernel_operator.h"
#include "pqc_matrix_poly_layout.hpp"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace ascend_pqc {
__simd_vf__ inline void KemMatrixRemaining(__ubuf__ uint32_t* cursors, __ubuf__ uint32_t* summary, uint32_t active)
{
    using namespace AscendC::Reg;
    uint32_t n = active;
    MaskReg m = UpdateMask<uint32_t>(n), unfinished;
    RegTensor<uint32_t> count, one, zero, flags, total;
    LoadAlign(count, cursors);
    Compares<uint32_t, AscendC::CMPMODE::LT>(unfinished, count, 256U, m);
    Duplicate(one, 1U);
    Duplicate(zero, 0U);
    Select(flags, one, zero, unfinished);
    ReduceSum(total, flags, m);
    n = 1;
    m = UpdateMask<uint32_t>(n);
    StoreAlign(summary, total, m);
}
__simd_callee__ inline void KemAccept12(
    __ubuf__ uint32_t* poly, AscendC::Reg::RegTensor<uint32_t>& value, AscendC::Reg::RegTensor<uint32_t>& count,
    AscendC::Reg::RegTensor<uint32_t>& stream, AscendC::Reg::MaskReg& m)
{
    using namespace AscendC::Reg;
    RegTensor<uint32_t> c, index, increment, one, zero;
    MaskReg valid, unfinished;
    Duplicate(c, 4095U);
    And(value, value, c, m);
    Compares<uint32_t, AscendC::CMPMODE::LT>(valid, value, kMlKemModulusU, m);
    Compares<uint32_t, AscendC::CMPMODE::LT>(unfinished, count, 256U, m);
    And(valid, valid, unfinished, m);
    ascend_pqc::MatrixPolyIndex(index, count, stream, m);
    Scatter(poly, value, index, valid);
    Duplicate(one, 1U);
    Duplicate(zero, 0U);
    Select(increment, one, zero, valid);
    Add(count, count, increment, m);
}
__simd_callee__ inline void KemMatrixSamplePos(
    __ubuf__ uint32_t* state, __ubuf__ uint32_t* poly, AscendC::Reg::RegTensor<uint32_t>& count,
    AscendC::Reg::RegTensor<uint32_t>& stream, AscendC::Reg::MaskReg& m, uint32_t pos)
{
    using namespace AscendC::Reg;
    RegTensor<uint32_t> a, b, u, v;
    LoadAlign(a, state + (pos / 4) * 64);
    const int16_t shift = (pos % 4) * 8;
    ShiftRights(u, a, shift, m);
    if (shift > 8) {
        LoadAlign(b, state + (pos / 4 + 1) * 64);
        ShiftLefts(v, b, int16_t(32 - shift), m);
        Or(u, u, v, m);
    }
    a = u;
    KemAccept12(poly, a, count, stream, m);
    ShiftRights(a, u, int16_t(12), m);
    KemAccept12(poly, a, count, stream, m);
}
__simd_vf__ inline void KemMatrixSample(
    __ubuf__ uint32_t* state, __ubuf__ uint32_t* poly, __ubuf__ uint32_t* cursors, uint32_t active, uint32_t pos)
{
    using namespace AscendC::Reg;
    uint32_t n = active;
    MaskReg m = UpdateMask<uint32_t>(n);
    RegTensor<uint32_t> count, stream;
    LoadAlign(count, cursors);
    Arange((RegTensor<int32_t>&)stream, int32_t(0));
    KemMatrixSamplePos(state, poly, count, stream, m, pos);
    StoreAlign(cursors, count, m);
}
__simd_vf__ inline void KemMatrixTranspose(__ubuf__ uint32_t* source, __ubuf__ uint32_t* dest, uint32_t active)
{
    ascend_pqc::MatrixPolyTransposeBody(source, dest, active);
}
__simd_vf__ inline void KemMatrixSampleBlock(
    __ubuf__ uint32_t* state, __ubuf__ uint32_t* poly, __ubuf__ uint32_t* cursors, uint32_t active)
{
    using namespace AscendC::Reg;
    uint32_t n = active;
    MaskReg m = UpdateMask<uint32_t>(n);
    RegTensor<uint32_t> count, stream;
    LoadAlign(count, cursors);
    Arange((RegTensor<int32_t>&)stream, int32_t(0));
#pragma nounroll
    for (uint16_t pos = 0; pos < 168; pos += 3)
        KemMatrixSamplePos(state, poly, count, stream, m, pos);
    StoreAlign(cursors, count, m);
}
} // namespace ascend_pqc
#endif
