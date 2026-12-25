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
 * Shared matrix-row BaseMul accumulate. PolyStride is 256 for dense NTT
 * polynomials and 264 for the padded SampleNTT layout used by Encaps consume.
 */
#pragma once
#include "mlkem_codec_vf.hpp"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace ascend_pqc {
template <uint32_t Mode>
__simd_callee__ inline void MlKemMatrixDotReducePair(
    AscendC::Reg::RegTensor<int32_t>& u, AscendC::Reg::RegTensor<int32_t>& e, AscendC::Reg::RegTensor<int32_t>& se,
    AscendC::Reg::RegTensor<int32_t>& so, AscendC::Reg::MaskReg& m)
{
    using namespace AscendC::Reg;
    RegTensor<int32_t> q;
    if constexpr (Mode == 0) {
        MlKemDivideReg(q, u, se, m);
        MlKemDivideReg(q, e, so, m);
    } else {
        MlKemRemainderReg(u, se, m);
        MlKemRemainderReg(e, so, m);
    }
}
template <uint32_t Mode>
__simd_callee__ inline void MlKemMatrixDotColumn(
    AscendC::Reg::RegTensor<int32_t>& se, AscendC::Reg::RegTensor<int32_t>& so, __ubuf__ int32_t* a, __ubuf__ int32_t* b,
    AscendC::Reg::RegTensor<uint32_t>& i, AscendC::Reg::RegTensor<uint32_t>& j, AscendC::Reg::RegTensor<int32_t>& r,
    AscendC::Reg::MaskReg& m)
{
    using namespace AscendC::Reg;
    RegTensor<int32_t> a0, a1, b0, b1, p0, p1, t, u, e, o, q;
    Gather(a0, a, i, m);
    Gather(a1, a, j, m);
    Gather(b0, b, i, m);
    Gather(b1, b, j, m);
    Mul(p0, a0, b0, m);
    Mul(p1, a1, b1, m);
    if constexpr (Mode == 0)
        MlKemDivideReg(q, u, p1, m);
    else
        MlKemRemainderReg(u, p1, m);
    Mul(t, u, r, m);
    Add(e, p0, t, m);
    Add(se, se, e, m);
    MlKemOddProduct<Mode>(o, a0, a1, b0, b1, p0, p1, m);
    Add(so, so, o, m);
}
template <uint32_t Mode, uint32_t PolyStride>
__simd_callee__ inline void MlKemMatrixDotChunk(
    __ubuf__ int32_t* out, __ubuf__ int32_t* matrix, __ubuf__ int32_t* vector, __ubuf__ int32_t* roots, uint32_t k,
    uint32_t row, bool transpose, uint16_t off, AscendC::Reg::MaskReg& m)
{
    using namespace AscendC::Reg;
    RegTensor<uint32_t> i, j;
    RegTensor<int32_t> r, u, e, se, so;
    Arange((RegTensor<int32_t>&)i, int32_t(0));
    Adds(i, i, uint32_t(off), m);
    ShiftLefts(i, i, int16_t(1), m);
    Adds(j, i, 1U, m);
    LoadAlign(r, roots + off);
    MlKemMontgomeryReg(r, m);
    MlKemCanonicalReg(r, m);
    Duplicate(se, 0);
    Duplicate(so, 0);
#pragma nounroll
    for (uint16_t col = 0; col < k; ++col) {
        auto* a = matrix + (transpose ? (col * k + row) : (row * k + col)) * PolyStride;
        auto* b = vector + col * 256;
        MlKemMatrixDotColumn<Mode>(se, so, a, b, i, j, r, m);
    }
    MlKemMatrixDotReducePair<Mode>(u, e, se, so, m);
    Scatter(out, u, i, m);
    Scatter(out, e, j, m);
}
template <uint32_t Mode, uint32_t PolyStride>
__simd_callee__ inline void MlKemMatrixDotStridedVF(
    __ubuf__ int32_t* out, __ubuf__ int32_t* matrix, __ubuf__ int32_t* vector, __ubuf__ int32_t* roots, uint32_t k,
    uint32_t row, bool transpose)
{
    using namespace AscendC::Reg;
    MaskReg m = CreateMask<int32_t>();
#pragma nounroll
    for (uint16_t off = 0; off < 128; off += 64)
        MlKemMatrixDotChunk<Mode, PolyStride>(out, matrix, vector, roots, k, row, transpose, off, m);
}
} // namespace ascend_pqc
#endif
