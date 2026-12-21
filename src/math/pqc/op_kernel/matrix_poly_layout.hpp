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
#ifndef PQC_MATRIX_POLY_LAYOUT
#define PQC_MATRIX_POLY_LAYOUT 0
#endif
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace ascend_pqc {
constexpr uint32_t kMatrixPolyWords = PQC_MATRIX_POLY_LAYOUT == 1 ? 256 * 72 :
                                      PQC_MATRIX_POLY_LAYOUT >= 2 ? 64 * 264 :
                                                                    64 * 256;
__simd_callee__ inline void MatrixPolyIndex(
    AscendC::Reg::RegTensor<uint32_t>& index, AscendC::Reg::RegTensor<uint32_t>& coefficient,
    AscendC::Reg::RegTensor<uint32_t>& stream, AscendC::Reg::MaskReg& m)
{
    using namespace AscendC::Reg;
#if PQC_MATRIX_POLY_LAYOUT == 1
    RegTensor<uint32_t> c;
    Duplicate(c, 72U);
    Mul(index, coefficient, c, m);
    Add(index, index, stream, m);
#elif PQC_MATRIX_POLY_LAYOUT >= 2
    RegTensor<uint32_t> c;
    Duplicate(c, 264U);
    Mul(index, stream, c, m);
    Add(index, index, coefficient, m);
#else
    ShiftLefts(index, coefficient, int16_t(6), m);
    Add(index, index, stream, m);
#endif
}
__simd_callee__ inline void MatrixPolyTransposeBody(__ubuf__ uint32_t* source, __ubuf__ uint32_t* dest, uint32_t active)
{
    using namespace AscendC::Reg;
    MaskReg m = CreateMask<uint32_t>();
    RegTensor<uint32_t> offsets, index, value, c;
    Arange((RegTensor<int32_t>&)offsets, int32_t(0));
#if PQC_MATRIX_POLY_LAYOUT == 1
    Duplicate(c, 72U);
    Mul(offsets, offsets, c, m);
#else
    ShiftLefts(offsets, offsets, int16_t(6), m);
#endif
#pragma nounroll
    for (uint16_t s = 0; s < active; ++s) {
#pragma nounroll
        for (uint16_t chunk = 0; chunk < 4; ++chunk) {
#if PQC_MATRIX_POLY_LAYOUT >= 2
            LoadAlign(value, source + s * 264 + chunk * 64);
#else
            Adds(index, offsets, uint32_t(chunk * 64 * (PQC_MATRIX_POLY_LAYOUT == 1 ? 72 : 64) + s), m);
            Gather(value, source, index, m);
#endif
            StoreAlign(dest + s * 256 + chunk * 64, value, m);
        }
    }
}
} // namespace ascend_pqc
#endif
