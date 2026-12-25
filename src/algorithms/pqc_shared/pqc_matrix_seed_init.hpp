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
 * Matrix seed helpers used inline by ML-KEM and ML-DSA batch matrix kernels.
 * Defines UB/GM addressing, transpose, or grouped sampling helpers called by matrix_batch.
 */
#pragma once
#include "kernel_operator.h"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace ascend_pqc {
// A tile touches at most 5 DSA or 17 KEM requests. Load their rho values
// with aligned DMA, then expand into word-major SHAKE lanes in one VF.
// firstTask+lane < perRequest+64 <= 120. In this bounded interval the
// ceil(2^16/divisor) quotient is exact for divisors 2..56 used here.
__simd_vf__ inline void PqcMatrixSeedInit(
    __ubuf__ uint32_t* state, __ubuf__ uint32_t* seeds, uint32_t firstTask, uint32_t perRequest, uint32_t columns,
    uint32_t active, bool kem)
{
    using namespace AscendC::Reg;
    uint32_t n = active;
    MaskReg m = UpdateMask<uint32_t>(n);
    RegTensor<uint32_t> lane, task, request, index, c, v, row, col;
    Arange((RegTensor<int32_t>&)lane, int32_t(0));
    Adds(task, lane, firstTask, m);
    Duplicate(c, (65536U + perRequest - 1) / perRequest);
    Mul(request, task, c, m);
    ShiftRights(request, request, int16_t(16), m);
    ShiftLefts(index, request, int16_t(3), m);
#pragma nounroll
    for (uint16_t word = 0; word < 8; ++word) {
        Adds(c, index, uint32_t(word), m);
        Gather(v, seeds, c, m);
        StoreAlign(state + word * 64, v, m);
    }
    Duplicate(c, perRequest);
    Mul(request, request, c, m);
    Sub(task, task, request, m);
    Duplicate(c, (65536U + columns - 1) / columns);
    Mul(row, task, c, m);
    ShiftRights(row, row, int16_t(16), m);
    Duplicate(c, columns);
    Mul(col, row, c, m);
    Sub(col, task, col, m);
    if (kem) {
        ShiftLefts(col, col, int16_t(8), m);
        Or(v, row, col, m);
    } else {
        ShiftLefts(row, row, int16_t(8), m);
        Or(v, row, col, m);
    }
    Duplicate(c, 0x1f0000U);
    Or(v, v, c, m);
    StoreAlign(state + 8 * 64, v, m);
    Duplicate(c, 0x80000000U);
    StoreAlign(state + 41 * 64, c, m);
}
__simd_vf__ inline void PqcNoiseSeedInit(
    __ubuf__ uint32_t* state, __ubuf__ uint32_t* seeds, uint32_t firstTask, uint32_t perRequest, uint32_t active,
    bool dsa)
{
    using namespace AscendC::Reg;
    uint32_t n = active;
    MaskReg m = UpdateMask<uint32_t>(n);
    RegTensor<uint32_t> lane, task, request, index, c, v;
    Arange((RegTensor<int32_t>&)lane, int32_t(0));
    Adds(task, lane, firstTask, m);
    Duplicate(c, (65536U + perRequest - 1) / perRequest);
    Mul(request, task, c, m);
    ShiftRights(request, request, int16_t(16), m);
    ShiftLefts(index, request, int16_t(dsa ? 4 : 3), m);
#pragma nounroll
    for (uint16_t word = 0; word < (dsa ? 16 : 8); ++word) {
        Adds(c, index, uint32_t(word), m);
        Gather(v, seeds, c, m);
        StoreAlign(state + word * 64, v, m);
    }
    Duplicate(c, perRequest);
    Mul(request, request, c, m);
    Sub(task, task, request, m);
    Duplicate(c, dsa ? 0x1f0000U : 0x1f00U);
    Or(task, task, c, m);
    StoreAlign(state + (dsa ? 16 : 8) * 64, task, m);
    Duplicate(c, 0x80000000U);
    StoreAlign(state + 33 * 64, c, m);
}
} // namespace ascend_pqc
#endif
