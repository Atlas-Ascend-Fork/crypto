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
 * ML-DSA norm-check vector primitive (rejection sampling).
 */
#pragma once
#include "mldsa_ascend950_batch_math_constants.hpp"
#include "kernel_operator.h"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace ascend_pqc {
__simd_callee__ inline void MlDsaCenterReg(AscendC::Reg::RegTensor<int32_t>& value, AscendC::Reg::MaskReg& mask)
{
    using namespace AscendC::Reg;
    RegTensor<int32_t> t, c;
    Adds(t, value, int32_t(1 << 22), mask);
    ShiftRights(t, t, int16_t(23), mask);
    Duplicate(c, kMlDsaModulus);
    Mul(t, t, c, mask);
    Sub(value, value, t, mask);
}
// mode 0: z=y+cs1; 1: r0=w0-cs2; 2: w0+=ct0, checking ct0 only.
// The predicate is published after the same full polynomial as the scalar
// path, so rejection order, nonce selection and encoded signatures agree.
__simd_vf__ inline void MlDsaResponseNormVF(
    __ubuf__ int32_t* accumulator, __ubuf__ int32_t* correction, __ubuf__ int32_t* maximum, uint32_t mode)
{
    using namespace AscendC::Reg;
    MaskReg mask = CreateMask<int32_t>();
    RegTensor<int32_t> a, b, magnitude, largest;
    Duplicate(largest, 0);
#pragma nounroll
    for (uint16_t offset = 0; offset < 256; offset += 64) {
        LoadAlign(a, accumulator + offset);
        LoadAlign(b, correction + offset);
        MlDsaCenterReg(b, mask);
        if (mode == 1)
            Sub(a, a, b, mask);
        else
            Add(a, a, b, mask);
        MlDsaCenterReg(a, mask);
        if (mode == 2)
            Abs(magnitude, b, mask);
        else
            Abs(magnitude, a, mask);
        Max(largest, largest, magnitude, mask);
        StoreAlign(accumulator + offset, a, mask);
    }
    Reduce<AscendC::Reg::ReduceType::MAX>(largest, largest, mask);
    StoreAlign(maximum, largest, mask);
}
} // namespace ascend_pqc
#endif
