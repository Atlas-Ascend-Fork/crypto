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
 * ML-DSA ball-sampling / norm-related vector helpers.
 *
 * Used by rejection sampling and norm checks against the gamma1/gamma2 bounds.
 */
#pragma once
#include "kernel_operator.h"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace ascend_pqc {
__simd_vf__ inline void DsaBallVectorVF(
    __ubuf__ uint32_t* output, __ubuf__ uint32_t* accepted, uint32_t tau, uint32_t signLo, uint32_t signHi)
{
    using namespace AscendC::Reg;
    MaskReg all = CreateMask<uint32_t>(), older, same, low;
    RegTensor<uint32_t> original, positions, lane, index, b, next, lo, hi, shift, c, sign;
    LoadAlign(original, accepted);
    positions = original;
    Arange((RegTensor<int32_t>&)lane, int32_t(0));
#pragma nounroll
    for (uint16_t k = 1; k < tau; ++k) {
        Duplicate(index, uint32_t(k));
        Gather(b, original, index);
        Compares<uint32_t, AscendC::CMPMODE::LT>(older, lane, uint32_t(k), all);
        Compare<uint32_t, AscendC::CMPMODE::EQ>(same, positions, b, older);
        Duplicate(next, 256U - tau + uint32_t(k));
        Select(positions, next, positions, same);
    }
    Duplicate(lo, signLo);
    Duplicate(hi, signHi);
    Duplicate(c, 31U);
    And(shift, lane, c, all);
    ShiftRight(lo, lo, (RegTensor<int32_t>&)shift, all);
    ShiftRight(hi, hi, (RegTensor<int32_t>&)shift, all);
    Compares<uint32_t, AscendC::CMPMODE::LT>(low, lane, 32U, all);
    Select(sign, lo, hi, low);
    Duplicate(c, 1U);
    And(sign, sign, c, all);
    Add(sign, sign, sign, all);
    Sub(sign, c, sign, all);
    uint32_t count = tau;
    MaskReg valid = UpdateMask<uint32_t>(count);
    StoreAlign(output, positions, valid);
    StoreAlign(output + 64, sign, valid);
}
} // namespace ascend_pqc
#endif
