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
__simd_callee__ inline void ButterflyIndices(
    AscendC::Reg::RegTensor<uint32_t>& index, AscendC::Reg::RegTensor<uint32_t>& other, uint16_t shift, uint16_t chunk,
    AscendC::Reg::MaskReg& mask)
{
    using namespace AscendC::Reg;
    const uint32_t length = 1U << shift;
    RegTensor<uint32_t> pair, low, high;
    Arange((RegTensor<int32_t>&)pair, int32_t(0));
    Adds(pair, pair, uint32_t(chunk), mask);
    Duplicate(low, length - 1);
    And(low, pair, low, mask);
    ShiftRights(high, pair, int16_t(shift), mask);
    ShiftLefts(high, high, int16_t(shift + 1), mask);
    Add(index, high, low, mask);
    Adds(other, index, length, mask);
}
} // namespace ascend_pqc
#endif
