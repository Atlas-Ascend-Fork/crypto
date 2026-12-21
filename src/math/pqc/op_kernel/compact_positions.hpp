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
__simd_callee__ inline void CompactPositions64(
    AscendC::Reg::RegTensor<uint32_t>& scan, AscendC::Reg::RegTensor<uint32_t>& lane,
    AscendC::Reg::RegTensor<uint32_t>& base, AscendC::Reg::RegTensor<uint32_t>& target, AscendC::Reg::MaskReg& m)
{
    using namespace AscendC::Reg;
    RegTensor<uint32_t> index, c, prior, t, last;
#pragma nounroll
    for (uint16_t step = 1; step < 64; step *= 2) {
        Adds(index, lane, uint32_t(0U - step), m);
        Duplicate(c, 63U);
        And(index, index, c, m);
        Gather(prior, scan, index);
        Adds(t, lane, uint32_t(0U - step), m);
        ShiftRights((RegTensor<int32_t>&)t, (RegTensor<int32_t>&)t, int16_t(31), m);
        Not(t, t, m);
        And(prior, prior, t, m);
        Add(scan, scan, prior, m);
    }
    Add(target, base, scan, m);
    Adds(target, target, uint32_t(-1), m);
    Duplicate(index, 63U);
    Gather(last, scan, index);
    Add(base, base, last, m);
}
} // namespace ascend_pqc
#endif
