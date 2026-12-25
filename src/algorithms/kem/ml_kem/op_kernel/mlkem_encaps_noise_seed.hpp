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
 * Shared SHAKE seed expansion for Encaps noise AIV and Cube kernels.
 */
#pragma once
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
__simd_vf__ inline void EncapsNoiseSeedInit(
    __ubuf__ uint32_t* state, __ubuf__ uint32_t* seeds, uint32_t firstTask, uint32_t perRequest, uint32_t active,
    uint32_t nonceBase)
{
    using namespace AscendC::Reg;
    uint32_t n = active;
    MaskReg mask = UpdateMask<uint32_t>(n);
    RegTensor<uint32_t> lane, task, request, index, c, value;
    Arange((RegTensor<int32_t>&)lane, int32_t(0));
    Adds(task, lane, firstTask, mask);
    Duplicate(c, (65536U + perRequest - 1) / perRequest);
    Mul(request, task, c, mask);
    ShiftRights(request, request, int16_t(16), mask);
    ShiftLefts(index, request, int16_t(3), mask);
#pragma nounroll
    for (uint16_t word = 0; word < 8; ++word) {
        Adds(c, index, uint32_t(word), mask);
        Gather(value, seeds, c, mask);
        StoreAlign(state + word * 64, value, mask);
    }
    Duplicate(c, perRequest);
    Mul(request, request, c, mask);
    Sub(task, task, request, mask);
    Adds(task, task, nonceBase, mask);
    Duplicate(c, 0x1f00U);
    Or(value, task, c, mask);
    StoreAlign(state + 8 * 64, value, mask);
    Duplicate(c, 0x80000000U);
    StoreAlign(state + 33 * 64, c, mask);
}
#endif
