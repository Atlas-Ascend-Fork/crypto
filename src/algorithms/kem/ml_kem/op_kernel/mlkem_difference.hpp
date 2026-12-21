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

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace ascend_pqc {
__simd_vf__ inline void MlKemDifferentVF(
    __ubuf__ uint32_t* a, __ubuf__ uint32_t* b, __ubuf__ uint32_t* out, uint32_t words)
{
    using namespace AscendC::Reg;
    MaskReg all = CreateMask<uint32_t>();
    RegTensor<uint32_t> difference;
    Duplicate(difference, 0U);
    uint32_t remaining = words;
#pragma nounroll
    for (uint16_t offset = 0; offset < words; offset += 64) {
        MaskReg m = UpdateMask<uint32_t>(remaining);
        RegTensor<uint32_t> index, u, v;
        Arange((RegTensor<int32_t>&)index, int32_t(0));
        Adds(index, index, uint32_t(offset), m);
        Duplicate(u, 0U);
        Duplicate(v, 0U);
        Gather(u, a, index, m);
        Gather(v, b, index, m);
        Xor(u, u, v, all);
        Or(difference, difference, u, all);
    }
    Reduce<AscendC::Reg::ReduceType::MAX>(difference, difference, all);
    StoreAlign(out, difference, all);
}
} // namespace ascend_pqc
#endif
