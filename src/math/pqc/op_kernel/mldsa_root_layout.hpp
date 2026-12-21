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
#include "mldsa_arithmetic_vf.hpp"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace ascend_pqc {
template <bool Inverse, int Stage>
__simd_callee__ inline void DsaLoadRoots(AscendC::Reg::RegTensor<int32_t>& r, __ubuf__ int32_t* roots, int chunk)
{
    using namespace AscendC::Reg;
    constexpr int offset =
        Inverse ?
            (Stage < 4 ? kMldsaInverseSmallRootOffset + Stage * 128 : kMldsaInverseWideRootOffset + (Stage - 4) * 128) :
            (Stage < 4 ? kMldsaForwardWideRootOffset + Stage * 128 : kMldsaForwardSmallRootOffset + (Stage - 4) * 128);
    LoadAlign(r, roots + offset + chunk);
}
} // namespace ascend_pqc
#endif
