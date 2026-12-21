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
#include "mldsa_sparse_window_vf.hpp"
#include "mldsa_norm_vf.hpp"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace ascend_pqc {
// Complete one polynomial before checking its public acceptance bound.
// Small and t0 products stay within tau*4096, hence signed int32 is exact.
__simd_vf__ inline void DsaSparseResponseVF(
    __ubuf__ int32_t* accumulator, __ubuf__ int32_t* secret, __ubuf__ uint32_t* sparse, __ubuf__ int32_t* window,
    __ubuf__ int32_t* maximum, uint32_t tau, uint32_t mode)
{
    using namespace AscendC::Reg;
    MaskReg m = CreateMask<int32_t>();
    InitSparseWindow(window, secret);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    RegTensor<int32_t> s0, s1, s2, s3;
    DsaSparseProduct(window, sparse, tau, s0, s1, s2, s3, m);
    RegTensor<int32_t> largest, a, b, magnitude;
    Duplicate(largest, 0);
#pragma unroll
    for (uint16_t quarter = 0; quarter < 4; ++quarter) {
        if (quarter == 0)
            b = s0;
        else if (quarter == 1)
            b = s1;
        else if (quarter == 2)
            b = s2;
        else
            b = s3;
        LoadAlign(a, accumulator + quarter * 64);
        // Same centered arithmetic as the unfused path.
        MlDsaCenterReg(b, m);
        if (mode == 1)
            Sub(a, a, b, m);
        else
            Add(a, a, b, m);
        MlDsaCenterReg(a, m);
        if (mode == 2)
            Abs(magnitude, b, m);
        else
            Abs(magnitude, a, m);
        Max(largest, largest, magnitude, m);
        StoreAlign(accumulator + quarter * 64, a, m);
    }
    Reduce<ReduceType::MAX>(largest, largest, m);
    StoreAlign(maximum, largest, m);
}
} // namespace ascend_pqc
#endif
