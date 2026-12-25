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
 * ML-DSA batch device/host component (950).
 * Cross-request batch throughput path.
 */
#pragma once
#include "mldsa_ascend950_batch_math_constants.hpp"
#include "kernel_operator.h"
#include "mldsa_ascend950_batch_mont_ntt.hpp"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace ascend_pqc {
// acc is an ordinary, normalized inverse-NTT polynomial in [0,q).
// product is the exact signed tau-sparse convolution of t1<<13:
// |product| <= 60*(q-1), hence |acc-product| < 61*q < 2^29.
// Canonicalization reuses DsaLazyCanonical so the 2^23 fold stays identical
// to the Montgomery NTT write-back, without duplicating that 10-line block.
__simd_vf__ inline void MlDsaSparseVerifySubtractVF(__ubuf__ int32_t* acc, __ubuf__ int32_t* product)
{
    using namespace AscendC::Reg;
    MaskReg m = CreateMask<int32_t>();
#pragma nounroll
    for (uint16_t off = 0; off < 256; off += 64) {
        RegTensor<int32_t> a, b;
        LoadAlign(a, acc + off);
        LoadAlign(b, product + off);
        Sub(a, a, b, m);
        DsaLazyCanonical(a, m);
        StoreAlign(acc + off, a, m);
    }
}
} // namespace ascend_pqc
#endif
