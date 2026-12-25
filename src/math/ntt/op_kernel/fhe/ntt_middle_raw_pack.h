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
#include "byte_pack.h"
#include "ntt_middle_ub.h"

namespace turbofhe_npu {

template <uint32_t T>
__aicore__ inline void finish_middle_raw_ub(
    AscendC::LocalTensor<int32_t> work, AscendC::LocalTensor<int32_t> cube, AscendC::LocalTensor<int32_t> output,
    AscendC::LocalTensor<int32_t> weights, AscendC::LocalTensor<int32_t> shoups, uint32_t q, uint64_t mu)
{
    NttScalarParams sp{};
    if (make_ntt_scalar_params(q, mu, sp)) {
        middle_raw_arithmetic<T>(work, cube, output, weights, shoups, sp);
    }
}

} // namespace turbofhe_npu

namespace litefhe_u32_vec {

// Input is the exact Shoup remainder rho in [0, 2q), q <= 0x7f7f7f80.
// Represents z = rho - q directly as four signed balanced INT8 planes.
template <uint32_t T>
__aicore__ inline void pack_middle_raw_bytes(
    AscendC::LocalTensor<int8_t> output, AscendC::LocalTensor<int32_t> input, uint32_t q,
    AscendC::LocalTensor<int32_t> words, AscendC::LocalTensor<half> halves, AscendC::LocalTensor<int32_t> biased)
{
    AscendC::Adds(biased, input, int32_t(0x80808080U - q), T);
    vector_barrier();
    extract_biased_bytes<T>(output, words, halves, biased);
}

} // namespace litefhe_u32_vec
