/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "fhe_u32_wide_simd.h"

// Stream order separates all partial producers from this reduction. It may
// overwrite the first Cube's row-sum buffer only after the fused kernel ends.
extern "C" __global__ __aicore__ void ef_mat_middle_rowsums_u32(
    GM_ADDR partial_sums, GM_ADDR row_sums, uint64_t total_poly, uint64_t limbs)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t D = 256U, ROW_TILES = 64U, ELEMENTS = ROW_TILES * D;
    AscendC::TPipe pipe;
    AscendC::SetDeqScale(half(1.0f));
    AscendC::TQue<AscendC::TPosition::VECIN, 1> input_queue;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> output_queue;
    pipe.InitBuffer(input_queue, 1, ELEMENTS * 4U);
    pipe.InitBuffer(output_queue, 1, D * 4U);
    AscendC::GlobalTensor<int32_t> input, output;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(partial_sums));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(row_sums));
    for (uint64_t task = AscendC::GetBlockIdx(); task < total_poly * limbs; task += AscendC::GetBlockNum()) {
        auto tile = input_queue.AllocTensor<int32_t>();
        AscendC::DataCopy(tile, input[task * ELEMENTS], ELEMENTS);
        input_queue.EnQue(tile);
        tile = input_queue.DeQue<int32_t>();
        for (uint32_t count = ELEMENTS / 2U; count > D; count /= 2U) {
            AscendC::Add(tile, tile, tile[count], count);
            litefhe_u32_vec::vector_barrier();
        }
        auto sums = output_queue.AllocTensor<int32_t>();
        AscendC::Add(sums, tile, tile[D], D);
        litefhe_u32_vec::vector_barrier();
        input_queue.FreeTensor(tile);
        output_queue.EnQue(sums);
        sums = output_queue.DeQue<int32_t>();
        AscendC::DataCopy(output[task * D], sums, D);
        output_queue.FreeTensor(sums);
    }
}
