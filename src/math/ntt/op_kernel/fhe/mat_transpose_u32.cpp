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

extern "C" __global__ __aicore__ void fhe_mat_transpose_vector_u32_custom(
    GM_ADDR input, GM_ADDR output, uint64_t matrices, uint64_t rows, uint64_t cols)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t S = 32U, T = S * S;
    const uint64_t tiles = rows * cols / T;
    const uint64_t col_tiles = cols / S;
    if (tiles == 0U || col_tiles == 0U) {
        return;
    }
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> iq;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> oq;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scratch;
    pipe.InitBuffer(iq, 1, T * 4U);
    pipe.InitBuffer(oq, 1, T * 4U);
    pipe.InitBuffer(scratch, 2U * T * 4U);
    auto offsets = scratch.Get<uint32_t>();
    litefhe_u32_vec::transpose32_map(offsets, offsets[T].ReinterpretCast<int32_t>());
    AscendC::GlobalTensor<int32_t> ig, og;
    ig.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(input));
    og.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(output));
    for (uint64_t task = AscendC::GetBlockIdx(); task < matrices * tiles; task += AscendC::GetBlockNum()) {
        const uint64_t matrix = task / tiles;
        const uint64_t tile = task % tiles;
        const uint64_t row = (tile / col_tiles) * S;
        const uint64_t col = (tile % col_tiles) * S;
        auto x = iq.AllocTensor<int32_t>();
        AscendC::DataCopyParams read{uint16_t(S), uint16_t(S / 8U), static_cast<uint16_t>((cols - S) / 8U), 0U};
        AscendC::DataCopy(x, ig[matrix * rows * cols + row * cols + col], read);
        iq.EnQue(x);
        auto in = iq.DeQue<int32_t>();
        auto y = oq.AllocTensor<int32_t>();
        AscendC::Gather(y, in, offsets, uint32_t(0), T);
        litefhe_u32_vec::vector_barrier();
        iq.FreeTensor(in);
        oq.EnQue(y);
        auto out = oq.DeQue<int32_t>();
        AscendC::DataCopyParams write{uint16_t(S), uint16_t(S / 8U), 0U, static_cast<uint16_t>((rows - S) / 8U)};
        AscendC::DataCopy(og[matrix * rows * cols + col * rows + row], out, write);
        oq.FreeTensor(out);
    }
}
