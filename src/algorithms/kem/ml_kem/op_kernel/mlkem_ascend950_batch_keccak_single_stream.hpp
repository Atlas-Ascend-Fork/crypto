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
 * Keccak/SHAKE device helpers reused by the batch path.
 *
 * Provides permutation/sponge primitives for matrix sampling, noise PRF, and DSA hashes; may include single, dual-mask,
 * or vector-pipeline forms. This file is a building block and is not launched alone; matrix_batch / noise / flow
 * kernels call it.
 */
#pragma once
#include "pqc_keccak_single.hpp"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace ascend_pqc {
__simd_vf__ inline void PqcExtractKeccakStream(__ubuf__ uint32_t* state, __ubuf__ uint32_t* one, uint32_t stream)
{
    using namespace AscendC::Reg;
    uint32_t n = 50;
    MaskReg m = UpdateMask<uint32_t>(n);
    RegTensor<uint32_t> i, v;
    Arange((RegTensor<int32_t>&)i, int32_t(0));
    ShiftLefts(i, i, int16_t(6), m);
    Adds(i, i, stream, m);
    Gather(v, state, i, m);
    StoreAlign(one, v, m);
}
__simd_vf__ inline void PqcInsertKeccakStream(__ubuf__ uint32_t* state, __ubuf__ uint32_t* one, uint32_t stream)
{
    using namespace AscendC::Reg;
    uint32_t n = 50;
    MaskReg m = UpdateMask<uint32_t>(n);
    RegTensor<uint32_t> i, v;
    Arange((RegTensor<int32_t>&)i, int32_t(0));
    ShiftLefts(i, i, int16_t(6), m);
    Adds(i, i, stream, m);
    LoadAlign(v, one);
    Scatter(state, v, i, m);
}
__aicore__ inline void PqcKeccakSingleStream(
    __ubuf__ uint32_t* state, __ubuf__ uint32_t* one, __ubuf__ uint32_t* table, uint32_t stream)
{
    asc_vf_call<PqcExtractKeccakStream>(state, one, stream);
    AscendC::PipeBarrier<PIPE_V>();
    asc_vf_call<KeccakSinglePermutation>(one, table);
    AscendC::PipeBarrier<PIPE_V>();
    asc_vf_call<PqcInsertKeccakStream>(state, one, stream);
    AscendC::PipeBarrier<PIPE_V>();
}
} // namespace ascend_pqc
#endif
