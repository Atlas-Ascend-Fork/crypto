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
#include "mldsa_ascend950_batch_keccak_dual_mask.hpp"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace ascend_pqc {
// Exactly 5 independent padded SHAKE256 states; no unused stream is computed.
// Inputs use 5*64 words; output slots are 5*192 words (max outputWords=192).
__simd_vf__ inline void KeccakMany5MaskSqueeze(__ubuf__ uint32_t* io, __ubuf__ uint32_t* table, uint32_t outputWords)
{
    using namespace AscendC::Reg;
    MaskReg mask = CreateMask<uint32_t>();
    RegTensor<uint32_t> a0, a1, a2, a3, a4, index;
    LoadAlign(a0, io + 0);
    LoadAlign(a1, io + 64);
    LoadAlign(a2, io + 128);
    LoadAlign(a3, io + 192);
    LoadAlign(a4, io + 256);
    Arange((RegTensor<int32_t>&)index, int32_t(0));
#pragma nounroll
    for (uint16_t generated = 0; generated < outputWords; generated += 34) {
        DsaMaskPermute(a0, table, mask);
        DsaMaskPermute(a1, table, mask);
        DsaMaskPermute(a2, table, mask);
        DsaMaskPermute(a3, table, mask);
        DsaMaskPermute(a4, table, mask);
        DsaMaskScatterRate(io + 0, a0, generated, outputWords, index, mask);
        DsaMaskScatterRate(io + 192, a1, generated, outputWords, index, mask);
        DsaMaskScatterRate(io + 384, a2, generated, outputWords, index, mask);
        DsaMaskScatterRate(io + 576, a3, generated, outputWords, index, mask);
        DsaMaskScatterRate(io + 768, a4, generated, outputWords, index, mask);
    }
}

// Exactly 7 independent padded SHAKE256 states; no unused stream is computed.
// Inputs use 7*64 words; output slots are 7*192 words (max outputWords=192).
__simd_vf__ inline void KeccakMany7MaskSqueeze(__ubuf__ uint32_t* io, __ubuf__ uint32_t* table, uint32_t outputWords)
{
    using namespace AscendC::Reg;
    MaskReg mask = CreateMask<uint32_t>();
    RegTensor<uint32_t> a0, a1, a2, a3, a4, a5, a6, index;
    LoadAlign(a0, io + 0);
    LoadAlign(a1, io + 64);
    LoadAlign(a2, io + 128);
    LoadAlign(a3, io + 192);
    LoadAlign(a4, io + 256);
    LoadAlign(a5, io + 320);
    LoadAlign(a6, io + 384);
    Arange((RegTensor<int32_t>&)index, int32_t(0));
#pragma nounroll
    for (uint16_t generated = 0; generated < outputWords; generated += 34) {
        DsaMaskPermute(a0, table, mask);
        DsaMaskPermute(a1, table, mask);
        DsaMaskPermute(a2, table, mask);
        DsaMaskPermute(a3, table, mask);
        DsaMaskPermute(a4, table, mask);
        DsaMaskPermute(a5, table, mask);
        DsaMaskPermute(a6, table, mask);
        DsaMaskScatterRate(io + 0, a0, generated, outputWords, index, mask);
        DsaMaskScatterRate(io + 192, a1, generated, outputWords, index, mask);
        DsaMaskScatterRate(io + 384, a2, generated, outputWords, index, mask);
        DsaMaskScatterRate(io + 576, a3, generated, outputWords, index, mask);
        DsaMaskScatterRate(io + 768, a4, generated, outputWords, index, mask);
        DsaMaskScatterRate(io + 960, a5, generated, outputWords, index, mask);
        DsaMaskScatterRate(io + 1152, a6, generated, outputWords, index, mask);
    }
}
} // namespace ascend_pqc
#endif
