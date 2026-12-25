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
/** 对一条 mask 流做 24 轮 Keccak，轮函数复用单状态实现。 */
__simd_callee__ inline void DsaMaskPermute(
    AscendC::Reg::RegTensor<uint32_t>& a, __ubuf__ uint32_t* table, AscendC::Reg::MaskReg& mask)
{
#pragma nounroll
    for (uint16_t round = 0; round < 24; ++round)
        KeccakSingleRound(a, table, round, mask);
}

/** 按 SHAKE256 rate=34 字挤出一段 mask 输出。 */
__simd_callee__ inline void DsaMaskScatterRate(
    __ubuf__ uint32_t* dst, AscendC::Reg::RegTensor<uint32_t>& a, uint32_t generated, uint32_t outputWords,
    AscendC::Reg::RegTensor<uint32_t>& index, AscendC::Reg::MaskReg& mask)
{
    using namespace AscendC::Reg;
    uint32_t count = outputWords - generated;
    if (count > 34)
        count = 34;
    MaskReg outMask = UpdateMask<uint32_t>(count);
    RegTensor<uint32_t> target;
    Adds(target, index, uint32_t(generated), mask);
    Scatter(dst, a, target, outMask);
}

// Two independent, already-padded SHAKE256 states share lookup registers.
// Inputs occupy words [0,64) and [64,128); outputs occupy [0,256), [256,512).
__simd_vf__ inline void KeccakDualMaskSqueeze(__ubuf__ uint32_t* io, __ubuf__ uint32_t* table, uint32_t outputWords)
{
    using namespace AscendC::Reg;
    MaskReg mask = CreateMask<uint32_t>();
    RegTensor<uint32_t> a0, a1, index;
    LoadAlign(a0, io);
    LoadAlign(a1, io + 64);
    Arange((RegTensor<int32_t>&)index, int32_t(0));
#pragma nounroll
    for (uint16_t generated = 0; generated < outputWords; generated += 34) {
        DsaMaskPermute(a0, table, mask);
        DsaMaskPermute(a1, table, mask);
        DsaMaskScatterRate(io, a0, generated, outputWords, index, mask);
        DsaMaskScatterRate(io + 256, a1, generated, outputWords, index, mask);
    }
}

// Four independent, already-padded SHAKE256 states.
// Inputs use four 64-word slots; outputs use four 192-word slots.
__simd_vf__ inline void KeccakQuadMaskSqueeze(__ubuf__ uint32_t* io, __ubuf__ uint32_t* table, uint32_t outputWords)
{
    using namespace AscendC::Reg;
    MaskReg mask = CreateMask<uint32_t>();
    RegTensor<uint32_t> a0, a1, a2, a3, index;
    LoadAlign(a0, io);
    LoadAlign(a1, io + 64);
    LoadAlign(a2, io + 128);
    LoadAlign(a3, io + 192);
    Arange((RegTensor<int32_t>&)index, int32_t(0));
#pragma nounroll
    for (uint16_t generated = 0; generated < outputWords; generated += 34) {
        DsaMaskPermute(a0, table, mask);
        DsaMaskPermute(a1, table, mask);
        DsaMaskPermute(a2, table, mask);
        DsaMaskPermute(a3, table, mask);
        DsaMaskScatterRate(io, a0, generated, outputWords, index, mask);
        DsaMaskScatterRate(io + 192, a1, generated, outputWords, index, mask);
        DsaMaskScatterRate(io + 384, a2, generated, outputWords, index, mask);
        DsaMaskScatterRate(io + 576, a3, generated, outputWords, index, mask);
    }
}
} // namespace ascend_pqc
#endif
