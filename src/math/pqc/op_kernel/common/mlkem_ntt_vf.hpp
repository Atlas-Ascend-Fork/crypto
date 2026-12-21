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
#include "../mlkem_register_ntt.hpp"
#include "../butterfly_indices.hpp"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace ascend_pqc {
__simd_callee__ inline void KemNttStage(
    __ubuf__ int32_t* values, __ubuf__ int32_t* tables, bool inverse, uint16_t stage)
{
    using namespace AscendC::Reg;
    MaskReg mask = CreateMask<int32_t>();
    const uint16_t shift = inverse ? stage + 1 : 7 - stage;

#pragma nounroll
    for (uint16_t chunk = 0; chunk < 128; chunk += 64) {
        RegTensor<int32_t> a, b;
        RegTensor<uint32_t> index, other;
        ButterflyIndices(index, other, shift, chunk, mask);
        Gather(a, values, index, mask);
        Gather(b, values, other, mask);
        KemButterfly(a, b, tables, chunk, inverse, stage, mask);
        Scatter(values, a, index, mask);
        Scatter(values, b, other, mask);
    }
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
}
#if PQC_MLKEM_TUNED_NTT
__simd_vf__ inline void TuneStaticNtt(__ubuf__ int32_t* values, __ubuf__ int32_t* tables, bool inverse)
{
    if (inverse) {
        KemNttStage(values, tables, true, 0);
        KemNttStage(values, tables, true, 1);
        KemNttStage(values, tables, true, 2);
        KemNttStage(values, tables, true, 3);
        KemNttStage(values, tables, true, 4);
        KemNttStage(values, tables, true, 5);
        KemNttStage(values, tables, true, 6);
    } else {
        KemNttStage(values, tables, false, 0);
        KemNttStage(values, tables, false, 1);
        KemNttStage(values, tables, false, 2);
        KemNttStage(values, tables, false, 3);
        KemNttStage(values, tables, false, 4);
        KemNttStage(values, tables, false, 5);
        KemNttStage(values, tables, false, 6);
    }
}

__aicore__ inline void MlKemNttVF(__ubuf__ int32_t* values, __ubuf__ int32_t* tables, bool inverse)
{
    TuneStaticNtt(values, tables, inverse);
}
#else
__simd_vf__ inline void MlKemStageNttVF(__ubuf__ int32_t* values, __ubuf__ int32_t* tables, bool inverse)
{
#pragma nounroll
    for (uint16_t stage = 0; stage < 7; ++stage) {
        KemNttStage(values, tables, inverse, stage);
    }
}
#ifndef PQC_MLKEM_REGISTER_NTT_MASK
#define PQC_MLKEM_REGISTER_NTT_MASK 3
#endif
__aicore__ inline void MlKemNttVF(__ubuf__ int32_t* values, __ubuf__ int32_t* tables, bool inverse)
{
#if PQC_MLKEM_REGISTER_NTT
    if ((inverse ? 2 : 1) & PQC_MLKEM_REGISTER_NTT_MASK) {
        MlKemRegisterNttVF(values, tables, inverse);
        return;
    }
#endif
    MlKemStageNttVF(values, tables, inverse);
}
#endif
} // namespace ascend_pqc
#endif
