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
 * ML-KEM polynomial NTT / INTT vector primitives (7 butterfly stages).
 *
 * MlKemStageNttVF: in-place transform of a 256-point polynomial; tables store
 * zeta by stage.
 *   - inverse=false: CT butterfly a' = a+w*b, b' = a-w*b (w already Montgomery)
 *   - inverse=true: GS butterfly, with stage-0 scaling by
 * mont(kMlKemInvNttScale) The last stage (stage==6) fuses Barrett + sign
 * correction and emits canonical coefficients, avoiding two extra reductions in
 * the host or outer kernel.
 *
 * Indexing: pair in [0,128) maps to butterfly pair (index, index+length);
 * length = 2^shift; the shift direction is reversed for the inverse transform.
 */
#pragma once
#include "mlkem_ascend950_batch_basemul_vf.hpp"
#include "mlkem_ascend950_batch_math_constants.hpp"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace ascend_pqc {
__simd_callee__ inline void MlKemNttPairIndex(
    AscendC::Reg::RegTensor<uint32_t>& index, AscendC::Reg::RegTensor<uint32_t>& other, uint16_t chunk, uint16_t shift,
    uint32_t length, AscendC::Reg::MaskReg& mask)
{
    using namespace AscendC::Reg;
    RegTensor<uint32_t> pair, low, high;
    Arange((RegTensor<int32_t>&)pair, int32_t(0));
    Adds(pair, pair, uint32_t(chunk), mask);
    Duplicate(low, length - 1);
    And(low, pair, low, mask);
    ShiftRights(high, pair, int16_t(shift), mask);
    ShiftLefts(high, high, int16_t(shift + 1), mask);
    Add(index, high, low, mask);
    Adds(other, index, length, mask);
}
__simd_callee__ inline void MlKemNttInverseButterfly(
    AscendC::Reg::RegTensor<int32_t>& a, AscendC::Reg::RegTensor<int32_t>& b, AscendC::Reg::RegTensor<int32_t>& r,
    uint16_t stage, AscendC::Reg::MaskReg& mask)
{
    using namespace AscendC::Reg;
    RegTensor<int32_t> t, u, c;
    if (stage == 0) {
        Duplicate(c, kMlKemInvNttScale);
        Mul(a, a, c, mask);
        MlKemMontgomeryReg(a, mask);
        Mul(b, b, c, mask);
        MlKemMontgomeryReg(b, mask);
    }
    Add(t, a, b, mask);
    Sub(b, b, a, mask);
    Duplicate(c, kMlKemBarrettMu);
    Mul(u, t, c, mask);
    Adds(u, u, int32_t(1 << 25), mask);
    ShiftRights(u, u, int16_t(26), mask);
    Duplicate(c, kMlKemModulus);
    Mul(u, u, c, mask);
    Sub(a, t, u, mask);
    Mul(b, b, r, mask);
    MlKemMontgomeryReg(b, mask);
    if (stage == 6) {
        MlKemMontgomeryReg(a, mask);
        MlKemMontgomeryReg(b, mask);
    }
}
__simd_callee__ inline void MlKemNttForwardButterfly(
    AscendC::Reg::RegTensor<int32_t>& a, AscendC::Reg::RegTensor<int32_t>& b, AscendC::Reg::RegTensor<int32_t>& r,
    AscendC::Reg::MaskReg& mask)
{
    using namespace AscendC::Reg;
    RegTensor<int32_t> t;
    Mul(t, b, r, mask);
    MlKemMontgomeryReg(t, mask);
    Sub(b, a, t, mask);
    Add(a, a, t, mask);
}
__simd_callee__ inline void MlKemNttFinalCanonical(
    AscendC::Reg::RegTensor<int32_t>& a, AscendC::Reg::RegTensor<int32_t>& b, bool inverse, AscendC::Reg::MaskReg& mask)
{
    using namespace AscendC::Reg;
    RegTensor<int32_t> t, u, c;
    if (!inverse) {
        Duplicate(c, kMlKemBarrettMu);
        Mul(t, a, c, mask);
        Mul(u, b, c, mask);
        Adds(t, t, int32_t(1 << 25), mask);
        Adds(u, u, int32_t(1 << 25), mask);
        ShiftRights(t, t, int16_t(26), mask);
        ShiftRights(u, u, int16_t(26), mask);
        Duplicate(c, kMlKemModulus);
        Mul(t, t, c, mask);
        Mul(u, u, c, mask);
        Sub(a, a, t, mask);
        Sub(b, b, u, mask);
    }
    ShiftRights(t, a, int16_t(31), mask);
    ShiftRights(u, b, int16_t(31), mask);
    Duplicate(c, kMlKemModulus);
    And(t, t, c, mask);
    And(u, u, c, mask);
    Add(a, a, t, mask);
    Add(b, b, u, mask);
}
__simd_callee__ inline void MlKemStageNttChunk(
    __ubuf__ int32_t* values, __ubuf__ int32_t* tables, bool inverse, uint16_t stage, uint16_t chunk, uint16_t shift,
    uint32_t length, AscendC::Reg::MaskReg& mask)
{
    using namespace AscendC::Reg;
    RegTensor<int32_t> a, b, r;
    RegTensor<uint32_t> index, other;
    MlKemNttPairIndex(index, other, chunk, shift, length, mask);
    Gather(a, values, index, mask);
    Gather(b, values, other, mask);
    LoadAlign(r, tables + ((inverse ? 7 : 0) + stage) * 640 + 512 + chunk);
    if (inverse)
        MlKemNttInverseButterfly(a, b, r, stage, mask);
    else
        MlKemNttForwardButterfly(a, b, r, mask);
    if (stage == 6)
        MlKemNttFinalCanonical(a, b, inverse, mask);
    Scatter(values, a, index, mask);
    Scatter(values, b, other, mask);
}
__simd_vf__ inline void MlKemStageNttVF(__ubuf__ int32_t* values, __ubuf__ int32_t* tables, bool inverse)
{
    using namespace AscendC::Reg;
    MaskReg mask = CreateMask<int32_t>();
#pragma nounroll
    for (uint16_t stage = 0; stage < 7; ++stage) {
        const uint16_t shift = inverse ? stage + 1 : 7 - stage;
        const uint32_t length = 1U << shift;
#pragma nounroll
        for (uint16_t chunk = 0; chunk < 128; chunk += 64)
            MlKemStageNttChunk(values, tables, inverse, stage, chunk, shift, length, mask);
        AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
    }
}
__aicore__ inline void MlKemNttVF(__ubuf__ int32_t* values, __ubuf__ int32_t* tables, bool inverse)
{
    MlKemStageNttVF(values, tables, inverse);
}
} // namespace ascend_pqc
#endif
