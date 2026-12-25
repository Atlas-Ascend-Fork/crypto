/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "mlkem_ascend950_batch_math_constants.hpp"

/**
 * ML-KEM NTT / INTT device implementation (scalar or schedule entry).
 *
 * Called on Encaps/KeyGen/Decaps arithmetic paths before basemul; pairs with mlkem_ascend950_batch_poly_ntt_vf.hpp.
 */
#pragma once
#include "mlkem_ascend950_batch_mod_arith.hpp"
namespace ascend_pqc {
// Coefficient SIMD: gather every butterfly of a stage into two contiguous
// 128-element planes. Seven long vector stages replace 127 short calls.
// LUT entries are byte offsets, as required by AscendC Gather.
__aicore__ inline void MlKemCoefficientNtt(
    AscendC::LocalTensor<int32_t> r, AscendC::LocalTensor<int32_t> packed, AscendC::LocalTensor<int32_t> temp,
    AscendC::LocalTensor<int32_t> scratch, AscendC::LocalTensor<int32_t> tables, bool inverse)
{
    if (inverse)
        MlKemFqMul(r, r, kMlKemInvNttScale, scratch, 256);
    for (int stage = 0; stage < 7; ++stage) {
        auto lut = tables[((inverse ? 7 : 0) + stage) * 640];
        AscendC::Gather(packed, r, lut.ReinterpretCast<uint32_t>(), 0U, 256);
        AscendC::PipeBarrier<PIPE_V>();
        auto a = packed, b = packed[128];
        if (inverse) {
            AscendC::Muls(temp, a, 1, 128);
            AscendC::Add(a, temp, b, 128);
            MlKemBarrett(a, a, scratch, 128);
            AscendC::Sub(b, b, temp, 128);
            MlKemFqMulVec(b, b, lut[512], scratch, 128);
        } else {
            MlKemFqMulVec(temp, b, lut[512], scratch, 128);
            AscendC::Sub(b, a, temp, 128);
            AscendC::Add(a, a, temp, 128);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Gather(r, packed, lut[256].ReinterpretCast<uint32_t>(), 0U, 256);
        AscendC::PipeBarrier<PIPE_V>();
    }
    if (inverse)
        MlKemFqMul(r, r, 1, scratch, 256);
}
// Shared implementation for the arithmetic kernel and complete device flow.
// roots are Montgomery-scaled; inverse returns the mlkem-native to-Mont form.
__aicore__ inline void MlKemForwardNtt(
    AscendC::LocalTensor<int32_t> r, AscendC::LocalTensor<int32_t> roots, uint32_t lanes,
    AscendC::LocalTensor<int32_t> temp, AscendC::LocalTensor<int32_t> scratch)
{
    int32_t k = 1;
    for (int32_t len = 128; len >= 2; len >>= 1) {
        for (int32_t start = 0; start < 256; start += 2 * len) {
            auto a = r[start * lanes], b = r[(start + len) * lanes];
            MlKemFqMul(temp, b, roots.GetValue(k++), scratch, len * lanes);
            AscendC::Sub(b, a, temp, len * lanes);
            AscendC::Add(a, a, temp, len * lanes);
        }
    }
}
__aicore__ inline void MlKemInverseNtt(
    AscendC::LocalTensor<int32_t> r, AscendC::LocalTensor<int32_t> roots, uint32_t lanes,
    AscendC::LocalTensor<int32_t> temp, AscendC::LocalTensor<int32_t> scratch)
{
    MlKemFqMul(r, r, kMlKemInvNttScale, scratch, 256 * lanes);
    int32_t k = 127;
    for (int32_t len = 2; len <= 128; len <<= 1) {
        for (int32_t start = 0; start < 256; start += 2 * len) {
            auto a = r[start * lanes], b = r[(start + len) * lanes];
            AscendC::Muls(temp, a, 1, len * lanes);
            AscendC::Add(a, temp, b, len * lanes);
            MlKemBarrett(a, a, scratch, len * lanes);
            AscendC::Sub(b, b, temp, len * lanes);
            MlKemFqMul(b, b, roots.GetValue(k--), scratch, len * lanes);
        }
    }
}
} // namespace ascend_pqc
