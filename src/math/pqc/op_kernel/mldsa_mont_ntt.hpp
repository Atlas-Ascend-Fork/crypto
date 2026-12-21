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
#include "mldsa_root_layout.hpp"
#include "register_butterfly_layout.hpp"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace ascend_pqc {

// Twiddles are canonical Montgomery residues. Intermediate signed values
// stay in int32: forward < 5.1q; inverse <= 256(q-1) < INT32_MAX.
// Low(a*b)==low(m*q), hence high-word subtraction is exact without borrow.
template <bool Inverse, int Stage>
__simd_callee__ inline void DsaMontRegisterButterfly(
    AscendC::Reg::RegTensor<int32_t>& a, AscendC::Reg::RegTensor<int32_t>& b, __ubuf__ int32_t* roots, int chunk,
    AscendC::Reg::MaskReg& m)
{
    using namespace AscendC::Reg;
    RegTensor<int32_t> r, t, u, c;
    DsaLoadRoots<Inverse, Stage>(r, roots, chunk);
    if constexpr (Inverse) {
        Sub(t, a, b, m);
        Add(a, a, b, m);
        DsaLazyMontMul(u, t, r, m);
        b = u;
        if constexpr (Stage == 7) {
            Duplicate(c, 16382);
            DsaLazyMontMul(a, a, c, m);
            DsaLazyMontMul(b, b, c, m);
        }
    } else {
        if constexpr (Stage == 0) {
            DsaNormalizePair(a, b, m);
        }
        DsaLazyMontMul(t, b, r, m);
        Sub(u, a, t, m);
        Add(a, a, t, m);
        b = u;
    }
}
template <bool Inverse, int Stage, int Shift>
__simd_callee__ inline void DsaMontRegisterPair(
    AscendC::Reg::RegTensor<int32_t>& x, AscendC::Reg::RegTensor<int32_t>& y, __ubuf__ int32_t* roots, int chunk,
    AscendC::Reg::MaskReg& m)
{
    AscendC::Reg::RegTensor<int32_t> a, b;
    PqcPackButterfly<Shift>(a, b, x, y, m);
    DsaMontRegisterButterfly<Inverse, Stage>(a, b, roots, chunk, m);
    PqcUnpackButterfly<Shift>(x, y, a, b, m);
}
__simd_callee__ inline void DsaLoadRegisters(
    __ubuf__ int32_t* values, AscendC::Reg::RegTensor<int32_t>& v0, AscendC::Reg::RegTensor<int32_t>& v1,
    AscendC::Reg::RegTensor<int32_t>& v2, AscendC::Reg::RegTensor<int32_t>& v3)
{
    using namespace AscendC::Reg;
    LoadAlign(v0, values);
    LoadAlign(v1, values + 64);
    LoadAlign(v2, values + 128);
    LoadAlign(v3, values + 192);
}
__simd_callee__ inline void DsaStoreCanonical(
    __ubuf__ int32_t* values, AscendC::Reg::RegTensor<int32_t>& v0, AscendC::Reg::RegTensor<int32_t>& v1,
    AscendC::Reg::RegTensor<int32_t>& v2, AscendC::Reg::RegTensor<int32_t>& v3, AscendC::Reg::MaskReg& m)
{
    using namespace AscendC::Reg;
    DsaLazyCanonical(v0, m);
    DsaLazyCanonical(v1, m);
    DsaLazyCanonical(v2, m);
    DsaLazyCanonical(v3, m);
    StoreAlign(values, v0, m);
    StoreAlign(values + 64, v1, m);
    StoreAlign(values + 128, v2, m);
    StoreAlign(values + 192, v3, m);
}
__aicore__ inline void MlDsaMontNttWideVF(__ubuf__ int32_t* values, __ubuf__ int32_t* roots, bool inverse)
{
    for (uint16_t stage = 0; stage < 8; ++stage) {
        MlDsaNttStageVF<true>(values, roots, stage, inverse);
        AscendC::PipeBarrier<PIPE_V>();
    }
}
} // namespace ascend_pqc
#endif
