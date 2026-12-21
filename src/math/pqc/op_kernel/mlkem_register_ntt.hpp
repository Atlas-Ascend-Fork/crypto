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
#include "mlkem_basemul_vf.hpp"
#include "register_butterfly_layout.hpp"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace ascend_pqc {
__simd_callee__ inline void KemButterfly(
    AscendC::Reg::RegTensor<int32_t>& a, AscendC::Reg::RegTensor<int32_t>& b, __ubuf__ int32_t* tables, int chunk,
    bool inverse, uint16_t stage, AscendC::Reg::MaskReg& mask)
{
    using namespace AscendC::Reg;
    RegTensor<int32_t> r, t, u, c;
    LoadAlign(r, tables + ((inverse ? 7 : 0) + stage) * 640 + 512 + chunk);
    if (inverse) {
        if (stage == 0) {
            Duplicate(c, 1441);
            Mul(a, a, c, mask);
            MlKemMontgomeryReg(a, mask);
            Mul(b, b, c, mask);
            MlKemMontgomeryReg(b, mask);
        }
        Add(t, a, b, mask);
        Sub(b, b, a, mask);
        Duplicate(c, 20159);
        Mul(u, t, c, mask);
        Adds(u, u, int32_t(1 << 25), mask);
        ShiftRights(u, u, int16_t(26), mask);
        Duplicate(c, 3329);
        Mul(u, u, c, mask);
        Sub(a, t, u, mask);
        Mul(b, b, r, mask);
        MlKemMontgomeryReg(b, mask);
        if (stage == 6) {
            MlKemMontgomeryReg(a, mask);
            MlKemMontgomeryReg(b, mask);
        }
    } else {
        Mul(t, b, r, mask);
        MlKemMontgomeryReg(t, mask);
        Sub(b, a, t, mask);
        Add(a, a, t, mask);
    }
    if (stage == 6)
        KemCanonicalPair(a, b, inverse, mask);
}
template <bool Inverse, int Stage>
__simd_callee__ inline void KemRegisterButterfly(
    AscendC::Reg::RegTensor<int32_t>& a, AscendC::Reg::RegTensor<int32_t>& b, __ubuf__ int32_t* tables, int chunk,
    AscendC::Reg::MaskReg& m)
{
    KemButterfly(a, b, tables, chunk, Inverse, Stage, m);
}
template <bool Inverse, int Stage, int Shift>
__simd_callee__ inline void KemRegisterPair(
    AscendC::Reg::RegTensor<int32_t>& x, AscendC::Reg::RegTensor<int32_t>& y, __ubuf__ int32_t* tables, int chunk,
    AscendC::Reg::MaskReg& m)
{
    AscendC::Reg::RegTensor<int32_t> a, b;
    PqcPackButterfly<Shift>(a, b, x, y, m);
    KemRegisterButterfly<Inverse, Stage>(a, b, tables, chunk, m);
    PqcUnpackButterfly<Shift>(x, y, a, b, m);
}
__simd_vf__ inline void MlKemRegisterNttVF(__ubuf__ int32_t* values, __ubuf__ int32_t* tables, bool inverse)
{
    using namespace AscendC::Reg;
    MaskReg m = CreateMask<int32_t>();
    RegTensor<int32_t> v0, v1, v2, v3;
    LoadAlign(v0, values);
    LoadAlign(v1, values + 64);
    LoadAlign(v2, values + 128);
    LoadAlign(v3, values + 192);
    if (inverse) {
        KemRegisterPair<true, 0, 1>(v0, v1, tables, 0, m);
        KemRegisterPair<true, 0, 1>(v2, v3, tables, 64, m);
        KemRegisterPair<true, 1, 2>(v0, v1, tables, 0, m);
        KemRegisterPair<true, 1, 2>(v2, v3, tables, 64, m);
        KemRegisterPair<true, 2, 3>(v0, v1, tables, 0, m);
        KemRegisterPair<true, 2, 3>(v2, v3, tables, 64, m);
        KemRegisterPair<true, 3, 4>(v0, v1, tables, 0, m);
        KemRegisterPair<true, 3, 4>(v2, v3, tables, 64, m);
        KemRegisterPair<true, 4, 5>(v0, v1, tables, 0, m);
        KemRegisterPair<true, 4, 5>(v2, v3, tables, 64, m);
        KemRegisterButterfly<true, 5>(v0, v1, tables, 0, m);
        KemRegisterButterfly<true, 5>(v2, v3, tables, 64, m);
        KemRegisterButterfly<true, 6>(v0, v2, tables, 0, m);
        KemRegisterButterfly<true, 6>(v1, v3, tables, 64, m);
    } else {
        KemRegisterButterfly<false, 0>(v0, v2, tables, 0, m);
        KemRegisterButterfly<false, 0>(v1, v3, tables, 64, m);
        KemRegisterButterfly<false, 1>(v0, v1, tables, 0, m);
        KemRegisterButterfly<false, 1>(v2, v3, tables, 64, m);
        KemRegisterPair<false, 2, 5>(v0, v1, tables, 0, m);
        KemRegisterPair<false, 2, 5>(v2, v3, tables, 64, m);
        KemRegisterPair<false, 3, 4>(v0, v1, tables, 0, m);
        KemRegisterPair<false, 3, 4>(v2, v3, tables, 64, m);
        KemRegisterPair<false, 4, 3>(v0, v1, tables, 0, m);
        KemRegisterPair<false, 4, 3>(v2, v3, tables, 64, m);
        KemRegisterPair<false, 5, 2>(v0, v1, tables, 0, m);
        KemRegisterPair<false, 5, 2>(v2, v3, tables, 64, m);
        KemRegisterPair<false, 6, 1>(v0, v1, tables, 0, m);
        KemRegisterPair<false, 6, 1>(v2, v3, tables, 64, m);
    }
    StoreAlign(values, v0, m);
    StoreAlign(values + 64, v1, m);
    StoreAlign(values + 128, v2, m);
    StoreAlign(values + 192, v3, m);
}
} // namespace ascend_pqc
#endif
