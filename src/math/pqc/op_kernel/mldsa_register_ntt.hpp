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
#include "mldsa_arithmetic_vf.hpp"
#include "mldsa_root_layout.hpp"
#include "register_butterfly_layout.hpp"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace ascend_pqc {
template <bool Inverse, int Stage>
__simd_callee__ inline void DsaRegisterButterfly(
    AscendC::Reg::RegTensor<int32_t>& a, AscendC::Reg::RegTensor<int32_t>& b, __ubuf__ int32_t* roots, int chunk,
    AscendC::Reg::MaskReg& m)
{
    using namespace AscendC::Reg;
    RegTensor<int32_t> r, t, u, c;
    DsaLoadRoots<Inverse, Stage>(r, roots, chunk);
    if constexpr (Inverse) {
        MlDsaSubReg(t, a, b, m);
        MlDsaAddReg(a, a, b, m);
        MlDsaMulWideReg(u, t, r, m);
        b = u;
        if constexpr (Stage == 7) {
            Duplicate(c, 8347681);
            MlDsaMulWideReg(a, a, c, m);
            MlDsaMulWideReg(b, b, c, m);
        }
    } else {
        if constexpr (Stage == 0) {
            DsaNormalizePair(a, b, m);
        }
        MlDsaMulWideReg(t, b, r, m);
        MlDsaSubReg(u, a, t, m);
        MlDsaAddReg(a, a, t, m);
        b = u;
    }
}
template <bool Inverse, int Stage, int Shift>
__simd_callee__ inline void DsaRegisterPair(
    AscendC::Reg::RegTensor<int32_t>& x, AscendC::Reg::RegTensor<int32_t>& y, __ubuf__ int32_t* roots, int chunk,
    AscendC::Reg::MaskReg& m)
{
    AscendC::Reg::RegTensor<int32_t> a, b;
    PqcPackButterfly<Shift>(a, b, x, y, m);
    DsaRegisterButterfly<Inverse, Stage>(a, b, roots, chunk, m);
    PqcUnpackButterfly<Shift>(x, y, a, b, m);
}
__simd_vf__ inline void MlDsaRegisterNttVF(__ubuf__ int32_t* values, __ubuf__ int32_t* roots, bool inverse)
{
    using namespace AscendC::Reg;
    MaskReg m = CreateMask<int32_t>();
    RegTensor<int32_t> v0, v1, v2, v3;
    LoadAlign(v0, values);
    LoadAlign(v1, values + 64);
    LoadAlign(v2, values + 128);
    LoadAlign(v3, values + 192);
    if (inverse) {
        DsaRegisterPair<true, 0, 0>(v0, v1, roots, 0, m);
        DsaRegisterPair<true, 0, 0>(v2, v3, roots, 64, m);
        DsaRegisterPair<true, 1, 1>(v0, v1, roots, 0, m);
        DsaRegisterPair<true, 1, 1>(v2, v3, roots, 64, m);
        DsaRegisterPair<true, 2, 2>(v0, v1, roots, 0, m);
        DsaRegisterPair<true, 2, 2>(v2, v3, roots, 64, m);
        DsaRegisterPair<true, 3, 3>(v0, v1, roots, 0, m);
        DsaRegisterPair<true, 3, 3>(v2, v3, roots, 64, m);
        DsaRegisterPair<true, 4, 4>(v0, v1, roots, 0, m);
        DsaRegisterPair<true, 4, 4>(v2, v3, roots, 64, m);
        DsaRegisterPair<true, 5, 5>(v0, v1, roots, 0, m);
        DsaRegisterPair<true, 5, 5>(v2, v3, roots, 64, m);
        DsaRegisterButterfly<true, 6>(v0, v1, roots, 0, m);
        DsaRegisterButterfly<true, 6>(v2, v3, roots, 64, m);
        DsaRegisterButterfly<true, 7>(v0, v2, roots, 0, m);
        DsaRegisterButterfly<true, 7>(v1, v3, roots, 64, m);
    } else {
        DsaRegisterButterfly<false, 0>(v0, v2, roots, 0, m);
        DsaRegisterButterfly<false, 0>(v1, v3, roots, 64, m);
        DsaRegisterButterfly<false, 1>(v0, v1, roots, 0, m);
        DsaRegisterButterfly<false, 1>(v2, v3, roots, 64, m);
        DsaRegisterPair<false, 2, 5>(v0, v1, roots, 0, m);
        DsaRegisterPair<false, 2, 5>(v2, v3, roots, 64, m);
        DsaRegisterPair<false, 3, 4>(v0, v1, roots, 0, m);
        DsaRegisterPair<false, 3, 4>(v2, v3, roots, 64, m);
        DsaRegisterPair<false, 4, 3>(v0, v1, roots, 0, m);
        DsaRegisterPair<false, 4, 3>(v2, v3, roots, 64, m);
        DsaRegisterPair<false, 5, 2>(v0, v1, roots, 0, m);
        DsaRegisterPair<false, 5, 2>(v2, v3, roots, 64, m);
        DsaRegisterPair<false, 6, 1>(v0, v1, roots, 0, m);
        DsaRegisterPair<false, 6, 1>(v2, v3, roots, 64, m);
        DsaRegisterPair<false, 7, 0>(v0, v1, roots, 0, m);
        DsaRegisterPair<false, 7, 0>(v2, v3, roots, 64, m);
    }
    StoreAlign(values, v0, m);
    StoreAlign(values + 64, v1, m);
    StoreAlign(values + 128, v2, m);
    StoreAlign(values + 192, v3, m);
}
} // namespace ascend_pqc
#endif
