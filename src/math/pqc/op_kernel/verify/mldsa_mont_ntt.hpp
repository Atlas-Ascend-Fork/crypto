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
#include "../mldsa_mont_ntt.hpp"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace ascend_pqc {
__simd_vf__ inline void MlDsaMontRootsVF(__ubuf__ int32_t* dst, __ubuf__ int32_t* src)
{
    using namespace AscendC::Reg;
    MaskReg mask = CreateMask<int32_t>();
#pragma nounroll
    for (uint16_t off = 0; off < kMldsaRootValueCount; off += 64) {
        RegTensor<int32_t> a, b, c, t;
        LoadAlign(a, src + off);
        Duplicate(c, 8380417);
        ShiftRights(t, a, int16_t(31), mask);
        And(t, t, c, mask);
        Add(a, a, t, mask);
        Duplicate(b, 2365951);
        MlDsaMontMulReg(t, a, b, mask);
        StoreAlign(dst + off, t, mask);
    }
}
__simd_callee__ inline void DsaRegisterStages(
    AscendC::Reg::RegTensor<int32_t>& v0, AscendC::Reg::RegTensor<int32_t>& v1, AscendC::Reg::RegTensor<int32_t>& v2,
    AscendC::Reg::RegTensor<int32_t>& v3, __ubuf__ int32_t* roots, AscendC::Reg::MaskReg& m, bool inverse)
{
    using namespace AscendC::Reg;
    if (inverse) {
        DsaMontRegisterPair<true, 0, 0>(v0, v1, roots, 0, m);
        DsaMontRegisterPair<true, 0, 0>(v2, v3, roots, 64, m);
        DsaMontRegisterPair<true, 1, 1>(v0, v1, roots, 0, m);
        DsaMontRegisterPair<true, 1, 1>(v2, v3, roots, 64, m);
        DsaMontRegisterPair<true, 2, 2>(v0, v1, roots, 0, m);
        DsaMontRegisterPair<true, 2, 2>(v2, v3, roots, 64, m);
        DsaMontRegisterPair<true, 3, 3>(v0, v1, roots, 0, m);
        DsaMontRegisterPair<true, 3, 3>(v2, v3, roots, 64, m);
        DsaMontRegisterPair<true, 4, 4>(v0, v1, roots, 0, m);
        DsaMontRegisterPair<true, 4, 4>(v2, v3, roots, 64, m);
        DsaMontRegisterPair<true, 5, 5>(v0, v1, roots, 0, m);
        DsaMontRegisterPair<true, 5, 5>(v2, v3, roots, 64, m);
        DsaMontRegisterButterfly<true, 6>(v0, v1, roots, 0, m);
        DsaMontRegisterButterfly<true, 6>(v2, v3, roots, 64, m);
        DsaMontRegisterButterfly<true, 7>(v0, v2, roots, 0, m);
        DsaMontRegisterButterfly<true, 7>(v1, v3, roots, 64, m);
    } else {
        DsaMontRegisterButterfly<false, 0>(v0, v2, roots, 0, m);
        DsaMontRegisterButterfly<false, 0>(v1, v3, roots, 64, m);
        DsaMontRegisterButterfly<false, 1>(v0, v1, roots, 0, m);
        DsaMontRegisterButterfly<false, 1>(v2, v3, roots, 64, m);
        DsaMontRegisterPair<false, 2, 5>(v0, v1, roots, 0, m);
        DsaMontRegisterPair<false, 2, 5>(v2, v3, roots, 64, m);
        DsaMontRegisterPair<false, 3, 4>(v0, v1, roots, 0, m);
        DsaMontRegisterPair<false, 3, 4>(v2, v3, roots, 64, m);
        DsaMontRegisterPair<false, 4, 3>(v0, v1, roots, 0, m);
        DsaMontRegisterPair<false, 4, 3>(v2, v3, roots, 64, m);
        DsaMontRegisterPair<false, 5, 2>(v0, v1, roots, 0, m);
        DsaMontRegisterPair<false, 5, 2>(v2, v3, roots, 64, m);
        DsaMontRegisterPair<false, 6, 1>(v0, v1, roots, 0, m);
        DsaMontRegisterPair<false, 6, 1>(v2, v3, roots, 64, m);
        DsaMontRegisterPair<false, 7, 0>(v0, v1, roots, 0, m);
        DsaMontRegisterPair<false, 7, 0>(v2, v3, roots, 64, m);
    }
}
__simd_vf__ inline void MlDsaMontRegisterNttVF(__ubuf__ int32_t* values, __ubuf__ int32_t* roots, bool inverse)
{
    using namespace AscendC::Reg;
    MaskReg m = CreateMask<int32_t>();
    RegTensor<int32_t> v0, v1, v2, v3;
    DsaLoadRegisters(values, v0, v1, v2, v3);
    DsaRegisterStages(v0, v1, v2, v3, roots, m, inverse);
    DsaStoreCanonical(values, v0, v1, v2, v3, m);
}
} // namespace ascend_pqc
#endif
