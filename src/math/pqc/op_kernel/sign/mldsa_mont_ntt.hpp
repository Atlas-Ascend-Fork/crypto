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
template <bool Inverse, int Stage>
__simd_callee__ inline void DsaStockhamRootStage(__ubuf__ int32_t* dst, __ubuf__ int32_t* src)
{
    using namespace AscendC::Reg;
    MaskReg m = CreateMask<int32_t>();
    constexpr int offset =
        Inverse ?
            (Stage < 4 ? kMldsaInverseSmallRootOffset + Stage * 128 : kMldsaInverseWideRootOffset + (Stage - 4) * 128) :
            (Stage < 4 ? kMldsaForwardWideRootOffset + Stage * 128 : kMldsaForwardSmallRootOffset + (Stage - 4) * 128);
    constexpr int rotation = Inverse ? Stage : 7 - Stage;
#pragma unroll
    for (uint16_t chunk = 0; chunk < 128; chunk += 64) {
        RegTensor<uint32_t> lane, index, lo, hi, c;
        RegTensor<int32_t> a, b, t, q;
        Arange((RegTensor<int32_t>&)lane, int32_t(0));
        Adds(lane, lane, uint32_t(chunk), m);
        if constexpr (rotation == 0 || rotation == 7)
            index = lane;
        else {
            ShiftLefts(lo, lane, int16_t(rotation), m);
            Duplicate(c, 127U);
            And(lo, lo, c, m);
            ShiftRights(hi, lane, int16_t(7 - rotation), m);
            Or(index, lo, hi, m);
        }
        Gather(a, src + offset, index, m);
        Duplicate(q, 8380417);
        ShiftRights(t, a, int16_t(31), m);
        And(t, t, q, m);
        Add(a, a, t, m);
        Duplicate(b, 2365951);
        MlDsaMontMulReg(t, a, b, m);
        StoreAlign(dst + offset + chunk, t, m);
    }
}
__simd_vf__ inline void MlDsaMontRootsVF(__ubuf__ int32_t* dst, __ubuf__ int32_t* src)
{
    DsaStockhamRootStage<false, 0>(dst, src);
    DsaStockhamRootStage<false, 1>(dst, src);
    DsaStockhamRootStage<false, 2>(dst, src);
    DsaStockhamRootStage<false, 3>(dst, src);
    DsaStockhamRootStage<false, 4>(dst, src);
    DsaStockhamRootStage<false, 5>(dst, src);
    DsaStockhamRootStage<false, 6>(dst, src);
    DsaStockhamRootStage<false, 7>(dst, src);
    DsaStockhamRootStage<true, 0>(dst, src);
    DsaStockhamRootStage<true, 1>(dst, src);
    DsaStockhamRootStage<true, 2>(dst, src);
    DsaStockhamRootStage<true, 3>(dst, src);
    DsaStockhamRootStage<true, 4>(dst, src);
    DsaStockhamRootStage<true, 5>(dst, src);
    DsaStockhamRootStage<true, 6>(dst, src);
    DsaStockhamRootStage<true, 7>(dst, src);
}
template <bool Inverse, int Stage>
__simd_callee__ inline void DsaStockhamStage(
    AscendC::Reg::RegTensor<int32_t>& v0, AscendC::Reg::RegTensor<int32_t>& v1, AscendC::Reg::RegTensor<int32_t>& v2,
    AscendC::Reg::RegTensor<int32_t>& v3, __ubuf__ int32_t* roots, AscendC::Reg::MaskReg& m)
{
    using namespace AscendC::Reg;
    RegTensor<int32_t> a0, b0, a1, b1;
    if constexpr (Inverse) {
        DeInterleave(a0, b0, v0, v1);
        DeInterleave(a1, b1, v2, v3);
    } else {
        a0 = v0;
        b0 = v2;
        a1 = v1;
        b1 = v3;
    }
    DsaMontRegisterButterfly<Inverse, Stage>(a0, b0, roots, 0, m);
    DsaMontRegisterButterfly<Inverse, Stage>(a1, b1, roots, 64, m);
    if constexpr (Inverse) {
        v0 = a0;
        v1 = a1;
        v2 = b0;
        v3 = b1;
    } else {
        Interleave(v0, v1, a0, b0);
        Interleave(v2, v3, a1, b1);
    }
}
template <bool Inverse>
__simd_callee__ inline void DsaStockhamStages(
    AscendC::Reg::RegTensor<int32_t>& v0, AscendC::Reg::RegTensor<int32_t>& v1, AscendC::Reg::RegTensor<int32_t>& v2,
    AscendC::Reg::RegTensor<int32_t>& v3, __ubuf__ int32_t* roots, AscendC::Reg::MaskReg& m)
{
    using namespace AscendC::Reg;
    DsaStockhamStage<Inverse, 0>(v0, v1, v2, v3, roots, m);
    DsaStockhamStage<Inverse, 1>(v0, v1, v2, v3, roots, m);
    DsaStockhamStage<Inverse, 2>(v0, v1, v2, v3, roots, m);
    DsaStockhamStage<Inverse, 3>(v0, v1, v2, v3, roots, m);
    DsaStockhamStage<Inverse, 4>(v0, v1, v2, v3, roots, m);
    DsaStockhamStage<Inverse, 5>(v0, v1, v2, v3, roots, m);
    DsaStockhamStage<Inverse, 6>(v0, v1, v2, v3, roots, m);
    DsaStockhamStage<Inverse, 7>(v0, v1, v2, v3, roots, m);
}
__simd_vf__ inline void MlDsaMontRegisterNttVF(__ubuf__ int32_t* values, __ubuf__ int32_t* roots, bool inverse)
{
    using namespace AscendC::Reg;
    MaskReg m = CreateMask<int32_t>();
    RegTensor<int32_t> v0, v1, v2, v3;
    DsaLoadRegisters(values, v0, v1, v2, v3);
    if (inverse)
        DsaStockhamStages<true>(v0, v1, v2, v3, roots, m);
    else
        DsaStockhamStages<false>(v0, v1, v2, v3, roots, m);
    DsaStoreCanonical(values, v0, v1, v2, v3, m);
}
} // namespace ascend_pqc
#endif
