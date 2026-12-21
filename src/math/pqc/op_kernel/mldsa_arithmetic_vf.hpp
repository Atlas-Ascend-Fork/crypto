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
#include "kernel_operator.h"
#include "butterfly_indices.hpp"
#include "../op_host/tiling.hpp"

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace ascend_pqc {
// q=2^23-8191. For p=a*b, h=p>>23, use the integer quotient
// Q=h+(h>>10)+(h>>20). For 0<=a,b<q, -q < p-Q*q < 4q:
// 8191/q-2^-10-2^-20 = -1041409/(q*2^20), whose product
// with h is in (-1,0]. The two discarded fractions and low23(p)/q
// contribute less than 3.001. Low-word subtraction therefore recovers the
// exact signed residual, despite the wrapping products. No floating point.
__simd_callee__ inline void MlDsaMulWideReg(
    AscendC::Reg::RegTensor<int32_t>& out, AscendC::Reg::RegTensor<int32_t>& a, AscendC::Reg::RegTensor<int32_t>& b,
    AscendC::Reg::MaskReg& mask)
{
    using namespace AscendC::Reg;
    RegTensor<int32_t> lo, hi, h, t, u, c;
    Mull(lo, hi, a, b, mask);
    ShiftRights((RegTensor<uint32_t>&)h, (RegTensor<uint32_t>&)lo, int16_t(23), mask);
    ShiftLefts(hi, hi, int16_t(9), mask);
    Or(h, h, hi, mask);
    ShiftRights(t, h, int16_t(10), mask);
    ShiftRights(u, h, int16_t(20), mask);
    Add(h, h, t, mask);
    Add(h, h, u, mask);
    Duplicate(c, 8380417);
    Mul(t, h, c, mask);
    Sub(out, lo, t, mask);
    // reduce32: the residual is below 4q, safely inside signed int32.
    Adds(t, out, int32_t(1 << 22), mask);
    ShiftRights(t, t, int16_t(23), mask);
    ShiftLefts(u, t, int16_t(23), mask);
    Duplicate(c, 8191);
    Mul(t, t, c, mask);
    Sub(u, u, t, mask);
    Sub(out, out, u, mask);
    ShiftRights(t, out, int16_t(31), mask);
    Duplicate(c, 8380417);
    And(t, t, c, mask);
    Add(out, out, t, mask);
}

__simd_callee__ inline void MlDsaAddReg(
    AscendC::Reg::RegTensor<int32_t>& out, AscendC::Reg::RegTensor<int32_t>& a, AscendC::Reg::RegTensor<int32_t>& b,
    AscendC::Reg::MaskReg& mask)
{
    using namespace AscendC::Reg;
    RegTensor<int32_t> t, c;
    Add(out, a, b, mask);
    Duplicate(c, 8380417);
    Sub(out, out, c, mask);
    ShiftRights(t, out, int16_t(31), mask);
    And(t, t, c, mask);
    Add(out, out, t, mask);
}
__simd_callee__ inline void MlDsaSubReg(
    AscendC::Reg::RegTensor<int32_t>& out, AscendC::Reg::RegTensor<int32_t>& a, AscendC::Reg::RegTensor<int32_t>& b,
    AscendC::Reg::MaskReg& mask)
{
    using namespace AscendC::Reg;
    RegTensor<int32_t> t, c;
    Sub(out, a, b, mask);
    ShiftRights(t, out, int16_t(31), mask);
    Duplicate(c, 8380417);
    And(t, t, c, mask);
    Add(out, out, t, mask);
}

// mode 0: pointwise product; 1/2: forward/inverse butterfly, all canonical.
__simd_vf__ inline void MlDsaMulAccVF(
    __ubuf__ int32_t* acc, __ubuf__ int32_t* left, __ubuf__ int32_t* right, bool first)
{
    using namespace AscendC::Reg;
    MaskReg m = CreateMask<int32_t>();
#pragma nounroll
    for (uint16_t off = 0; off < 256; off += 64) {
        RegTensor<int32_t> a, b, p, old;
        LoadAlign(a, left + off);
        LoadAlign(b, right + off);
        MlDsaMulWideReg(p, a, b, m);
        if (!first) {
            LoadAlign(old, acc + off);
            MlDsaAddReg(p, p, old, m);
        }
        StoreAlign(acc + off, p, m);
    }
}

__simd_vf__ inline void MlDsaArithmeticVF(
    __ubuf__ int32_t* out, __ubuf__ int32_t* left, __ubuf__ int32_t* right, __ubuf__ int32_t* roots, uint32_t count,
    uint32_t mode, int32_t scalar)
{
    using namespace AscendC::Reg;
    uint32_t remaining = count;
#pragma nounroll
    for (uint16_t offset = 0; offset < count; offset += 64) {
        MaskReg mask = UpdateMask<int32_t>(remaining);
        RegTensor<int32_t> a, b, r, t, u;
        LoadAlign(a, left + offset);
        if (mode == 3)
            Duplicate(b, scalar);
        else
            LoadAlign(b, right + offset);
        if (mode == 0 || mode == 3) {
            MlDsaMulWideReg(t, a, b, mask);
            StoreAlign(out + offset, t, mask);
        } else {
            LoadAlign(r, roots + offset);
            if (mode == 1) {
                MlDsaMulWideReg(t, b, r, mask);
                MlDsaSubReg(u, a, t, mask);
                MlDsaAddReg(a, a, t, mask);
            } else {
                MlDsaSubReg(t, a, b, mask);
                MlDsaAddReg(a, a, b, mask);
                MlDsaMulWideReg(u, t, r, mask);
            }
            StoreAlign(left + offset, a, mask);
            StoreAlign(right + offset, u, mask);
        }
    }
}

// Exact Montgomery product for canonical operands. m is the signed low word
// of a*b*q^-1; low(a*b)==low(m*q), so high-word subtraction has no borrow.
__simd_callee__ inline void DsaLazyMontMul(
    AscendC::Reg::RegTensor<int32_t>& out, AscendC::Reg::RegTensor<int32_t>& a, AscendC::Reg::RegTensor<int32_t>& b,
    AscendC::Reg::MaskReg& mask)
{
    using namespace AscendC::Reg;
    RegTensor<int32_t> lo, hi, c, t, unused, mhi;
    Mull(lo, hi, a, b, mask);
    Duplicate(c, 58728449);
    Mul(t, lo, c, mask);
    Duplicate(c, 8380417);
    Mull(unused, mhi, t, c, mask);
    Sub(out, hi, mhi, mask);
}
__simd_callee__ inline void MlDsaMontMulReg(
    AscendC::Reg::RegTensor<int32_t>& out, AscendC::Reg::RegTensor<int32_t>& a, AscendC::Reg::RegTensor<int32_t>& b,
    AscendC::Reg::MaskReg& mask)
{
    using namespace AscendC::Reg;
    DsaLazyMontMul(out, a, b, mask);
    RegTensor<int32_t> t, c;
    Duplicate(c, 8380417);
    ShiftRights(t, out, int16_t(31), mask);
    And(t, t, c, mask);
    Add(out, out, t, mask);
}
template <bool Montgomery>
__simd_callee__ inline void DsaStageMultiply(
    AscendC::Reg::RegTensor<int32_t>& out, AscendC::Reg::RegTensor<int32_t>& a, AscendC::Reg::RegTensor<int32_t>& b,
    AscendC::Reg::MaskReg& mask)
{
    if constexpr (Montgomery)
        MlDsaMontMulReg(out, a, b, mask);
    else
        MlDsaMulWideReg(out, a, b, mask);
}
__simd_callee__ inline void DsaLazyCanonical(AscendC::Reg::RegTensor<int32_t>& a, AscendC::Reg::MaskReg& m)
{
    using namespace AscendC::Reg;
    RegTensor<int32_t> t, u, c;
    Adds(t, a, int32_t(1 << 22), m);
    ShiftRights(t, t, int16_t(23), m);
    ShiftLefts(u, t, int16_t(23), m);
    Duplicate(c, 8191);
    Mul(t, t, c, m);
    Sub(u, u, t, m);
    Sub(a, a, u, m);
    ShiftRights(t, a, int16_t(31), m);
    Duplicate(c, 8380417);
    And(t, t, c, m);
    Add(a, a, t, m);
}
__simd_callee__ inline void DsaNormalizePair(
    AscendC::Reg::RegTensor<int32_t>& a, AscendC::Reg::RegTensor<int32_t>& b, AscendC::Reg::MaskReg& mask)
{
    using namespace AscendC::Reg;
    RegTensor<int32_t> t, c;
    ShiftRights(t, a, int16_t(31), mask);
    Duplicate(c, 8380417);
    And(t, t, c, mask);
    Add(a, a, t, mask);
    ShiftRights(t, b, int16_t(31), mask);
    And(t, t, c, mask);
    Add(b, b, t, mask);
}
// Fuse all butterflies of one layer in a VF. Indices are element offsets, not byte
// offsets used by the level-2 Gather API. Pairs in each stage are disjoint.
template <bool Montgomery = false>
__simd_vf__ inline void MlDsaNttStageVF(__ubuf__ int32_t* values, __ubuf__ int32_t* roots, uint16_t stage, bool inverse)
{
    using namespace AscendC::Reg;
    MaskReg mask = CreateMask<int32_t>();
    {
        const uint16_t shift = inverse ? stage : 7 - stage;
        const uint32_t rootOffset = inverse ? (stage < 4 ? kMldsaInverseSmallRootOffset + stage * 128 :
                                                           kMldsaInverseWideRootOffset + (stage - 4) * 128) :
                                              (stage < 4 ? kMldsaForwardWideRootOffset + stage * 128 :
                                                           kMldsaForwardSmallRootOffset + (stage - 4) * 128);
#pragma nounroll
        for (uint16_t chunk = 0; chunk < 128; chunk += 64) {
            RegTensor<int32_t> a, b, r, t, u, c;
            RegTensor<uint32_t> index, other;
            ButterflyIndices(index, other, shift, chunk, mask);
            Gather(a, values, index, mask);
            Gather(b, values, other, mask);
            LoadAlign(r, roots + rootOffset + chunk);
            if (!inverse) {
                DsaNormalizePair(a, b, mask);
                DsaStageMultiply<Montgomery>(t, b, r, mask);
                MlDsaSubReg(u, a, t, mask);
                MlDsaAddReg(a, a, t, mask);
            } else {
                MlDsaSubReg(t, a, b, mask);
                MlDsaAddReg(a, a, b, mask);
                DsaStageMultiply<Montgomery>(u, t, r, mask);
                if (stage == 7) {
                    Duplicate(c, Montgomery ? 16382 : 8347681);
                    DsaStageMultiply<Montgomery>(a, a, c, mask);
                    DsaStageMultiply<Montgomery>(u, u, c, mask);
                }
            }
            Scatter(values, a, index, mask);
            Scatter(values, u, other, mask);
        }
        AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
    }
}
__aicore__ inline void MlDsaNttWideVF(__ubuf__ int32_t* values, __ubuf__ int32_t* roots, bool inverse)
{
    for (uint16_t stage = 0; stage < 8; ++stage) {
        MlDsaNttStageVF<>(values, roots, stage, inverse);
        AscendC::PipeBarrier<PIPE_V>();
    }
}
} // namespace ascend_pqc
#endif
