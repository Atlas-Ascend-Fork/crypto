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
 * ML-DSA fused multiply-add of a sparse challenge with a polynomial.
 *
 * Used on the Sign response / Verify reconstruction paths for sparse products
 * such as cp*s / cp*t.
 */
#pragma once
#include "mldsa_ascend950_batch_norm_vf.hpp"
#include "mldsa_sparse_window_vf.hpp"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace ascend_pqc {
// Complete one polynomial before checking its public acceptance bound.
// Small and t0 products stay within tau*4096, hence signed int32 is exact.
/** 融合稀疏乘：初始化 [-s,s,s,-s] 窗口。顺序与 window VF
 * 相同，但本函数随后立刻做乘加。 */
__simd_callee__ inline void DsaSparseFillWindow(
    __ubuf__ int32_t* window, __ubuf__ int32_t* secret, AscendC::Reg::MaskReg& m)
{
    using namespace AscendC::Reg;
#pragma nounroll
    for (uint16_t off = 0; off < 256; off += 64) {
        RegTensor<int32_t> a, n, z;
        LoadAlign(a, secret + off);
        Duplicate(z, 0);
        Sub(n, z, a, m);
        StoreAlign(window + 768 + off, n, m);
        StoreAlign(window + off, n, m);
        StoreAlign(window + 256 + off, a, m);
        StoreAlign(window + 512 + off, a, m);
    }
}

/** 融合稀疏乘：按 tau 个公开下标累加四个 quarter。 */
__simd_callee__ inline void DsaSparseAccumulateWindow(
    AscendC::Reg::RegTensor<int32_t>& s0, AscendC::Reg::RegTensor<int32_t>& s1, AscendC::Reg::RegTensor<int32_t>& s2,
    AscendC::Reg::RegTensor<int32_t>& s3, __ubuf__ int32_t* window, __ubuf__ uint32_t* sparse, uint32_t tau,
    AscendC::Reg::MaskReg& m)
{
    using namespace AscendC::Reg;
    RegTensor<uint32_t> positions, starts, c, index, lane, base;
    RegTensor<int32_t> signs, negative, v;
    LoadAlign(positions, sparse);
    LoadAlign(signs, (__ubuf__ int32_t*)sparse + 64);
    Duplicate(c, 256U);
    Sub(starts, c, positions, m);
    ShiftRights(negative, signs, int16_t(31), m);
    Duplicate(c, 512U);
    And(c, c, (RegTensor<uint32_t>&)negative, m);
    Add(starts, starts, c, m);
    Arange((RegTensor<int32_t>&)lane, int32_t(0));
    MlDsaSparseWindowAccumulate(s0, s1, s2, s3, window, starts, lane, tau, m);
}

/** 融合稀疏乘：更新一个 quarter 并累计最大绝对值。 */
__simd_callee__ inline void DsaSparseApplyQuarter(
    __ubuf__ int32_t* accumulator, uint16_t quarter, AscendC::Reg::RegTensor<int32_t>& b,
    AscendC::Reg::RegTensor<int32_t>& largest, uint32_t mode, AscendC::Reg::MaskReg& m)
{
    using namespace AscendC::Reg;
    RegTensor<int32_t> a, magnitude;
    LoadAlign(a, accumulator + quarter * 64);
    MlDsaCenterReg(b, m);
    if (mode == 1)
        Sub(a, a, b, m);
    else
        Add(a, a, b, m);
    MlDsaCenterReg(a, m);
    if (mode == 2)
        Abs(magnitude, b, m);
    else
        Abs(magnitude, a, m);
    Max(largest, largest, magnitude, m);
    StoreAlign(accumulator + quarter * 64, a, m);
}

__simd_vf__ inline void DsaSparseResponseVF(
    __ubuf__ int32_t* accumulator, __ubuf__ int32_t* secret, __ubuf__ uint32_t* sparse, __ubuf__ int32_t* window,
    __ubuf__ int32_t* maximum, uint32_t tau, uint32_t mode)
{
    using namespace AscendC::Reg;
    MaskReg m = CreateMask<int32_t>();
    DsaSparseFillWindow(window, secret, m);
    AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
    RegTensor<int32_t> s0, s1, s2, s3, largest;
    DsaSparseAccumulateWindow(s0, s1, s2, s3, window, sparse, tau, m);
    Duplicate(largest, 0);
    DsaSparseApplyQuarter(accumulator, 0, s0, largest, mode, m);
    DsaSparseApplyQuarter(accumulator, 1, s1, largest, mode, m);
    DsaSparseApplyQuarter(accumulator, 2, s2, largest, mode, m);
    DsaSparseApplyQuarter(accumulator, 3, s3, largest, mode, m);
    Reduce<ReduceType::MAX>(largest, largest, m);
    StoreAlign(maximum, largest, m);
}
} // namespace ascend_pqc
#endif
