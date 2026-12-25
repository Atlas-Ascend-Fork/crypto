/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TURBOFHE_NPU_EXECUTION_FAST_PATHS
#if __has_include("layered_options.h")
#include "layered_options.h"
#else
#define TURBOFHE_NPU_EXECUTION_FAST_PATHS 1
#endif
#endif
#pragma once
#define ASCENDC_CUBE_ONLY
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

namespace {

#if defined(__DAV_C310__)
constexpr auto kBatMatmulConfig = GetNormalConfig(true);
#elif TURBOFHE_NPU_EXECUTION_FAST_PATHS
constexpr auto kBatMatmulConfig = GetMDLConfig(true);
#else
constexpr auto kBatMatmulConfig = GetNormalConfig(true);
#endif
constexpr auto kLimbMatmulConfig = GetNormalConfig(true);

__aicore__ inline uint32_t ceil_div_u32(uint32_t value, uint32_t divisor)
{
    if (divisor == 0U) {
        return 0U;
    }
    return (value + divisor - 1U) / divisor;
}

__aicore__ inline void copy_cube_tiling(TCubeTiling* tiling, GM_ADDR tiling_gm)
{
    uint32_t* dst = reinterpret_cast<uint32_t*>(tiling);
    auto src = reinterpret_cast<__gm__ uint32_t*>(tiling_gm);
    for (uint32_t i = 0; i < sizeof(TCubeTiling) / sizeof(uint32_t); ++i) {
        dst[i] = src[i];
    }
}

__aicore__ inline void calculate_offsets(
    const TCubeTiling& tiling, uint32_t tf_block_index, uint32_t& offset_a, uint32_t& offset_b, uint32_t& offset_c,
    uint32_t& tail_m, uint32_t& tail_n)
{
    const uint32_t m_blocks = ceil_div_u32(tiling.M, tiling.singleCoreM);
    if (m_blocks == 0U) {
        offset_a = 0U;
        offset_b = 0U;
        offset_c = 0U;
        tail_m = 0U;
        tail_n = 0U;
        return;
    }
    const uint32_t m_block = tf_block_index % m_blocks;
    const uint32_t n_block = tf_block_index / m_blocks;
    const uint32_t n_start = n_block * tiling.singleCoreN;
    offset_a = m_block * tiling.singleCoreM;
    offset_b = (n_start / 32U) * (32U * tiling.Kb) + (n_start % 32U);
    offset_c = m_block * tiling.N * tiling.singleCoreM + n_start;
    tail_m = tiling.M - m_block * tiling.singleCoreM;
    tail_m = tail_m < tiling.singleCoreM ? tail_m : tiling.singleCoreM;
    tail_n = tiling.N - n_start;
    tail_n = tail_n < tiling.singleCoreN ? tail_n : tiling.singleCoreN;
}

template <class MatmulObj>
__aicore__ inline void run_cube_tile(
    MatmulObj& mm, const TCubeTiling& tiling, AscendC::GlobalTensor<int8_t>& a_gm, AscendC::GlobalTensor<int8_t>& b_gm,
    AscendC::GlobalTensor<int32_t>& c_gm, uint64_t limb, uint32_t core_idx, uint64_t c_base, bool add_oc)
{
    uint32_t oa = 0U, ob = 0U, oc = 0U, tm = 0U, tn = 0U;
    calculate_offsets(tiling, core_idx, oa, ob, oc, tm, tn);
    mm.SetTensorA(a_gm[limb * uint64_t(tiling.M) * tiling.Ka + oa], true);
    mm.SetTensorB(b_gm[limb * uint64_t(tiling.Kb) * tiling.N + ob], false);
    mm.SetTail(tm, tn);
    mm.template IterateAll<true>(c_gm[add_oc ? (c_base + oc) : c_base], 0, false, true);
}

template <const auto& Config, bool LimbGrid>
__aicore__ inline void run_pure_cube_matmul(GM_ADDR a, GM_ADDR b, GM_ADDR c, uint64_t batch, GM_ADDR tiling_gm)
{
    AscendC::TPipe pipe;
    TCubeTiling tiling;
    copy_cube_tiling(&tiling, tiling_gm);
    if (tiling.usedCoreNum == 0U) {
        return;
    }
    const uint64_t limit = LimbGrid ? batch * tiling.usedCoreNum : tiling.usedCoreNum;
    if (AscendC::GetBlockIdx() >= limit) {
        return;
    }
    const uint32_t stride_a = tiling.M * tiling.Ka;
    const uint32_t stride_b = tiling.Kb * tiling.N;
    const uint32_t stride_c = tiling.M * tiling.N;
    AscendC::GlobalTensor<int8_t> a_gm, b_gm;
    AscendC::GlobalTensor<int32_t> c_gm;
    a_gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(a), static_cast<uint64_t>(stride_a) * batch);
    b_gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(b), static_cast<uint64_t>(stride_b) * batch);
    c_gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(c), static_cast<uint64_t>(stride_c) * batch);
    using AType = matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, int8_t, true>;
    using BType = matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::NZ, int8_t>;
    using CType = matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, int32_t>;
    matmul::Matmul<AType, BType, CType, CType, Config> mm;
    REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), mm, &tiling);
    mm.SetOrgShape(tiling.M, tiling.N, tiling.Ka, tiling.Kb);
    if constexpr (LimbGrid) {
        for (uint64_t task = AscendC::GetBlockIdx(); task < limit; task += AscendC::GetBlockNum()) {
            const uint64_t limb = task / tiling.usedCoreNum;
            run_cube_tile(mm, tiling, a_gm, b_gm, c_gm, limb, task % tiling.usedCoreNum, limb * stride_c, true);
        }
    } else {
        for (uint64_t limb = 0; limb < batch; ++limb) {
            run_cube_tile(mm, tiling, a_gm, b_gm, c_gm, limb, AscendC::GetBlockIdx(), limb * stride_c, true);
        }
    }
    mm.End();
}

} // namespace
