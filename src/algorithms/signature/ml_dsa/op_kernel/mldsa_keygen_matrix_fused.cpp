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
 * ML-DSA KeyGen fused matrix kernel: merges sampling and matrix steps to reduce KeyGen batch launches.
 */
#include "mldsa_matrix_sampling_vf.hpp"
#include "mldsa_ascend950_batch_keccak_permutation.hpp"
#include "mldsa_ascend950_batch_mod_arith_vf.hpp"
#include "mldsa_ascend950_batch_matrix_row_dot_vf.hpp"


/** KeyGen 融合矩阵：采样一组 A 多项式。 */
__aicore__ inline void MldsaKeygenSampleGroup(
    GM_ADDR keys, uint32_t start, uint32_t active, uint32_t perRequest, uint32_t l, AscendC::LocalTensor<uint32_t> state,
    AscendC::LocalTensor<uint32_t> temp, AscendC::LocalTensor<uint32_t> rc, AscendC::LocalTensor<uint32_t> seed,
    AscendC::LocalTensor<uint32_t> poly, AscendC::LocalTensor<uint32_t> cursors)
{
    using namespace ascend_pqc;
    if (perRequest == 0U)
        return;
    AscendC::Duplicate(state, 0U, 3200);
    AscendC::PipeBarrier<PIPE_ALL>();
    const uint32_t firstRequest = start / perRequest;
    const uint32_t requestCount = (start % perRequest + active + perRequest - 1) / perRequest;
#pragma nounroll
    for (uint32_t r = 0; r < requestCount; ++r) {
        AscendC::GlobalTensor<uint32_t> rho;
        rho.SetGlobalBuffer((__gm__ uint32_t*)(keys + uint64_t(firstRequest + r) * kMldsaKeygenWorkspaceBytes));
        AscendC::DataCopy(seed[r * 8], rho, 8);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    asc_vf_call<PqcMatrixSeedInit>(
        (__ubuf__ uint32_t*)state.GetPhyAddr(), (__ubuf__ uint32_t*)seed.GetPhyAddr(), start % perRequest, perRequest, l,
        active, false);
    AscendC::PipeBarrier<PIPE_ALL>();
    uint32_t remaining = active, sampledBlocks = 0;
    AscendC::Duplicate(cursors, 0U, 64);
    while (remaining) {
        AscendC::PipeBarrier<PIPE_ALL>();
        PqcBatchPermutation(
            reinterpret_cast<__ubuf__ uint32_t*>(state.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint32_t*>(temp.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint32_t*>(rc.GetPhyAddr()));
        AscendC::PipeBarrier<PIPE_V>();
        asc_vf_call<MatrixSampleVector>(
            reinterpret_cast<__ubuf__ uint32_t*>(state.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint32_t*>(poly.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint32_t*>(cursors.GetPhyAddr()), active);
        AscendC::PipeBarrier<PIPE_ALL>();
        const uint32_t checked = active & (0U - uint32_t(++sampledBlocks >= 5));
        remaining = active - checked;
#pragma nounroll
        for (uint32_t s = 0; s < checked; ++s)
            if (cursors.GetValue(s) < 256)
                ++remaining;
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

/** KeyGen 融合：装入本组 S1 并准备 Montgomery 预计算。 */
__aicore__ inline void MldsaKeygenLoadS1(
    GM_ADDR workspace, uint32_t start, uint32_t active, uint32_t perRequest, uint32_t l,
    AscendC::LocalTensor<int32_t> candidate, AscendC::LocalTensor<uint32_t> precon)
{
    using namespace ascend_pqc;
    if (perRequest == 0U)
        return;
    const uint32_t firstRequest = start / perRequest;
    const uint32_t requestCount = (start % perRequest + active + perRequest - 1) / perRequest;
#pragma nounroll
    for (uint32_t r = 0; r < requestCount; ++r) {
        AscendC::GlobalTensor<int32_t> s1;
        s1.SetGlobalBuffer(
            (__gm__ int32_t*)(workspace + uint64_t(firstRequest + r) * kMldsaKeygenWorkspaceBytes + kMldsaKeygenS1Offset));
        AscendC::DataCopy(candidate[r * l * 256], s1, l * 256);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    asc_vf_call<MldsaPreparePreconVF>(
        (__ubuf__ uint32_t*)precon.GetPhyAddr(), (__ubuf__ uint32_t*)candidate.GetPhyAddr(), requestCount * l * 256);
    AscendC::PipeBarrier<PIPE_ALL>();
}

/** KeyGen 融合：紧凑行点积并写回。 */
__aicore__ inline void MldsaKeygenCompactRows(
    GM_ADDR workspace, uint32_t start, uint32_t active, uint32_t perRequest, uint32_t l, bool directRows,
    AscendC::LocalTensor<int32_t> poly, AscendC::LocalTensor<int32_t> transpose, AscendC::LocalTensor<int32_t> candidate,
    AscendC::LocalTensor<uint32_t> precon)
{
    using namespace ascend_pqc;
    if (perRequest == 0U || l == 0U)
        return;
    const uint32_t polyStride = directRows ? 264 : 256;
    auto data = directRows ? poly : transpose;
    for (uint32_t s = 0; s < active; ++s) {
        const uint32_t request = (start + s) / perRequest, task = (start + s) % perRequest;
        const uint32_t col = task % l;
        if (col != 0)
            continue;
        auto secret = candidate[((request - start / perRequest) * l) * 256];
        asc_vf_call<MldsaMatrixRowDotVF>(
            (__ubuf__ int32_t*)data[s * polyStride].GetPhyAddr(), (__ubuf__ int32_t*)secret.GetPhyAddr(),
            (__ubuf__ uint32_t*)precon[((request - start / perRequest) * l) * 256].GetPhyAddr(), l, polyStride);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::GlobalTensor<int32_t> out;
        out.SetGlobalBuffer(
            (__gm__ int32_t*)(workspace + uint64_t(request) * kMldsaKeygenWorkspaceBytes + kMldsaKeygenMatrixOffset) +
            task * 256);
        AscendC::DataCopy(out, data[s * polyStride], 256);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

/** KeyGen 融合：非紧凑路径，A 与 S1 在 UB 内相乘后写回。 */
__aicore__ inline void MldsaKeygenPlainRows(
    GM_ADDR workspace, uint32_t start, uint32_t active, uint32_t perRequest, uint32_t l,
    AscendC::LocalTensor<int32_t> transpose, AscendC::LocalTensor<int32_t> candidate)
{
    using namespace ascend_pqc;
    if (perRequest == 0U || l == 0U)
        return;
    for (uint32_t s = 0; s < active; ++s) {
        const uint32_t request = (start + s) / perRequest, task = (start + s) % perRequest;
        AscendC::GlobalTensor<int32_t> s1;
        s1.SetGlobalBuffer(
            (__gm__ int32_t*)(workspace + uint64_t(request) * kMldsaKeygenWorkspaceBytes + kMldsaKeygenS1Offset) +
            (task % l) * 256);
        AscendC::DataCopy(candidate, s1, 256);
        AscendC::PipeBarrier<PIPE_ALL>();
        auto poly = transpose[s * 256];
        asc_vf_call<MlDsaArithmeticVF>(
            (__ubuf__ int32_t*)poly.GetPhyAddr(), (__ubuf__ int32_t*)poly.GetPhyAddr(),
            (__ubuf__ int32_t*)candidate.GetPhyAddr(), (__ubuf__ int32_t*)candidate.GetPhyAddr(), 256, 0, 0);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::GlobalTensor<int32_t> out;
        out.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t*>(
                workspace + uint64_t(request) * kMldsaKeygenWorkspaceBytes + kMldsaKeygenMatrixOffset) +
                task * 256,
            256);
        AscendC::DataCopy(out, transpose[s * 256], 256);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

/** 写入 24 个 Keccak 轮常数。 */
__aicore__ inline void MldsaKeygenFillRoundConstants(AscendC::LocalTensor<uint32_t> rc)
{
#pragma nounroll
    for (uint32_t r = 0; r < 24; ++r) {
        rc.SetValue(2 * r, uint32_t(ascend_pqc::sha3::RoundConstants[r]));
        rc.SetValue(2 * r + 1, uint32_t(ascend_pqc::sha3::RoundConstants[r] >> 32));
    }
}

/** 处理 KeyGen 融合矩阵的一组任务。 */
template <bool CompactRows, bool DirectRows>
__aicore__ inline void MldsaKeygenProcessGroup(
    GM_ADDR keys, GM_ADDR workspace, PqcMldsaFlowTiling t, uint32_t start, uint32_t active, uint32_t perRequest,
    AscendC::LocalTensor<uint32_t> state, AscendC::LocalTensor<uint32_t> temp, AscendC::LocalTensor<uint32_t> rc,
    AscendC::TBuf<AscendC::TPosition::VECCALC>& seedBuf, AscendC::TBuf<AscendC::TPosition::VECCALC>& polyBuf,
    AscendC::TBuf<AscendC::TPosition::VECCALC>& candidateBuf, AscendC::TBuf<AscendC::TPosition::VECCALC>& cursorBuf,
    AscendC::TBuf<AscendC::TPosition::VECCALC>& transposeBuf, AscendC::TBuf<AscendC::TPosition::VECCALC>& preconBuf)
{
    using namespace ascend_pqc;
    MldsaKeygenSampleGroup(
        keys, start, active, perRequest, t.l, state, temp, rc, seedBuf.Get<uint32_t>(), polyBuf.Get<uint32_t>(),
        cursorBuf.Get<uint32_t>());
    if constexpr (!DirectRows) {
        asc_vf_call<MatrixTranspose>(
            reinterpret_cast<__ubuf__ uint32_t*>(polyBuf.Get<uint32_t>().GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint32_t*>(transposeBuf.Get<uint32_t>().GetPhyAddr()), active);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    if constexpr (CompactRows) {
        MldsaKeygenLoadS1(
            workspace, start, active, perRequest, t.l, candidateBuf.Get<int32_t>(), preconBuf.Get<uint32_t>());
        MldsaKeygenCompactRows(
            workspace, start, active, perRequest, t.l, DirectRows, polyBuf.Get<int32_t>(), transposeBuf.Get<int32_t>(),
            candidateBuf.Get<int32_t>(), preconBuf.Get<uint32_t>());
    } else {
        MldsaKeygenPlainRows(
            workspace, start, active, perRequest, t.l, transposeBuf.Get<int32_t>(), candidateBuf.Get<int32_t>());
    }
}

/** 擦除融合路径上的秘密缓冲。 */
template <bool CompactRows, bool DirectRows>
__aicore__ inline void MldsaKeygenEraseFused(
    AscendC::TBuf<AscendC::TPosition::VECCALC>& polyBuf, AscendC::TBuf<AscendC::TPosition::VECCALC>& candidateBuf,
    AscendC::TBuf<AscendC::TPosition::VECCALC>& preconBuf, AscendC::TBuf<AscendC::TPosition::VECCALC>& transposeBuf,
    uint32_t width)
{
    using namespace ascend_pqc;
    AscendC::Duplicate(polyBuf.Get<uint32_t>(), 0U, kMatrixPolyWords);
    AscendC::Duplicate(candidateBuf.Get<uint32_t>(), 0U, CompactRows ? 4096 : 256);
    AscendC::Duplicate(preconBuf.Get<uint32_t>(), 0U, CompactRows ? 4096 : 8);
    AscendC::Duplicate(transposeBuf.Get<uint32_t>(), 0U, DirectRows ? 8 : width * 256);
    AscendC::PipeBarrier<PIPE_ALL>();
}

template <bool CompactRows>
__aicore__ inline void MldsaKeygenMatrixFusedImpl(GM_ADDR keys, GM_ADDR workspace, PqcMldsaFlowTiling t)
{
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    using namespace ascend_pqc;
    constexpr bool directRows = CompactRows && 1;
    const uint32_t width = CompactRows ? (t.profile / t.l ? t.profile / t.l : 1) * t.l : t.profile,
                   perRequest = t.k * t.l;
    const uint32_t tasks = t.coreCount * perRequest, groups = (tasks + width - 1) / width;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> stateBuf, tempBuf, rcBuf, seedBuf, polyBuf, candidateBuf, cursorBuf,
        transposeBuf, preconBuf;
    pipe.InitBuffer(stateBuf, 12800);
    pipe.InitBuffer(tempBuf, 3840 * 4);
    pipe.InitBuffer(rcBuf, 512);
    pipe.InitBuffer(seedBuf, 1 ? 160 : 32);
    pipe.InitBuffer(polyBuf, kMatrixPolyWords * 4);
    pipe.InitBuffer(candidateBuf, CompactRows ? 16384 : 1024);
    pipe.InitBuffer(preconBuf, CompactRows ? 16384 : 32);
    pipe.InitBuffer(cursorBuf, 256);
    pipe.InitBuffer(transposeBuf, directRows ? 32 : width * 1024);
    auto state = stateBuf.Get<uint32_t>(), temp = tempBuf.Get<uint32_t>(), rc = rcBuf.Get<uint32_t>();
    MldsaKeygenFillRoundConstants(rc);
#pragma nounroll
    for (uint32_t group = AscendC::GetBlockIdx(); group < groups; group += t.startAttempt) {
        const uint32_t start = group * width, active = tasks - start < width ? tasks - start : width;
        MldsaKeygenProcessGroup<CompactRows, directRows>(
            keys, workspace, t, start, active, perRequest, state, temp, rc, seedBuf, polyBuf, candidateBuf, cursorBuf,
            transposeBuf, preconBuf);
    }
    MldsaKeygenEraseFused<CompactRows, directRows>(polyBuf, candidateBuf, preconBuf, transposeBuf, width);
#endif
}

// Device entry: mldsa_keygen_matrix_batch_fused; core mapping and parameters are in the file header and tiling.
// tiling.
/** 由 KeyGen tiling 填融合矩阵调度参数。 */
__aicore__ inline PqcMldsaFlowTiling MldsaKeygenFlowFromShape(PqcMldsaKeygenTiling shape)
{
    PqcMldsaFlowTiling t{};
    t.operation = 7;
    t.coreCount = shape.batch;
    t.profile = shape.shakeStates;
    t.startAttempt = shape.coreCount;
    t.k = shape.k;
    t.l = shape.l;
    t.maxAttempts = 3;
    return t;
}

extern "C" __global__ __aicore__ void mldsa_keygen_matrix_batch_fused(GM_ADDR workspace, PqcMldsaKeygenTiling shape)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    MldsaKeygenMatrixFusedImpl<false>(workspace, workspace, MldsaKeygenFlowFromShape(shape));
}

// Device entry: mldsa_keygen_matrix_batch_rows; core mapping and parameters are in the file header and tiling.
extern "C" __global__ __aicore__ void mldsa_keygen_matrix_batch_rows(GM_ADDR workspace, PqcMldsaKeygenTiling shape)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    MldsaKeygenMatrixFusedImpl<true>(workspace, workspace, MldsaKeygenFlowFromShape(shape));
}
