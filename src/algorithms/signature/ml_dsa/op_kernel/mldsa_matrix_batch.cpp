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
 * ML-DSA batch matrix-expand kernel (ExpandA).
 *
 * tiling: profile=SIMD width; coreCount=request count; startAttempt=physical AIV count;
 *         low bits of maxAttempts control unpack/transpose; operation selects KeyGen/Sign/Verify.
 * The host may launch this before independent_batch to place the matrix in workspace.
 */
#include "mldsa_ascend950_batch_math_constants.hpp"
#include "mldsa_matrix_sampling_vf.hpp"
#include "mldsa_ascend950_batch_keccak_permutation.hpp"

/** 矩阵批处理：装入本组 rho 并初始化 SHAKE 状态。 */
__aicore__ inline void MldsaMatrixLoadSeeds(
    GM_ADDR keys, uint32_t start, uint32_t active, uint32_t perRequest, uint32_t keyStride, uint32_t l,
    AscendC::LocalTensor<uint32_t> state, AscendC::LocalTensor<uint32_t> seed)
{
    if (perRequest == 0U)
        return;
    AscendC::Duplicate(state, 0U, 3200);
    AscendC::PipeBarrier<PIPE_ALL>();
    const uint32_t firstRequest = start / perRequest;
    const uint32_t requestCount = (start % perRequest + active + perRequest - 1) / perRequest;
#pragma nounroll
    for (uint32_t r = 0; r < requestCount; ++r) {
        AscendC::GlobalTensor<uint32_t> rho;
        rho.SetGlobalBuffer((__gm__ uint32_t*)(keys + uint64_t(firstRequest + r) * keyStride));
        AscendC::DataCopy(seed[r * 8], rho, 8);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    using namespace ascend_pqc;
    asc_vf_call<PqcMatrixSeedInit>(
        (__ubuf__ uint32_t*)state.GetPhyAddr(), (__ubuf__ uint32_t*)seed.GetPhyAddr(), start % perRequest, perRequest, l,
        active, false);
    AscendC::PipeBarrier<PIPE_ALL>();
}

/** 矩阵批处理：拒绝采样直到本组多项式填满。 */
__aicore__ inline void MldsaMatrixSampleGroup(
    bool unpack, uint32_t active, AscendC::LocalTensor<uint32_t> state, AscendC::LocalTensor<uint32_t> temp,
    AscendC::LocalTensor<uint32_t> rc, AscendC::LocalTensor<uint32_t> poly, AscendC::LocalTensor<uint32_t> candidates,
    AscendC::LocalTensor<uint32_t> cursors)
{
    using namespace ascend_pqc;
    uint32_t counts[64] = {};
    uint32_t remaining = active;
    AscendC::Duplicate(cursors, 0U, 64);
    while (remaining) {
        AscendC::PipeBarrier<PIPE_ALL>();
        PqcBatchPermutation(
            reinterpret_cast<__ubuf__ uint32_t*>(state.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint32_t*>(temp.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint32_t*>(rc.GetPhyAddr()));
        AscendC::PipeBarrier<PIPE_V>();
        if (unpack) {
            asc_vf_call<MatrixSampleVector>(
                reinterpret_cast<__ubuf__ uint32_t*>(state.GetPhyAddr()),
                reinterpret_cast<__ubuf__ uint32_t*>(poly.GetPhyAddr()),
                reinterpret_cast<__ubuf__ uint32_t*>(cursors.GetPhyAddr()), active);
            AscendC::PipeBarrier<PIPE_ALL>();
            remaining = 0;
            for (uint32_t s = 0; s < active; ++s)
                if (cursors.GetValue(s) < 256)
                    ++remaining;
            continue;
        }
        asc_vf_call<MatrixCandidates>(
            reinterpret_cast<__ubuf__ uint32_t*>(state.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint32_t*>(candidates.GetPhyAddr()));
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t s = 0; s < active; ++s) {
            if (counts[s] == 256)
                continue;
            auto polynomial = poly.ReinterpretCast<int32_t>()[s * 256];
            for (uint32_t p = 0; p < 56 && counts[s] < 256; ++p) {
                const uint32_t value = candidates.GetValue(p * 64 + s);
                if (value < kMlDsaModulusU)
                    polynomial.SetValue(counts[s]++, int32_t(value));
            }
            if (counts[s] == 256)
                --remaining;
        }
    }
}

/** 矩阵批处理：把本组多项式写回 workspace。 */
__aicore__ inline void MldsaMatrixStoreGroup(
    GM_ADDR workspace, uint32_t start, uint32_t active, uint32_t perRequest, uint32_t workspaceStride,
    uint32_t matrixOffset, bool unpack, AscendC::LocalTensor<int32_t> poly)
{
    if (perRequest == 0U)
        return;
    for (uint32_t s = 0; s < active; ++s) {
        const uint32_t request = (start + s) / perRequest, task = (start + s) % perRequest;
        AscendC::GlobalTensor<int32_t> out;
        out.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t*>(workspace + uint64_t(request) * workspaceStride + matrixOffset) +
                task * 256,
            256);
        AscendC::DataCopy(out, poly[s * (unpack ? 264 : 256)], 256);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

/** Verify 独立路径：批量哈希公钥得到共享种子。 */
__aicore__ inline void MldsaMatrixHashPublicKeys(
    GM_ADDR keys, GM_ADDR workspace, PqcMldsaFlowTiling t, uint32_t width, uint32_t keyStride, bool unpack,
    AscendC::LocalTensor<uint32_t> state, AscendC::LocalTensor<uint32_t> temp, AscendC::LocalTensor<uint32_t> rc,
    AscendC::LocalTensor<uint32_t> poly, AscendC::LocalTensor<uint32_t> candidate,
    AscendC::LocalTensor<uint32_t> transpose)
{
    using namespace ascend_pqc;
    if (keyStride == 0U)
        return;
    const uint32_t capacity = width * 1024;
    const uint32_t halfWidth = capacity / keyStride < 32 ? capacity / keyStride : 32;
    const uint32_t hashWidth = unpack ? halfWidth * 2 : halfWidth;
    const uint32_t hashGroups = (t.coreCount + hashWidth - 1) / hashWidth;
    for (uint32_t group = AscendC::GetBlockIdx(); group < hashGroups; group += t.startAttempt) {
        const uint32_t first = group * hashWidth,
                       active = t.coreCount - first < hashWidth ? t.coreCount - first : hashWidth;
        AscendC::GlobalTensor<uint32_t> pk;
        pk.SetGlobalBuffer((__gm__ uint32_t*)(keys + uint64_t(first) * keyStride));
        const uint32_t firstCount = active < halfWidth ? active : halfWidth;
        AscendC::DataCopy(poly, pk, firstCount * keyStride / 4);
        if (active > halfWidth)
            AscendC::DataCopy(transpose, pk[halfWidth * keyStride / 4], (active - halfWidth) * keyStride / 4);
        AscendC::Duplicate(state, 0U, 3200);
        AscendC::PipeBarrier<PIPE_ALL>();
        auto* a = (__ubuf__ uint32_t*)state.GetPhyAddr();
        auto* b = (__ubuf__ uint32_t*)temp.GetPhyAddr();
        auto* c = (__ubuf__ uint32_t*)rc.GetPhyAddr();
        for (uint32_t block = 0; block <= keyStride / 136U; ++block) {
            asc_vf_call<PublicKeyAbsorb>(
                a, (__ubuf__ uint32_t*)poly.GetPhyAddr(), (__ubuf__ uint32_t*)transpose.GetPhyAddr(), halfWidth,
                keyStride / 4, block, active);
            AscendC::PipeBarrier<PIPE_V>();
            PqcBatchPermutation(a, b, c);
        }
        asc_vf_call<PublicKeyDigest>(a, (__ubuf__ uint32_t*)candidate.GetPhyAddr(), active);
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t s = 0; s < active; ++s) {
            AscendC::GlobalTensor<uint32_t> out;
            out.SetGlobalBuffer((__gm__ uint32_t*)(workspace + uint64_t(first + s) * kMldsaFlowWorkspaceBytes +
                                                    ascend_pqc::kMldsaFlowSharedSeedOffset));
            AscendC::DataCopy(out, candidate[s * 16], 16);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

// profile = independent SHAKE states per tile (8..64); coreCount = requests;
// startAttempt = physical AIVs; maxAttempts = vector rejection/transpose.
__aicore__ inline void MldsaMatrixBatchImpl(GM_ADDR keys, GM_ADDR workspace, PqcMldsaFlowTiling t)
{
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    using namespace ascend_pqc;
    const bool keygen = t.operation == 7;
    const uint32_t workspaceStride = keygen ? kMldsaKeygenWorkspaceBytes : kMldsaFlowWorkspaceBytes;
    const uint32_t matrixOffset = keygen ? kMldsaKeygenMatrixOffset : 0;
    const uint32_t width = t.profile, perRequest = t.k * t.l;
    const bool unpack = (t.maxAttempts & 1) != 0;
    const uint32_t tasks = t.coreCount * perRequest, groups = (tasks + width - 1) / width;
    const uint32_t keyStride = keygen                                                  ? workspaceStride :
                               t.operation == int(MldsaFlowOperation::SignIndependent) ? t.secretKeyBytes :
                                                                                         t.publicKeyBytes;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> stateBuf, tempBuf, rcBuf, seedBuf, polyBuf, candidateBuf, cursorBuf,
        transposeBuf;
    pipe.InitBuffer(stateBuf, 12800);
    pipe.InitBuffer(tempBuf, 3840 * 4);
    pipe.InitBuffer(rcBuf, 512);
    pipe.InitBuffer(seedBuf, 1 ? 160 : 32);
    pipe.InitBuffer(polyBuf, unpack ? kMatrixPolyWords * 4 : width * 1024);
    pipe.InitBuffer(candidateBuf, 56 * 64 * 4);
    pipe.InitBuffer(cursorBuf, 256);
    pipe.InitBuffer(transposeBuf, unpack ? width * 1024 : 32);
    auto state = stateBuf.Get<uint32_t>(), temp = tempBuf.Get<uint32_t>(), rc = rcBuf.Get<uint32_t>();
    for (uint32_t r = 0; r < 24; ++r) {
        rc.SetValue(2 * r, uint32_t(sha3::RoundConstants[r]));
        rc.SetValue(2 * r + 1, uint32_t(sha3::RoundConstants[r] >> 32));
    }
    for (uint32_t group = AscendC::GetBlockIdx(); group < groups; group += t.startAttempt) {
        const uint32_t start = group * width, active = tasks - start < width ? tasks - start : width;
        MldsaMatrixLoadSeeds(keys, start, active, perRequest, keyStride, t.l, state, seedBuf.Get<uint32_t>());
        MldsaMatrixSampleGroup(
            unpack, active, state, temp, rc, polyBuf.Get<uint32_t>(), candidateBuf.Get<uint32_t>(),
            cursorBuf.Get<uint32_t>());
        MldsaMatrixStoreGroup(
            workspace, start, active, perRequest, workspaceStride, matrixOffset, unpack, polyBuf.Get<int32_t>());
    }
    if (t.operation == int(MldsaFlowOperation::VerifyIndependent) && t.messageBytes != 0)
        MldsaMatrixHashPublicKeys(
            keys, workspace, t, width, keyStride, unpack, state, temp, rc, polyBuf.Get<uint32_t>(),
            candidateBuf.Get<uint32_t>(), transposeBuf.Get<uint32_t>());
#endif
}

// Device entry: mldsa_matrix_batch; core mapping and parameters are in the file header and tiling.
extern "C" __global__ __aicore__ void mldsa_matrix_batch(GM_ADDR keys, GM_ADDR workspace, PqcMldsaFlowTiling t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    MldsaMatrixBatchImpl(keys, workspace, t);
}

extern "C" __global__ __aicore__ void mldsa_keygen_matrix_batch(GM_ADDR workspace, PqcMldsaKeygenTiling shape)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    PqcMldsaFlowTiling t{};
    t.operation = 7;
    t.coreCount = shape.batch;
    t.profile = shape.shakeStates;
    t.startAttempt = shape.coreCount;
    t.k = shape.k;
    t.l = shape.l;
    t.maxAttempts = 1;
    MldsaMatrixBatchImpl(workspace, workspace, t);
}
