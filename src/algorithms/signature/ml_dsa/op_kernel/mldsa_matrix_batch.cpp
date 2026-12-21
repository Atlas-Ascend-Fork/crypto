/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "mldsa_matrix_buffers.hpp"

// profile = independent SHAKE states per tile (8..64); coreCount = requests;
// startAttempt = physical AIVs; maxAttempts = vector rejection/transpose.
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace {
struct DsaMatrixBatch : DsaMatrixBuffers {
    bool unpack;
    __aicore__ inline void AcceptCandidates(uint32_t active, uint32_t* counts, uint32_t& remaining)
    {
        auto* a = reinterpret_cast<__ubuf__ uint32_t*>(state.GetPhyAddr());
        asc_vf_call<MatrixCandidates>(
            a, reinterpret_cast<__ubuf__ uint32_t*>(candidateBuf.Get<uint32_t>().GetPhyAddr()));
        AscendC::PipeBarrier<PIPE_ALL>();
        auto candidates = candidateBuf.Get<uint32_t>();
        for (uint32_t s = 0; s < active; ++s) {
            if (counts[s] == 256)
                continue;
            auto polynomial = polyBuf.Get<int32_t>()[s * 256];
            for (uint32_t p = 0; p < 56 && counts[s] < 256; ++p) {
                const uint32_t value = candidates.GetValue(p * 64 + s);
                if (value < 8380417U)
                    polynomial.SetValue(counts[s]++, int32_t(value));
            }
            if (counts[s] == 256)
                --remaining;
        }
    }
    __aicore__ inline void Sample(uint32_t active)
    {
        uint32_t counts[64] = {};
        uint32_t remaining = active;
        AscendC::Duplicate(cursorBuf.Get<uint32_t>(), 0U, 64);
        while (remaining) {
            Permute();
            if (unpack) {
                SampleVector(active);
                remaining = 0;
                for (uint32_t s = 0; s < active; ++s)
                    if (cursorBuf.Get<uint32_t>().GetValue(s) < 256)
                        ++remaining;
            } else
                AcceptCandidates(active, counts, remaining);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void Store(uint32_t start, uint32_t active)
    {
#if PQC_MATRIX_POLY_LAYOUT != 3
        if (unpack) {
            asc_vf_call<MatrixTranspose>(
                reinterpret_cast<__ubuf__ uint32_t*>(polyBuf.Get<uint32_t>().GetPhyAddr()),
                reinterpret_cast<__ubuf__ uint32_t*>(transposeBuf.Get<uint32_t>().GetPhyAddr()), active);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
#endif
        for (uint32_t s = 0; s < active; ++s) {
            const uint32_t request = (start + s) / perRequest, task = (start + s) % perRequest;
            AscendC::GlobalTensor<int32_t> out;
            out.SetGlobalBuffer(
                reinterpret_cast<__gm__ int32_t*>(workspace + uint64_t(request) * workspaceStride + matrixOffset) +
                    task * 256,
                256);
#if PQC_MATRIX_POLY_LAYOUT == 3
            AscendC::DataCopy(out, polyBuf.Get<int32_t>()[s * (unpack ? 264 : 256)], 256);
#else
            AscendC::DataCopy(out, (unpack ? transposeBuf : polyBuf).Get<int32_t>()[s * 256], 256);
#endif
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void HashKeys()
    {
        const uint32_t capacity = width * 1024;
        const uint32_t halfWidth = capacity / keyStride < 32 ? capacity / keyStride : 32;
        const uint32_t hashWidth = unpack ? halfWidth * 2 : halfWidth;
        const uint32_t hashGroups = (t.coreCount + hashWidth - 1) / hashWidth;
        for (uint32_t group = AscendC::GetBlockIdx(); group < hashGroups; group += t.startAttempt) {
            const uint32_t first = group * hashWidth,
                           active = t.coreCount - first < hashWidth ? t.coreCount - first : hashWidth;
            auto input = polyBuf.Get<uint32_t>();
            AscendC::GlobalTensor<uint32_t> pk;
            pk.SetGlobalBuffer((__gm__ uint32_t*)(keys + uint64_t(first) * keyStride));
            const uint32_t firstCount = active < halfWidth ? active : halfWidth;
            AscendC::DataCopy(input, pk, firstCount * keyStride / 4);
            if (active > halfWidth)
                AscendC::DataCopy(
                    transposeBuf.Get<uint32_t>(), pk[halfWidth * keyStride / 4], (active - halfWidth) * keyStride / 4);
            AscendC::Duplicate(state, 0U, 3200);
            AscendC::PipeBarrier<PIPE_ALL>();
            auto* a = (__ubuf__ uint32_t*)state.GetPhyAddr();
            auto* b = (__ubuf__ uint32_t*)temp.GetPhyAddr();
            auto* c = (__ubuf__ uint32_t*)rc.GetPhyAddr();
            for (uint32_t block = 0; block <= keyStride / 136U; ++block) {
                asc_vf_call<PublicKeyAbsorb>(
                    a, (__ubuf__ uint32_t*)input.GetPhyAddr(),
                    (__ubuf__ uint32_t*)transposeBuf.Get<uint32_t>().GetPhyAddr(), halfWidth, keyStride / 4, block,
                    active);
                AscendC::PipeBarrier<PIPE_V>();
                PqcBatchPermutation(a, b, c);
            }
            asc_vf_call<PublicKeyDigest>(a, (__ubuf__ uint32_t*)candidateBuf.Get<uint32_t>().GetPhyAddr(), active);
            AscendC::PipeBarrier<PIPE_ALL>();
            for (uint32_t s = 0; s < active; ++s) {
                AscendC::GlobalTensor<uint32_t> out;
                out.SetGlobalBuffer(
                    (__gm__ uint32_t*)(workspace + uint64_t(first + s) * workspaceStride + kMldsaFlowSharedSeedOffset));
                AscendC::DataCopy(out, candidateBuf.Get<uint32_t>()[s * 16], 16);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
    __aicore__ inline void Run()
    {
        const bool keygen = t.operation == 7;
        workspaceStride = keygen ? kMldsaKeygenWorkspaceBytes : kMldsaFlowWorkspaceBytes;
        matrixOffset = keygen ? kMldsaKeygenMatrixOffset : 0;
        width = t.profile;
        perRequest = t.k * t.l;
        unpack = (t.maxAttempts & 1) != 0;
        const uint32_t tasks = t.coreCount * perRequest, groups = (tasks + width - 1) / width;
        keyStride = keygen                                                  ? workspaceStride :
                    t.operation == int(MldsaFlowOperation::SignIndependent) ? t.secretKeyBytes :
                                                                              t.publicKeyBytes;
        InitState();
        pipe.InitBuffer(polyBuf, unpack ? kMatrixPolyWords * 4 : width * 1024);
        pipe.InitBuffer(candidateBuf, 56 * 64 * 4);
        pipe.InitBuffer(cursorBuf, 256);
        pipe.InitBuffer(transposeBuf, unpack ? width * 1024 : 32);
        InitConstants();
        for (uint32_t group = AscendC::GetBlockIdx(); group < groups; group += t.startAttempt) {
            const uint32_t start = group * width, active = tasks - start < width ? tasks - start : width;
            LoadSeeds(start, active);
            Sample(active);
            Store(start, active);
        }
        if (t.operation == int(MldsaFlowOperation::VerifyIndependent) && t.messageBytes != 0) {
            HashKeys();
        }
    }
};
} // namespace
#endif
__aicore__ inline void MldsaMatrixBatchImpl(GM_ADDR keys, GM_ADDR workspace, PqcMldsaFlowTiling t)
{
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    DsaMatrixBatch batch;
    batch.keys = keys;
    batch.workspace = workspace;
    batch.t = t;
    batch.Run();
#endif
}

extern "C" __global__ __aicore__ void mldsa_matrix_batch(GM_ADDR keys, GM_ADDR workspace, PqcMldsaFlowTiling t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    MldsaMatrixBatchImpl(keys, workspace, t);
}

extern "C" __global__ __aicore__ void mldsa_keygen_matrix_batch(GM_ADDR workspace, PqcMldsaKeygenTiling shape)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    MldsaMatrixBatchImpl(workspace, workspace, MatrixTiling(shape, 1));
}
