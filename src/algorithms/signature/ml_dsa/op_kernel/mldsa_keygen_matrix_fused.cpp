/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifdef PQC_DSA_KEYGEN_PERMUTATION_MODE
#undef PQC_BATCH_PERMUTATION_MODE
#define PQC_BATCH_PERMUTATION_MODE PQC_DSA_KEYGEN_PERMUTATION_MODE
#endif
#include "mldsa_matrix_buffers.hpp"
#include "../../../../math/pqc/op_kernel/mldsa_arithmetic_vf.hpp"
#include "mldsa_matrix_row_dot_vf.hpp"

#ifndef PQC_DSA_MATRIX_DIRECT_ROWS
#define PQC_DSA_MATRIX_DIRECT_ROWS 0
#endif
#ifndef PQC_DSA_MATRIX_ROW_DOT
#define PQC_DSA_MATRIX_ROW_DOT 0
#endif
#if PQC_DSA_MATRIX_DIRECT_ROWS && PQC_MATRIX_POLY_LAYOUT != 3
#error "Direct KeyGen rows require padded stream-major layout 3"
#endif
#if PQC_DSA_MATRIX_ROW_DOT && !PQC_DSA_MATRIX_DIRECT_ROWS
#error "Row-dot candidate requires direct rows"
#endif

#ifndef PQC_MATRIX_SCALAR_OPT
#define PQC_MATRIX_SCALAR_OPT 0
#endif
#if !PQC_MATRIX_SCALAR_OPT
#pragma clang optimize off
#endif
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace {
template <bool CompactRows>
struct DsaFusedMatrix : DsaMatrixBuffers {
    AscendC::TBuf<AscendC::TPosition::VECCALC> preconBuf;
    static constexpr bool directRows = CompactRows && PQC_DSA_MATRIX_DIRECT_ROWS;
    __aicore__ inline void Sample(uint32_t active)
    {
        uint32_t remaining = active, sampledBlocks = 0;
        AscendC::Duplicate(cursorBuf.Get<uint32_t>(), 0U, 64);
        while (remaining) {
            Permute();
            SampleVector(active);
            const uint32_t checked = active & (0U - uint32_t(++sampledBlocks >= 5));
            remaining = active - checked;
#pragma nounroll
            for (uint32_t s = 0; s < checked; ++s)
                if (cursorBuf.Get<uint32_t>().GetValue(s) < 256)
                    ++remaining;
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        if constexpr (!directRows) {
            asc_vf_call<MatrixTranspose>(
                reinterpret_cast<__ubuf__ uint32_t*>(polyBuf.Get<uint32_t>().GetPhyAddr()),
                reinterpret_cast<__ubuf__ uint32_t*>(transposeBuf.Get<uint32_t>().GetPhyAddr()), active);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
    __aicore__ inline void LoadSecret(uint32_t start, uint32_t active)
    {
        // Complete rows stay in one tile. At width 64 this is 64, 60,
        // or 63 SHAKE states, and at most 16 cached S1 polynomials.
        const uint32_t firstRequest = start / perRequest;
        const uint32_t requestCount = (start % perRequest + active + perRequest - 1) / perRequest;
#pragma nounroll
        for (uint32_t r = 0; r < requestCount; ++r) {
            AscendC::GlobalTensor<int32_t> s1;
            s1.SetGlobalBuffer(
                (__gm__ int32_t*)(workspace + uint64_t(firstRequest + r) * workspaceStride + kMldsaKeygenS1Offset));
            AscendC::DataCopy(candidateBuf.Get<int32_t>()[r * t.l * 256], s1, t.l * 256);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        asc_vf_call<MldsaPreparePreconVF>(
            (__ubuf__ uint32_t*)preconBuf.Get<uint32_t>().GetPhyAddr(),
            (__ubuf__ uint32_t*)candidateBuf.Get<uint32_t>().GetPhyAddr(), requestCount * t.l * 256);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void StoreRow(uint32_t start, uint32_t s, uint32_t request, uint32_t task)
    {
        const uint32_t col = task % t.l, base = s - col;
        const uint32_t polyStride = directRows ? 264 : 256;
        auto data = (directRows ? polyBuf : transposeBuf).template Get<int32_t>();
        if constexpr (PQC_DSA_MATRIX_ROW_DOT) {
            if (col != 0)
                return;
            auto secret = candidateBuf.Get<int32_t>()[((request - start / perRequest) * t.l) * 256];
            asc_vf_call<MldsaMatrixRowDotVF>(
                (__ubuf__ int32_t*)data[s * polyStride].GetPhyAddr(), (__ubuf__ int32_t*)secret.GetPhyAddr(),
                (__ubuf__ uint32_t*)preconBuf.Get<uint32_t>()[((request - start / perRequest) * t.l) * 256]
                    .GetPhyAddr(),
                t.l, polyStride);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::GlobalTensor<int32_t> out;
            out.SetGlobalBuffer(
                (__gm__ int32_t*)(workspace + uint64_t(request) * workspaceStride + matrixOffset) + task * 256);
            AscendC::DataCopy(out, data[s * polyStride], 256);
            return;
        }
        auto s1 = candidateBuf.Get<int32_t>()[((request - start / perRequest) * t.l + col) * 256];
        asc_vf_call<MlDsaMulAccVF>(
            (__ubuf__ int32_t*)data[base * polyStride].GetPhyAddr(),
            (__ubuf__ int32_t*)data[s * polyStride].GetPhyAddr(), (__ubuf__ int32_t*)s1.GetPhyAddr(), col == 0);
        AscendC::PipeBarrier<PIPE_ALL>();
        if (col + 1 < t.l)
            return;
        AscendC::GlobalTensor<int32_t> out;
        out.SetGlobalBuffer(
            (__gm__ int32_t*)(workspace + uint64_t(request) * workspaceStride + matrixOffset) + (task - col) * 256);
        AscendC::DataCopy(out, data[base * polyStride], 256);
    }
    __aicore__ inline void StoreProduct(uint32_t s, uint32_t request, uint32_t task)
    {
        {
            // The public matrix is consumed once in KeyGen. Multiply it
            // while still in UB instead of writing A and rereading A in
            // another kernel. S1 has already been transformed by Cube.
            AscendC::GlobalTensor<int32_t> s1;
            s1.SetGlobalBuffer(
                (__gm__ int32_t*)(workspace + uint64_t(request) * workspaceStride + kMldsaKeygenS1Offset) +
                (task % t.l) * 256);
            AscendC::DataCopy(candidateBuf.Get<int32_t>(), s1, 256);
            AscendC::PipeBarrier<PIPE_ALL>();
            auto poly = transposeBuf.Get<int32_t>()[s * 256];
            asc_vf_call<MlDsaArithmeticVF>(
                (__ubuf__ int32_t*)poly.GetPhyAddr(), (__ubuf__ int32_t*)poly.GetPhyAddr(),
                (__ubuf__ int32_t*)candidateBuf.Get<int32_t>().GetPhyAddr(),
                (__ubuf__ int32_t*)candidateBuf.Get<int32_t>().GetPhyAddr(), 256, 0, 0);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        AscendC::GlobalTensor<int32_t> out;
        out.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t*>(workspace + uint64_t(request) * workspaceStride + matrixOffset) +
                task * 256,
            256);
        AscendC::DataCopy(out, transposeBuf.Get<int32_t>()[s * 256], 256);
    }
    __aicore__ inline void Run()
    {
        workspaceStride = kMldsaKeygenWorkspaceBytes;
        matrixOffset = kMldsaKeygenMatrixOffset;
        width = CompactRows ? (t.profile / t.l ? t.profile / t.l : 1) * t.l : t.profile;
        perRequest = t.k * t.l;
        const uint32_t tasks = t.coreCount * perRequest, groups = (tasks + width - 1) / width;
        keyStride = workspaceStride;
        InitState();
        pipe.InitBuffer(polyBuf, kMatrixPolyWords * 4);
        pipe.InitBuffer(candidateBuf, CompactRows ? 16384 : 1024);
        pipe.InitBuffer(preconBuf, CompactRows ? 16384 : 32);
        pipe.InitBuffer(cursorBuf, 256);
        pipe.InitBuffer(transposeBuf, directRows ? 32 : width * 1024);
        InitConstants();
#pragma nounroll
        for (uint32_t group = AscendC::GetBlockIdx(); group < groups; group += t.startAttempt) {
            const uint32_t start = group * width, active = tasks - start < width ? tasks - start : width;
            LoadSeeds(start, active);
            Sample(active);
            if constexpr (CompactRows)
                LoadSecret(start, active);
#pragma nounroll
            for (uint32_t s = 0; s < active; ++s) {
                const uint32_t request = (start + s) / perRequest, task = (start + s) % perRequest;
                if constexpr (CompactRows)
                    StoreRow(start, s, request, task);
                else
                    StoreProduct(s, request, task);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        {
            // Only the fused variant puts secrets in these normally public buffers.
            AscendC::Duplicate(polyBuf.Get<uint32_t>(), 0U, kMatrixPolyWords);
            AscendC::Duplicate(candidateBuf.Get<uint32_t>(), 0U, CompactRows ? 4096 : 256);
            AscendC::Duplicate(preconBuf.Get<uint32_t>(), 0U, CompactRows ? 4096 : 8);
            AscendC::Duplicate(transposeBuf.Get<uint32_t>(), 0U, directRows ? 8 : width * 256);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
};
} // namespace
#endif
template <bool CompactRows>
__aicore__ inline void MldsaKeygenMatrixFusedImpl(GM_ADDR keys, GM_ADDR workspace, PqcMldsaFlowTiling t)
{
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    DsaFusedMatrix<CompactRows> batch;
    batch.keys = keys;
    batch.workspace = workspace;
    batch.t = t;
    batch.Run();
#endif
}

extern "C" __global__ __aicore__ void mldsa_keygen_matrix_batch_fused(GM_ADDR workspace, PqcMldsaKeygenTiling shape)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    MldsaKeygenMatrixFusedImpl<false>(workspace, workspace, MatrixTiling(shape, 3));
}

extern "C" __global__ __aicore__ void mldsa_keygen_matrix_batch_rows(GM_ADDR workspace, PqcMldsaKeygenTiling shape)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    MldsaKeygenMatrixFusedImpl<true>(workspace, workspace, MatrixTiling(shape, 3));
}
