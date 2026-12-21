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
#include "mldsa_matrix_sampling_vf.hpp"
#include "../../../../primitives/keccak/op_kernel/pqc/batch_permutation.hpp"
namespace {
__aicore__ inline PqcMldsaFlowTiling MatrixTiling(PqcMldsaKeygenTiling shape, int attempts)
{
    PqcMldsaFlowTiling t{};
    t.operation = 7;
    t.coreCount = shape.batch;
    t.profile = shape.shakeStates;
    t.startAttempt = shape.coreCount;
    t.k = shape.k;
    t.l = shape.l;
    t.maxAttempts = attempts;
    return t;
}
} // namespace
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace {
using namespace ascend_pqc;
struct DsaMatrixBuffers {
    GM_ADDR keys;
    GM_ADDR workspace;
    PqcMldsaFlowTiling t;
    uint32_t width, perRequest, keyStride, workspaceStride, matrixOffset;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> stateBuf, tempBuf, rcBuf, seedBuf, polyBuf, candidateBuf, cursorBuf,
        transposeBuf;
    AscendC::LocalTensor<uint32_t> state, temp, rc;
    __aicore__ inline void InitState()
    {
        pipe.InitBuffer(stateBuf, 12800);
        pipe.InitBuffer(tempBuf, PQC_BATCH_TEMP_WORDS * 4);
        pipe.InitBuffer(rcBuf, 512);
        pipe.InitBuffer(seedBuf, PQC_MATRIX_VECTOR_INIT ? 160 : 32);
    }
    __aicore__ inline void InitConstants()
    {
        state = stateBuf.Get<uint32_t>();
        temp = tempBuf.Get<uint32_t>();
        rc = rcBuf.Get<uint32_t>();
        ascend_pqc::InitBatchRoundConstants(rc);
    }
    __aicore__ inline void LoadSeeds(uint32_t start, uint32_t active)
    {
        AscendC::Duplicate(state, 0U, 3200);
        AscendC::PipeBarrier<PIPE_ALL>();
#if PQC_MATRIX_VECTOR_INIT
        const uint32_t firstRequest = start / perRequest;
        const uint32_t requestCount = (start % perRequest + active + perRequest - 1) / perRequest;
#pragma nounroll
        for (uint32_t r = 0; r < requestCount; ++r) {
            AscendC::GlobalTensor<uint32_t> rho;
            rho.SetGlobalBuffer((__gm__ uint32_t*)(keys + uint64_t(firstRequest + r) * keyStride));
            AscendC::DataCopy(seedBuf.Get<uint32_t>()[r * 8], rho, 8);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        asc_vf_call<PqcMatrixSeedInit>(
            (__ubuf__ uint32_t*)state.GetPhyAddr(), (__ubuf__ uint32_t*)seedBuf.Get<uint32_t>().GetPhyAddr(),
            start % perRequest, perRequest, t.l, active, false);
        AscendC::PipeBarrier<PIPE_ALL>();
#else
        int cached = -1;
#pragma nounroll
        for (uint32_t s = 0; s < active; ++s) {
            const uint32_t request = (start + s) / perRequest, task = (start + s) % perRequest;
            if (cached != int(request)) {
                AscendC::GlobalTensor<uint32_t> rho;
                rho.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(keys + uint64_t(request) * keyStride), 8);
                AscendC::DataCopy(seedBuf.Get<uint32_t>(), rho, 8);
                AscendC::PipeBarrier<PIPE_ALL>();
                cached = request;
            }
#pragma nounroll
            for (uint32_t word = 0; word < 8; ++word)
                state.SetValue(word * 64 + s, seedBuf.Get<uint32_t>().GetValue(word));
            state.SetValue(8 * 64 + s, (task % t.l) | ((task / t.l) << 8) | 0x1f0000U);
            state.SetValue(41 * 64 + s, 0x80000000U);
        }
#endif
    }
    __aicore__ inline void Permute()
    {
        AscendC::PipeBarrier<PIPE_ALL>();
        auto* a = reinterpret_cast<__ubuf__ uint32_t*>(state.GetPhyAddr());
        auto* b = reinterpret_cast<__ubuf__ uint32_t*>(temp.GetPhyAddr());
        auto* c = reinterpret_cast<__ubuf__ uint32_t*>(rc.GetPhyAddr());
        PqcBatchPermutation(a, b, c);
        AscendC::PipeBarrier<PIPE_V>();
    }
    __aicore__ inline void SampleVector(uint32_t active)
    {
        auto* a = reinterpret_cast<__ubuf__ uint32_t*>(state.GetPhyAddr());
        asc_vf_call<MatrixSampleVector>(
            a, reinterpret_cast<__ubuf__ uint32_t*>(polyBuf.Get<uint32_t>().GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint32_t*>(cursorBuf.Get<uint32_t>().GetPhyAddr()), active);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
};
} // namespace
#endif
