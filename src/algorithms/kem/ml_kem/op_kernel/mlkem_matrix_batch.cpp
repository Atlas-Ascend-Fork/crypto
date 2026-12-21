/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_operator.h"
#define PQC_MLKEM_TILING_FN __aicore__ inline
#include "../op_host/mlkem_flow_tiling.hpp"
#include "../op_host/mlkem_coefficient_tables.hpp"
#include "../../../../primitives/keccak/op_host/pqc/sha3_tiling.hpp"
#include "../../../../primitives/keccak/op_kernel/pqc/keccak_vector_pipeline.hpp"
#include "../../../../primitives/keccak/op_kernel/pqc/batch_permutation.hpp"
#include "../../../../math/pqc/op_kernel/matrix_seed_init.hpp"
#include "../../../../primitives/keccak/op_kernel/pqc/keccak_single_stream.hpp"
#include "../../../../math/pqc/op_kernel/matrix_poly_layout.hpp"
#include "../../../../math/pqc/op_kernel/matrix_sample_grouped.hpp"
#ifndef PQC_MLKEM_MATRIX_SINGLE_TAIL
#define PQC_MLKEM_MATRIX_SINGLE_TAIL 0
#endif
#ifndef PQC_MLKEM_MATRIX_BLOCK_SAMPLE
#define PQC_MLKEM_MATRIX_BLOCK_SAMPLE 0
#endif
#ifndef PQC_MLKEM_MATRIX_GROUPED_SAMPLE
#define PQC_MLKEM_MATRIX_GROUPED_SAMPLE 0
#endif
#ifndef PQC_MLKEM_MATRIX_BURST_STORE
#define PQC_MLKEM_MATRIX_BURST_STORE 0
#endif
#ifndef PQC_MLKEM_EXPERIMENTAL_SCHEDULE
#define PQC_MLKEM_EXPERIMENTAL_SCHEDULE 0
#endif
#ifndef PQC_MLKEM_MATRIX_STRATEGY_OVERRIDE
#define PQC_MLKEM_MATRIX_STRATEGY_OVERRIDE -1
#endif
#if PQC_MLKEM_MATRIX_STRATEGY_OVERRIDE < -1 || PQC_MLKEM_MATRIX_STRATEGY_OVERRIDE > 7
#error "KEM matrix strategy override must be -1 or a mask in 0..7"
#endif
#if PQC_MLKEM_MATRIX_BURST_STORE && PQC_MATRIX_POLY_LAYOUT != 3
#error "Burst matrix stores require padded stream-major layout 3"
#endif
#include "mlkem_matrix_sample.hpp"
// Keep scalar scheduling out of aggressive VF inlining/unrolling. Vector
// functions above remain optimized; this avoids CANN branch-range expansion.
#pragma clang optimize off
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace {
using namespace AscendC;
using namespace ascend_pqc;
using namespace pqc_mlkem_flow;
struct KemMatrixBatch {
    GM_ADDR input;
    GM_ADDR matrix;
    PqcMlkemFlowTiling t;
    uint32_t k, per, op, stride, seedOffset, strategy;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> stateBuf, tempBuf, rcBuf, seedBuf, polyBuf, cursorBuf, transposeBuf,
        singleTableBuf;
    __aicore__ inline void Init(GM_ADDR tables, uint32_t transposeBytes)
    {
        pipe.InitBuffer(stateBuf, 12800);
        pipe.InitBuffer(tempBuf, PQC_BATCH_TEMP_WORDS * 4);
        pipe.InitBuffer(rcBuf, 512);
        pipe.InitBuffer(seedBuf, PQC_MATRIX_VECTOR_INIT ? 576 : 64);
        pipe.InitBuffer(polyBuf, ascend_pqc::kMatrixPolyWords * 4);
        pipe.InitBuffer(cursorBuf, 256);
        pipe.InitBuffer(transposeBuf, transposeBytes);
#if PQC_MLKEM_MATRIX_SINGLE_TAIL
        pipe.InitBuffer(singleTableBuf, ascend_pqc::kKeccakSingleTableWords * 4);
        AscendC::GlobalTensor<uint32_t> singleTableGm;
        singleTableGm.SetGlobalBuffer((__gm__ uint32_t*)tables + pqc_mlkem_coeff::kKeccakOffset);
        AscendC::DataCopy(singleTableBuf.Get<uint32_t>(), singleTableGm, ascend_pqc::kKeccakSingleTableWords);
        AscendC::PipeBarrier<PIPE_ALL>();
#endif
        auto rc = rcBuf.Get<uint32_t>();

        ascend_pqc::InitBatchRoundConstants(rc);
    }
    __aicore__ inline void InitSeeds(uint32_t start, uint32_t active)
    {
        auto state = stateBuf.Get<uint32_t>();
        AscendC::Duplicate(state, 0U, 3200);
        AscendC::PipeBarrier<PIPE_ALL>();
#if PQC_MATRIX_VECTOR_INIT
        const uint32_t firstRequest = start / per, requestCount = (start % per + active + per - 1) / per;
#pragma nounroll
        for (uint32_t r = 0; r < requestCount; ++r) {
            AscendC::GlobalTensor<uint32_t> rho;
            const uint32_t req = firstRequest + r;
            const GM_ADDR origin = op == 0 ?
                                       matrix + uint64_t(t.batch) * MatrixStride(t.parameterSet) + uint64_t(req) * 32 :
                                       input + uint64_t(req) * stride + seedOffset;
            rho.SetGlobalBuffer((__gm__ uint32_t*)origin);
            AscendC::DataCopy(seedBuf.Get<uint32_t>()[r * 8], rho, 8);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        asc_vf_call<ascend_pqc::PqcMatrixSeedInit>(
            (__ubuf__ uint32_t*)state.GetPhyAddr(), (__ubuf__ uint32_t*)seedBuf.Get<uint32_t>().GetPhyAddr(),
            start % per, per, k, active, true);
        AscendC::PipeBarrier<PIPE_ALL>();
#else
        int cached = -1;

#pragma nounroll
        for (uint32_t s = 0; s < active; ++s) {
            const uint32_t req = (start + s) / per, task = (start + s) % per;
            if (cached != int(req)) {
                AscendC::GlobalTensor<uint32_t> in;
                const GM_ADDR origin =
                    op == 0 ? matrix + uint64_t(t.batch) * MatrixStride(t.parameterSet) + uint64_t(req) * 32 :
                              input + uint64_t(req) * stride + seedOffset;
                in.SetGlobalBuffer((__gm__ uint32_t*)origin);
                AscendC::DataCopy(seedBuf.Get<uint32_t>(), in, 8);
                AscendC::PipeBarrier<PIPE_ALL>();
                cached = req;
            }

#pragma nounroll
            for (uint32_t word = 0; word < 8; ++word)
                state.SetValue(word * 64 + s, seedBuf.Get<uint32_t>().GetValue(word));
            state.SetValue(8 * 64 + s, (task / k) | ((task % k) << 8) | 0x1f0000U);
            state.SetValue(41 * 64 + s, 0x80000000U);
        }
#endif
    }
    __aicore__ inline void Sample(__ubuf__ uint32_t* a, uint32_t active)
    {
#if PQC_MLKEM_MATRIX_GROUPED_SAMPLE
        asc_vf_call<ascend_pqc::KemMatrixSampleGrouped>(
            a, (__ubuf__ uint32_t*)polyBuf.Get<uint32_t>().GetPhyAddr(),
            (__ubuf__ uint32_t*)cursorBuf.Get<uint32_t>().GetPhyAddr(), active);
        AscendC::PipeBarrier<PIPE_V>();
#elif PQC_MLKEM_MATRIX_BLOCK_SAMPLE
        asc_vf_call<KemMatrixSampleBlock>(
            a, (__ubuf__ uint32_t*)polyBuf.Get<uint32_t>().GetPhyAddr(),
            (__ubuf__ uint32_t*)cursorBuf.Get<uint32_t>().GetPhyAddr(), active);
        AscendC::PipeBarrier<PIPE_V>();
#else
#pragma nounroll
        for (uint32_t pos = 0; pos < 168; pos += 3) {
            asc_vf_call<KemMatrixSample>(
                a, (__ubuf__ uint32_t*)polyBuf.Get<uint32_t>().GetPhyAddr(),
                (__ubuf__ uint32_t*)cursorBuf.Get<uint32_t>().GetPhyAddr(), active, pos);
            AscendC::PipeBarrier<PIPE_V>();
        }
#endif
    }
    __aicore__ inline void FillPolynomials(uint32_t active)
    {
        auto state = stateBuf.Get<uint32_t>(), temp = tempBuf.Get<uint32_t>(), rc = rcBuf.Get<uint32_t>();
        AscendC::Duplicate(cursorBuf.Get<uint32_t>(), 0U, 64);
        uint32_t remaining = active, rounds = 0;
        while (remaining) {
            AscendC::PipeBarrier<PIPE_ALL>();
            auto* a = (__ubuf__ uint32_t*)state.GetPhyAddr();
            auto* b = (__ubuf__ uint32_t*)temp.GetPhyAddr();
            auto* c = (__ubuf__ uint32_t*)rc.GetPhyAddr();

#if PQC_MLKEM_MATRIX_SINGLE_TAIL
            if (rounds >= 3 && remaining <= PQC_MLKEM_MATRIX_SINGLE_TAIL) {
#pragma nounroll
                for (uint32_t s = 0; s < active; ++s)
                    if (cursorBuf.Get<uint32_t>().GetValue(s) < 256)
                        PqcKeccakSingleStream(a, b, (__ubuf__ uint32_t*)singleTableBuf.Get<uint32_t>().GetPhyAddr(), s);
            } else
#endif
                PqcBatchPermutation(a, b, c);
            ++rounds;
            Sample(a, active);
            // A 168-byte block contains at most 112 candidates. Two blocks
            // cannot complete 256 coefficients, independently of rejection.
            if ((strategy & 1) && rounds < 3)
                continue;
            AscendC::PipeBarrier<PIPE_ALL>();
            if (strategy & 4) {
                // The permutation scratch is dead until the next permutation.
                asc_vf_call<KemMatrixRemaining>((__ubuf__ uint32_t*)cursorBuf.Get<uint32_t>().GetPhyAddr(), b, active);
                AscendC::PipeBarrier<PIPE_ALL>();
                remaining = temp.GetValue(0);
            } else {
                remaining = 0;
#pragma nounroll
                for (uint32_t s = 0; s < active; ++s)
                    if (cursorBuf.Get<uint32_t>().GetValue(s) < 256)
                        ++remaining;
            }
        }
    }
    __aicore__ inline void Store(uint32_t start, uint32_t active)
    {
#if PQC_MATRIX_POLY_LAYOUT != 3
        asc_vf_call<KemMatrixTranspose>(
            (__ubuf__ uint32_t*)polyBuf.Get<uint32_t>().GetPhyAddr(),
            (__ubuf__ uint32_t*)transposeBuf.Get<uint32_t>().GetPhyAddr(), active);
        AscendC::PipeBarrier<PIPE_ALL>();
#endif
#if PQC_MLKEM_MATRIX_BURST_STORE
        {
            AscendC::GlobalTensor<int32_t> out;
            out.SetGlobalBuffer((__gm__ int32_t*)matrix + uint64_t(start) * 256);
            // Units are 32-byte blocks: copy 1024 B, skip the 32 B UB padding.
            AscendC::DataCopyParams cp{uint16_t(active), 32, 1, 0};
            AscendC::DataCopy(out, polyBuf.Get<int32_t>(), cp);
        }
#else
#pragma nounroll
        for (uint32_t s = 0; s < active; ++s) {
            const uint32_t req = (start + s) / per, task = (start + s) % per;
            AscendC::GlobalTensor<int32_t> out;
            out.SetGlobalBuffer((__gm__ int32_t*)matrix + uint64_t(req) * per * 256 + task * 256);
#if PQC_MATRIX_POLY_LAYOUT == 3
            AscendC::DataCopy(out, polyBuf.Get<int32_t>()[s * 264], 256);
#else
            AscendC::DataCopy(out, transposeBuf.Get<int32_t>()[s * 256], 256);
#endif
        }
#endif
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void Run(GM_ADDR tables)
    {
        k = t.parameterSet == 512 ? 2 : t.parameterSet == 768 ? 3 : 4;
        per = k * k;
        op = t.operation & 255;
        stride = InputStride(t.parameterSet, op);
        const uint32_t tasks = t.batch * per, groups = (tasks + 63) / 64;
#if PQC_MLKEM_MATRIX_STRATEGY_OVERRIDE >= 0
        strategy = PQC_MLKEM_MATRIX_STRATEGY_OVERRIDE;
#else
        strategy = PQC_MLKEM_EXPERIMENTAL_SCHEDULE ? (uint32_t(t.blocks) >> 16) : 0;
#endif
        const uint32_t physicalBlocks =
            PQC_MLKEM_EXPERIMENTAL_SCHEDULE ? (uint32_t(t.blocks) & 65535U) : uint32_t(t.blocks);
        // Layout 3 is already stream-major; no transpose storage is accessed.
        const uint32_t transposeBytes = (PQC_MATRIX_POLY_LAYOUT == 3 && (strategy & 2)) ? 32 : 65536;
        seedOffset = op == 1 ? 64 + 384 * k : 384 * k + 384 * k;
        Init(tables, transposeBytes);
#pragma nounroll
        for (uint32_t group = AscendC::GetBlockIdx(); group < groups; group += physicalBlocks) {
            const uint32_t start = group * 64, active = tasks - start < 64 ? tasks - start : 64;
            InitSeeds(start, active);
            FillPolynomials(active);
            Store(start, active);
        }
        AscendC::Duplicate(stateBuf.Get<uint32_t>(), 0U, 3200);
        AscendC::Duplicate(tempBuf.Get<uint32_t>(), 0U, PQC_BATCH_TEMP_WORDS);
        AscendC::Duplicate(seedBuf.Get<uint32_t>(), 0U, PQC_MATRIX_VECTOR_INIT ? 144 : 16);
        AscendC::Duplicate(polyBuf.Get<uint32_t>(), 0U, ascend_pqc::kMatrixPolyWords);
        AscendC::Duplicate(transposeBuf.Get<uint32_t>(), 0U, transposeBytes / 4);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
};
} // namespace
#endif
extern "C" __global__ __aicore__ void mlkem_matrix_batch(
    GM_ADDR input, GM_ADDR matrix, GM_ADDR tables, PqcMlkemFlowTiling t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    if ASCEND_IS_AIC {
        return;
    }
    if ((t.operation & 255) == 1)
        return; // Matrix is produced and consumed inside Encaps main.
    KemMatrixBatch batch;
    batch.input = input;
    batch.matrix = matrix;
    batch.t = t;
    batch.Run(tables);
#endif
}
