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
 * ML-KEM batch matrix-sampling kernel (SampleNTT / expand public matrix A into HBM).
 *
 * Pipeline: the host may launch this kernel before the main flow on the Encaps/KeyGen/Decaps fast path.
 * Parallelism: tasks = batch * k * k; SIMD groups use the profile width; GetBlockIdx walks groups.
 * Switches: 0* / STRATEGY_OVERRIDE control tail tiles, grouped sampling, and burst stores.
 * Architecture: vector path only for __NPU_ARCH__==3510 (950); other architectures are stubs.
 */
/* 本翻译单元是设备 kernel，tiling 辅助函数需要 __aicore__。 */
#define MLKEM_KERNEL_TU 1
#include "mlkem_ascend950_batch_math_constants.hpp"
#include "kernel_operator.h"
#include "mlkem_flow_tiling.hpp"
#include "mlkem_ascend950_batch_ntt_coeff_tables.hpp"
#include "pqc_sha3_tiling.hpp"
#include "pqc_keccak_vector_pipeline.hpp"
#include "mlkem_ascend950_batch_keccak_permutation.hpp"
#include "pqc_matrix_seed_init.hpp"
#include "mlkem_ascend950_batch_keccak_single_stream.hpp"
#include "pqc_matrix_poly_layout.hpp"
#include "mlkem_matrix_sample_grouped.hpp"
#include "mlkem_matrix_sample_vf.hpp"
// Keep scalar scheduling out of aggressive VF inlining/unrolling. Vector
// functions above remain optimized; this avoids CANN branch-range expansion.
#pragma clang optimize off
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
__aicore__ inline void MatrixBatchInitBuffers(
    AscendC::TPipe& pipe, AscendC::TBuf<AscendC::TPosition::VECCALC>& stateBuf,
    AscendC::TBuf<AscendC::TPosition::VECCALC>& tempBuf, AscendC::TBuf<AscendC::TPosition::VECCALC>& rcBuf,
    AscendC::TBuf<AscendC::TPosition::VECCALC>& seedBuf, AscendC::TBuf<AscendC::TPosition::VECCALC>& polyBuf,
    AscendC::TBuf<AscendC::TPosition::VECCALC>& cursorBuf, AscendC::TBuf<AscendC::TPosition::VECCALC>& transposeBuf,
    uint32_t transposeBytes)
{
    pipe.InitBuffer(stateBuf, 12800);
    pipe.InitBuffer(tempBuf, 3840 * 4); // Keccak scratch: 3200 state words plus 640 parity words
    pipe.InitBuffer(rcBuf, 512);
    pipe.InitBuffer(seedBuf, 1 ? 576 : 64);
    pipe.InitBuffer(polyBuf, ascend_pqc::kMatrixPolyWords * 4);
    pipe.InitBuffer(cursorBuf, 256);
    pipe.InitBuffer(transposeBuf, transposeBytes);
}
__aicore__ inline uint32_t MatrixBatchRemaining(
    uint32_t strategy, uint32_t active, AscendC::LocalTensor<uint32_t> cursor, AscendC::LocalTensor<uint32_t> temp)
{
    using namespace ascend_pqc;
    if (strategy & 4) {
        // The permutation scratch is dead until the next permutation.
        asc_vf_call<KemMatrixRemaining>(
            (__ubuf__ uint32_t*)cursor.GetPhyAddr(), (__ubuf__ uint32_t*)temp.GetPhyAddr(), active);
        AscendC::PipeBarrier<PIPE_ALL>();
        return temp.GetValue(0);
    }
    uint32_t remaining = 0;
#pragma nounroll
    for (uint32_t s = 0; s < active; ++s)
        if (cursor.GetValue(s) < 256)
            ++remaining;
    return remaining;
}
__aicore__ inline void MatrixBatchProcessGroup(
    GM_ADDR input, GM_ADDR matrix, PqcMlkemFlowTiling t, AscendC::LocalTensor<uint32_t> state,
    AscendC::LocalTensor<uint32_t> temp, AscendC::LocalTensor<uint32_t> rc, AscendC::LocalTensor<uint32_t> seed,
    AscendC::LocalTensor<uint32_t> poly, AscendC::LocalTensor<uint32_t> cursor, uint32_t group, uint32_t k, uint32_t per,
    uint32_t op, uint32_t stride, uint32_t tasks, uint32_t strategy, uint32_t seedOffset)
{
    using namespace ascend_pqc;
    using namespace pqc_mlkem_flow;
    const uint32_t start = group * 64, active = tasks - start < 64 ? tasks - start : 64;
    AscendC::Duplicate(state, 0U, 3200);
    AscendC::PipeBarrier<PIPE_ALL>();
    const uint32_t firstRequest = start / per, requestCount = (start % per + active + per - 1) / per;
#pragma nounroll
    for (uint32_t r = 0; r < requestCount; ++r) {
        AscendC::GlobalTensor<uint32_t> rho;
        const uint32_t req = firstRequest + r;
        const GM_ADDR origin = op == 0 ?
                                   matrix + uint64_t(t.batch) * MatrixStride(t.parameterSet) + uint64_t(req) * 32 :
                                   input + uint64_t(req) * stride + seedOffset;
        rho.SetGlobalBuffer((__gm__ uint32_t*)origin);
        AscendC::DataCopy(seed[r * 8], rho, 8);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    asc_vf_call<PqcMatrixSeedInit>(
        (__ubuf__ uint32_t*)state.GetPhyAddr(), (__ubuf__ uint32_t*)seed.GetPhyAddr(), start % per, per, k, active, true);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::Duplicate(cursor, 0U, 64);
    uint32_t remaining = active, rounds = 0;
    while (remaining) {
        AscendC::PipeBarrier<PIPE_ALL>();
        auto* a = (__ubuf__ uint32_t*)state.GetPhyAddr();
        auto* b = (__ubuf__ uint32_t*)temp.GetPhyAddr();
        auto* c = (__ubuf__ uint32_t*)rc.GetPhyAddr();
        PqcBatchPermutation(a, b, c);
        ++rounds;
        asc_vf_call<KemMatrixSampleGrouped>(a, (__ubuf__ uint32_t*)poly.GetPhyAddr(),
                                            (__ubuf__ uint32_t*)cursor.GetPhyAddr(), active);
        AscendC::PipeBarrier<PIPE_V>();
        // A 168-byte block contains at most 112 candidates. Two blocks
        // cannot complete 256 coefficients, independently of rejection.
        if ((strategy & 1) && rounds < 3)
            continue;
        AscendC::PipeBarrier<PIPE_ALL>();
        remaining = MatrixBatchRemaining(strategy, active, cursor, temp);
    }
    AscendC::GlobalTensor<int32_t> out;
    out.SetGlobalBuffer((__gm__ int32_t*)matrix + uint64_t(start) * 256);
    // Units are 32-byte blocks: copy 1024 B, skip the 32 B UB padding.
    AscendC::DataCopyParams cp{uint16_t(active), 32, 1, 0};
    AscendC::DataCopy(out, poly.ReinterpretCast<int32_t>(), cp);
    AscendC::PipeBarrier<PIPE_ALL>();
}
#endif
// Device entry: expand public matrix A for tiling.batch; blockDim is usually the physical AIV count.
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
    using namespace ascend_pqc;
    using namespace pqc_mlkem_flow;
    (void)tables;
    const uint32_t k = t.parameterSet == 512 ? 2 : t.parameterSet == 768 ? 3 : 4, per = k * k, op = t.operation & 255;
    const uint32_t stride = InputStride(t.parameterSet, op), tasks = t.batch * per, groups = (tasks + 63) / 64;
    const uint32_t strategy = 0 ? (uint32_t(t.blocks) >> 16) : 0;
    const uint32_t physicalBlocks =
        0 ? (uint32_t(t.blocks) & 65535U) : uint32_t(t.blocks);
    // Layout 3 is already stream-major; no transpose storage is accessed.
    const uint32_t transposeBytes = (3 == 3 && (strategy & 2)) ? 32 : 65536;
    const uint32_t seedOffset = op == 1 ? 64 + 384 * k : 384 * k + 384 * k;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> stateBuf, tempBuf, rcBuf, seedBuf, polyBuf, cursorBuf, transposeBuf,
        singleTableBuf;
    MatrixBatchInitBuffers(pipe, stateBuf, tempBuf, rcBuf, seedBuf, polyBuf, cursorBuf, transposeBuf, transposeBytes);
    auto state = stateBuf.Get<uint32_t>(), temp = tempBuf.Get<uint32_t>(), rc = rcBuf.Get<uint32_t>();

#pragma nounroll
    for (uint32_t r = 0; r < 24; ++r) {
        rc.SetValue(2 * r, uint32_t(sha3::RoundConstants[r]));
        rc.SetValue(2 * r + 1, uint32_t(sha3::RoundConstants[r] >> 32));
    }

#pragma nounroll
    for (uint32_t group = AscendC::GetBlockIdx(); group < groups; group += physicalBlocks)
        MatrixBatchProcessGroup(
            input, matrix, t, state, temp, rc, seedBuf.Get<uint32_t>(), polyBuf.Get<uint32_t>(),
            cursorBuf.Get<uint32_t>(), group, k, per, op, stride, tasks, strategy, seedOffset);
    AscendC::Duplicate(state, 0U, 3200);
    AscendC::Duplicate(temp, 0U, 3840);
    AscendC::Duplicate(seedBuf.Get<uint32_t>(), 0U, 1 ? 144 : 16);
    AscendC::Duplicate(polyBuf.Get<uint32_t>(), 0U, ascend_pqc::kMatrixPolyWords);
    AscendC::Duplicate(transposeBuf.Get<uint32_t>(), 0U, transposeBytes / 4);
    AscendC::PipeBarrier<PIPE_ALL>();
#endif
}
