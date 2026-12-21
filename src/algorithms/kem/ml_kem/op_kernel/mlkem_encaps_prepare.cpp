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

#define PQC_ENCAPS_FN __aicore__ inline

#include "../op_host/mlkem_flow_tiling.hpp"

#include "../op_host/mlkem_encaps_noise_tiling.hpp"

#include "../../../../primitives/keccak/op_host/pqc/sha3_tiling.hpp"

#include "../../../../primitives/keccak/op_kernel/pqc/batch_permutation.hpp"

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510

namespace {

__simd_vf__ inline void EncapsGInit(__ubuf__ uint32_t* state, __ubuf__ uint32_t* dense, uint32_t active)
{
    using namespace AscendC::Reg;
    uint32_t n = active;
    MaskReg mask = UpdateMask<uint32_t>(n);

    RegTensor<uint32_t> lane, index, target, value;

    Arange((RegTensor<int32_t>&)lane, int32_t(0));
    ShiftLefts(index, lane, int16_t(4), mask);

#pragma nounroll

    for (uint16_t word = 0; word < 16; ++word) {
        Adds(target, index, uint32_t(word), mask);

        Gather(value, dense, target, mask);
        StoreAlign(state + word * 64, value, mask);
    }

    Duplicate(value, 6U);
    StoreAlign(state + 16 * 64, value, mask);

    Duplicate(value, 0x80000000U);
    StoreAlign(state + 17 * 64, value, mask);
}

__simd_vf__ inline void EncapsGDigest(__ubuf__ uint32_t* state, __ubuf__ uint32_t* dense, uint32_t active)
{
    using namespace AscendC::Reg;
    uint32_t n = active;
    MaskReg mask = UpdateMask<uint32_t>(n);

    RegTensor<uint32_t> lane, index, target, value;

    Arange((RegTensor<int32_t>&)lane, int32_t(0));
    ShiftLefts(index, lane, int16_t(4), mask);

#pragma nounroll

    for (uint16_t word = 0; word < 16; ++word) {
        LoadAlign(value, state + word * 64);

        Adds(target, index, uint32_t(word), mask);
        Scatter(dense, value, target, mask);
    }
}

using namespace AscendC;
__aicore__ inline void LoadEncapsulationSeeds(
    GM_ADDR input, GM_ADDR matrix, PqcMlkemEncapsNoiseTiling t, uint32_t start, uint32_t active, uint32_t stride,
    LocalTensor<uint32_t> state, LocalTensor<uint32_t> dense)
{
    Duplicate(state, 0U, 3200);
    Duplicate(dense, 0U, 1024);
    PipeBarrier<PIPE_ALL>();

#pragma nounroll

    for (uint32_t lane = 0; lane < active; ++lane) {
        GlobalTensor<uint32_t> src;

        // coins is the current message m, not H(m); Hpk was produced this call.

        src.SetGlobalBuffer((__gm__ uint32_t*)(input + uint64_t(start + lane) * stride));

        DataCopy(dense[lane * 16], src, 8);

        src.SetGlobalBuffer((__gm__ uint32_t*)(matrix +
                                               uint64_t(t.batch) *

                                                   pqc_mlkem_flow::MatrixStride(t.parameter) +
                                               uint64_t(start + lane) * 32));

        DataCopy(dense[lane * 16 + 8], src, 8);
    }

    PipeBarrier<PIPE_ALL>();
}
} // namespace

#endif

#pragma clang optimize off

extern "C" __global__ __aicore__ void mlkem_encaps_prepare(
    GM_ADDR input, GM_ADDR matrix,

    GM_ADDR cache, PqcMlkemEncapsNoiseTiling t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510

    if ASCEND_IS_AIC {
        return;
    }

    if (!pqc_mlkem_encnoise::Valid(t))
        return;

    using namespace AscendC;

    TPipe pipe;
    TBuf<TPosition::VECCALC> sb, tb, cb, ib;

    pipe.InitBuffer(sb, 12800);
    pipe.InitBuffer(tb, PQC_BATCH_TEMP_WORDS * 4);

    pipe.InitBuffer(cb, 512);
    pipe.InitBuffer(ib, 4096);

    auto state = sb.Get<uint32_t>(), temp = tb.Get<uint32_t>(), rc = cb.Get<uint32_t>(), dense = ib.Get<uint32_t>();

    ascend_pqc::InitBatchRoundConstants(rc);

    const uint32_t groups = (t.batch + 63) / 64, stride = pqc_mlkem_flow::InputStride(t.parameter, 1);

#pragma nounroll

    for (uint32_t group = GetBlockIdx(); group < groups; group += t.blocks) {
        const uint32_t start = group * 64, active = t.batch - start < 64 ? t.batch - start : 64;

        LoadEncapsulationSeeds(input, matrix, t, start, active, stride, state, dense);

        asc_vf_call<EncapsGInit>(
            (__ubuf__ uint32_t*)state.GetPhyAddr(),

            (__ubuf__ uint32_t*)dense.GetPhyAddr(), active);
        PipeBarrier<PIPE_ALL>();

        PqcBatchPermutation(
            (__ubuf__ uint32_t*)state.GetPhyAddr(),

            (__ubuf__ uint32_t*)temp.GetPhyAddr(), (__ubuf__ uint32_t*)rc.GetPhyAddr());

        PipeBarrier<PIPE_ALL>();
        asc_vf_call<EncapsGDigest>(
            (__ubuf__ uint32_t*)state.GetPhyAddr(),

            (__ubuf__ uint32_t*)dense.GetPhyAddr(), active);
        PipeBarrier<PIPE_ALL>();

        GlobalTensor<uint32_t> out;
        out.SetGlobalBuffer((__gm__ uint32_t*)(cache + t.krOffset + uint64_t(start) * 64));

        DataCopy(out, dense, active * 16);
        PipeBarrier<PIPE_ALL>();
    }

    Duplicate(state, 0U, 3200);
    Duplicate(temp, 0U, PQC_BATCH_TEMP_WORDS);

    Duplicate(dense, 0U, 1024);
    Duplicate(rc, 0U, 128);
    PipeBarrier<PIPE_ALL>();

#endif
}
