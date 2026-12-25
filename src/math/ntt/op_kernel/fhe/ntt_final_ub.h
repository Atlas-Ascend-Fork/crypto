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
#include "ntt_finish.h"

namespace turbofhe_npu {

template <bool Rescale>
struct FinishUB;

template <>
struct FinishUB<false> {
    static constexpr uint32_t iq_bytes = 49152;
    static constexpr uint32_t oq_bytes = 8192;
    static constexpr uint32_t scratch_bytes = 99328;
    static constexpr uint32_t output_offset = 0;
    static constexpr uint32_t input[] = {0, 2048, 4096, 6144, 8192, 10240};
    static constexpr uint32_t work[] = {64, 2176, 4224, 6272, 8384, 10496, 12544, 14592, 16640, 18688, 20736, 22784};
};

template <uint32_t T>
__aicore__ inline void final_ub_plain_p0(
    AscendC::LocalTensor<int32_t> work, AscendC::LocalTensor<int32_t> cube, AscendC::LocalTensor<int32_t> output,
    const NttScalarParams& sp)
{
    AscendC::Adds(work[64], cube[0], int32_t(sp.byteBias), T);
    AscendC::Adds(work[2176], cube[2048], int32_t(sp.byteBias), T);
    AscendC::Adds(work[4224], cube[4096], int32_t(sp.byteBias), T);
    AscendC::Adds(work[6272], cube[6144], int32_t(sp.primeBiasHigh), T);
    litefhe_u32_vec::vector_barrier();
    AscendC::ShiftRight(
        work[8384].template ReinterpretCast<uint32_t>(), work[64].template ReinterpretCast<uint32_t>(), uint32_t(8), T);
    AscendC::ShiftLeft(
        output.template ReinterpretCast<uint32_t>(), work[64].template ReinterpretCast<uint32_t>(), uint32_t(24), T);
    litefhe_u32_vec::vector_barrier();
    AscendC::Add(work[2176], work[2176], work[8384], T);
    AscendC::ShiftRight(
        output.template ReinterpretCast<uint32_t>(), output.template ReinterpretCast<uint32_t>(), uint32_t(24), T);
    litefhe_u32_vec::vector_barrier();
    AscendC::ShiftRight(
        work[64].template ReinterpretCast<uint32_t>(), work[2176].template ReinterpretCast<uint32_t>(), uint32_t(8), T);
    AscendC::ShiftLeft(
        work[8384].template ReinterpretCast<uint32_t>(), work[2176].template ReinterpretCast<uint32_t>(), uint32_t(24),
        T);
    litefhe_u32_vec::vector_barrier();
    AscendC::Add(work[4224], work[4224], work[64], T);
    AscendC::ShiftRight(
        work[8384].template ReinterpretCast<uint32_t>(), work[8384].template ReinterpretCast<uint32_t>(), uint32_t(16),
        T);
    litefhe_u32_vec::vector_barrier();
}

template <uint32_t T>
__aicore__ inline void final_ub_plain_p1(
    AscendC::LocalTensor<int32_t> work, AscendC::LocalTensor<int32_t> output, const NttScalarParams& sp)
{
    AscendC::ShiftRight(
        work[64].template ReinterpretCast<uint32_t>(), work[4224].template ReinterpretCast<uint32_t>(), uint32_t(8), T);
    AscendC::ShiftLeft(
        work[2176].template ReinterpretCast<uint32_t>(), work[4224].template ReinterpretCast<uint32_t>(), uint32_t(24),
        T);
    AscendC::Add(output, output, work[8384], T);
    litefhe_u32_vec::vector_barrier();
    AscendC::Add(work[6272], work[6272], work[64], T);
    AscendC::ShiftRight(
        work[2176].template ReinterpretCast<uint32_t>(), work[2176].template ReinterpretCast<uint32_t>(), uint32_t(8),
        T);
    litefhe_u32_vec::vector_barrier();
    AscendC::ShiftLeft(
        work[64].template ReinterpretCast<uint32_t>(), work[6272].template ReinterpretCast<uint32_t>(), uint32_t(24),
        T);
    AscendC::ShiftRight(
        work[4224].template ReinterpretCast<uint32_t>(), work[6272].template ReinterpretCast<uint32_t>(), uint32_t(8),
        T);
    litefhe_u32_vec::vector_barrier();
    AscendC::Add(work[2176], work[2176], work[64], T);
    AscendC::ShiftLeft(
        work[4224].template ReinterpretCast<uint32_t>(), work[4224].template ReinterpretCast<uint32_t>(),
        uint32_t(sp.inverseShift), T);
    litefhe_u32_vec::vector_barrier();
    AscendC::Add(output, output, work[2176], T);
    litefhe_u32_vec::vector_barrier();
}

template <uint32_t T>
__aicore__ inline void final_ub_plain_p2(
    AscendC::LocalTensor<int32_t> work, AscendC::LocalTensor<int32_t> output, const NttScalarParams& sp)
{
    AscendC::ShiftRight(
        work[64].template ReinterpretCast<uint32_t>(), output.template ReinterpretCast<uint32_t>(), uint32_t(sp.shift),
        T);
    litefhe_u32_vec::vector_barrier();
    AscendC::Add(work[64], work[64], work[4224], T);
    litefhe_u32_vec::vector_barrier();
    AscendC::ShiftLeft(
        work[2176].template ReinterpretCast<uint32_t>(), work[64].template ReinterpretCast<uint32_t>(), uint32_t(16),
        T);
    AscendC::ShiftRight(
        work[4224].template ReinterpretCast<uint32_t>(), work[64].template ReinterpretCast<uint32_t>(), uint32_t(16),
        T);
    litefhe_u32_vec::vector_barrier();
    AscendC::ShiftRight(
        work[2176].template ReinterpretCast<uint32_t>(), work[2176].template ReinterpretCast<uint32_t>(), uint32_t(16),
        T);
    AscendC::Muls(work[64], work[4224], int32_t(sp.reciprocalLow), T);
    AscendC::Muls(work[6272], work[4224], int32_t(sp.reciprocalHigh), T);
    litefhe_u32_vec::vector_barrier();
    AscendC::Muls(work[4224], work[2176], int32_t(sp.reciprocalLow), T);
    AscendC::Muls(work[8384], work[2176], int32_t(sp.reciprocalHigh), T);
    litefhe_u32_vec::vector_barrier();
}

template <uint32_t T>
__aicore__ inline void final_ub_plain_p3(
    AscendC::LocalTensor<int32_t> work, AscendC::LocalTensor<int32_t> output, const NttScalarParams& sp)
{
    AscendC::ShiftRight(
        work[4224].template ReinterpretCast<uint32_t>(), work[4224].template ReinterpretCast<uint32_t>(), uint32_t(16),
        T);
    AscendC::Add(work[8384], work[8384], work[64], T);
    litefhe_u32_vec::vector_barrier();
    AscendC::Add(work[8384], work[8384], work[4224], T);
    litefhe_u32_vec::vector_barrier();
    AscendC::ShiftRight(
        work[8384].template ReinterpretCast<uint32_t>(), work[8384].template ReinterpretCast<uint32_t>(), uint32_t(16),
        T);
    litefhe_u32_vec::vector_barrier();
    AscendC::Add(work[6272], work[6272], work[8384], T);
    litefhe_u32_vec::vector_barrier();
    AscendC::Muls(work[6272], work[6272], int32_t(sp.prime), T);
    litefhe_u32_vec::vector_barrier();
    AscendC::Sub(output, output, work[6272], T);
    litefhe_u32_vec::vector_barrier();
    ntt_canonicalize_u32<T>(output, work[64], sp);
}

template <uint32_t T>
__aicore__ inline void finish_final_ub(
    AscendC::LocalTensor<int32_t> work, AscendC::LocalTensor<int32_t> cube, AscendC::LocalTensor<int32_t> output,
    uint32_t q, uint64_t mu)
{
    NttScalarParams sp{};
    if (make_ntt_scalar_params(q, mu, sp)) {
        final_ub_plain_p0<T>(work, cube, output, sp);
        final_ub_plain_p1<T>(work, output, sp);
        final_ub_plain_p2<T>(work, output, sp);
        final_ub_plain_p3<T>(work, output, sp);
        return;
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    auto values = output.template ReinterpretCast<uint32_t>();
    for (uint32_t i = 0; i < T; ++i) {
        int64_t sum = 0;
        for (uint32_t b = 0; b < 4; ++b) {
            sum += int64_t(cube.GetValue(FinishUB<false>::input[b] + i)) * (int64_t(1) << (8U * b));
        }
        values.SetValue(i, reduce_u32_fast(uint64_t(sum + (int64_t(q) << 24)), q, mu));
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

} // namespace turbofhe_npu
