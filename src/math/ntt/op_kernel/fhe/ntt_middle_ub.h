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

constexpr uint32_t middle_ub_iq_bytes = 57344;
constexpr uint32_t middle_ub_oq_bytes = 8192;
constexpr uint32_t middle_ub_scratch_bytes = 108032;
constexpr uint32_t middle_ub_input[] = {0, 2048, 4096, 6144, 8192, 10240, 12288};
constexpr uint32_t middle_ub_work[] = {0,     2048,  4096,  6144,  8256,  10432, 12480,
                                       14592, 16640, 18688, 20736, 22784, 24896};
constexpr uint32_t middle_ub_bytes_offset = 0;

template <uint32_t T>
__aicore__ inline void middle_ub_p0(
    AscendC::LocalTensor<int32_t> work, AscendC::LocalTensor<int32_t> cube, AscendC::LocalTensor<int32_t> output,
    AscendC::LocalTensor<int32_t> shoups, const NttScalarParams& sp)
{
    AscendC::Adds(work[0], cube[0], int32_t(sp.byteBias), T);
    AscendC::Adds(work[2048], cube[2048], int32_t(sp.byteBias), T);
    AscendC::Adds(output, cube[4096], int32_t(sp.byteBias), T);
    AscendC::Adds(work[4096], cube[6144], int32_t(sp.primeBiasHigh), T);
    AscendC::ShiftLeft(
        work[6144].template ReinterpretCast<uint32_t>(), shoups.template ReinterpretCast<uint32_t>(), uint32_t(16), T);
    AscendC::ShiftRight(
        work[8256].template ReinterpretCast<uint32_t>(), shoups.template ReinterpretCast<uint32_t>(), uint32_t(16), T);
    litefhe_u32_vec::vector_barrier();
    AscendC::ShiftRight(
        work[10432].template ReinterpretCast<uint32_t>(), work[0].template ReinterpretCast<uint32_t>(), uint32_t(8), T);
    AscendC::ShiftLeft(
        work[12480].template ReinterpretCast<uint32_t>(), work[0].template ReinterpretCast<uint32_t>(), uint32_t(24),
        T);
    AscendC::ShiftRight(
        work[6144].template ReinterpretCast<uint32_t>(), work[6144].template ReinterpretCast<uint32_t>(), uint32_t(16),
        T);
    litefhe_u32_vec::vector_barrier();
    AscendC::Add(work[2048], work[2048], work[10432], T);
    AscendC::ShiftRight(
        work[12480].template ReinterpretCast<uint32_t>(), work[12480].template ReinterpretCast<uint32_t>(),
        uint32_t(24), T);
    litefhe_u32_vec::vector_barrier();
}

template <uint32_t T>
__aicore__ inline void middle_ub_p1(
    AscendC::LocalTensor<int32_t> work, AscendC::LocalTensor<int32_t> output, const NttScalarParams& sp)
{
    AscendC::ShiftRight(
        work[0].template ReinterpretCast<uint32_t>(), work[2048].template ReinterpretCast<uint32_t>(), uint32_t(8), T);
    AscendC::ShiftLeft(
        work[10432].template ReinterpretCast<uint32_t>(), work[2048].template ReinterpretCast<uint32_t>(), uint32_t(24),
        T);
    litefhe_u32_vec::vector_barrier();
    AscendC::Add(output, output, work[0], T);
    AscendC::ShiftRight(
        work[10432].template ReinterpretCast<uint32_t>(), work[10432].template ReinterpretCast<uint32_t>(),
        uint32_t(16), T);
    litefhe_u32_vec::vector_barrier();
    AscendC::ShiftRight(
        work[0].template ReinterpretCast<uint32_t>(), output.template ReinterpretCast<uint32_t>(), uint32_t(8), T);
    AscendC::ShiftLeft(
        work[2048].template ReinterpretCast<uint32_t>(), output.template ReinterpretCast<uint32_t>(), uint32_t(24), T);
    AscendC::Add(work[12480], work[12480], work[10432], T);
    litefhe_u32_vec::vector_barrier();
    AscendC::Add(work[4096], work[4096], work[0], T);
    AscendC::ShiftRight(
        work[2048].template ReinterpretCast<uint32_t>(), work[2048].template ReinterpretCast<uint32_t>(), uint32_t(8),
        T);
    litefhe_u32_vec::vector_barrier();
    AscendC::ShiftLeft(
        work[0].template ReinterpretCast<uint32_t>(), work[4096].template ReinterpretCast<uint32_t>(), uint32_t(24), T);
    AscendC::ShiftRight(
        output.template ReinterpretCast<uint32_t>(), work[4096].template ReinterpretCast<uint32_t>(), uint32_t(8), T);
    litefhe_u32_vec::vector_barrier();
    AscendC::Add(work[2048], work[2048], work[0], T);
    AscendC::ShiftLeft(
        output.template ReinterpretCast<uint32_t>(), output.template ReinterpretCast<uint32_t>(),
        uint32_t(sp.inverseShift), T);
    litefhe_u32_vec::vector_barrier();
}

template <uint32_t T>
__aicore__ inline void middle_ub_p2(
    AscendC::LocalTensor<int32_t> work, AscendC::LocalTensor<int32_t> output, const NttScalarParams& sp)
{
    AscendC::Add(work[12480], work[12480], work[2048], T);
    litefhe_u32_vec::vector_barrier();
    AscendC::ShiftRight(
        work[0].template ReinterpretCast<uint32_t>(), work[12480].template ReinterpretCast<uint32_t>(),
        uint32_t(sp.shift), T);
    litefhe_u32_vec::vector_barrier();
    AscendC::Add(work[0], work[0], output, T);
    litefhe_u32_vec::vector_barrier();
    AscendC::ShiftLeft(
        work[2048].template ReinterpretCast<uint32_t>(), work[0].template ReinterpretCast<uint32_t>(), uint32_t(16), T);
    AscendC::ShiftRight(
        output.template ReinterpretCast<uint32_t>(), work[0].template ReinterpretCast<uint32_t>(), uint32_t(16), T);
    litefhe_u32_vec::vector_barrier();
    AscendC::ShiftRight(
        work[2048].template ReinterpretCast<uint32_t>(), work[2048].template ReinterpretCast<uint32_t>(), uint32_t(16),
        T);
    AscendC::Muls(work[0], output, int32_t(sp.reciprocalLow), T);
    AscendC::Muls(work[4096], output, int32_t(sp.reciprocalHigh), T);
    litefhe_u32_vec::vector_barrier();
    AscendC::Muls(output, work[2048], int32_t(sp.reciprocalLow), T);
    AscendC::Muls(work[10432], work[2048], int32_t(sp.reciprocalHigh), T);
    litefhe_u32_vec::vector_barrier();
    AscendC::ShiftRight(
        output.template ReinterpretCast<uint32_t>(), output.template ReinterpretCast<uint32_t>(), uint32_t(16), T);
    AscendC::Add(work[10432], work[10432], work[0], T);
    litefhe_u32_vec::vector_barrier();
}

template <uint32_t T>
__aicore__ inline void middle_ub_p3(
    AscendC::LocalTensor<int32_t> work, AscendC::LocalTensor<int32_t> output, AscendC::LocalTensor<int32_t> weights,
    const NttScalarParams& sp)
{
    AscendC::Add(work[10432], work[10432], output, T);
    litefhe_u32_vec::vector_barrier();
    AscendC::ShiftRight(
        work[10432].template ReinterpretCast<uint32_t>(), work[10432].template ReinterpretCast<uint32_t>(),
        uint32_t(16), T);
    litefhe_u32_vec::vector_barrier();
    AscendC::Add(work[4096], work[4096], work[10432], T);
    litefhe_u32_vec::vector_barrier();
    AscendC::Muls(work[4096], work[4096], int32_t(sp.prime), T);
    litefhe_u32_vec::vector_barrier();
    AscendC::Sub(work[12480], work[12480], work[4096], T);
    litefhe_u32_vec::vector_barrier();
    AscendC::ShiftLeft(
        work[0].template ReinterpretCast<uint32_t>(), work[12480].template ReinterpretCast<uint32_t>(), uint32_t(16),
        T);
    AscendC::ShiftRight(
        work[2048].template ReinterpretCast<uint32_t>(), work[12480].template ReinterpretCast<uint32_t>(), uint32_t(16),
        T);
    AscendC::Mul(output, work[12480], weights, T);
    litefhe_u32_vec::vector_barrier();
    AscendC::ShiftRight(
        work[0].template ReinterpretCast<uint32_t>(), work[0].template ReinterpretCast<uint32_t>(), uint32_t(16), T);
    AscendC::Mul(work[4096], work[2048], work[6144], T);
    AscendC::Mul(work[10432], work[2048], work[8256], T);
    litefhe_u32_vec::vector_barrier();
}

template <uint32_t T>
__aicore__ inline void middle_ub_p4(
    AscendC::LocalTensor<int32_t> work, AscendC::LocalTensor<int32_t> output, const NttScalarParams& sp)
{
    AscendC::Mul(work[6144], work[0], work[6144], T);
    AscendC::Mul(work[8256], work[0], work[8256], T);
    litefhe_u32_vec::vector_barrier();
    AscendC::ShiftRight(
        work[6144].template ReinterpretCast<uint32_t>(), work[6144].template ReinterpretCast<uint32_t>(), uint32_t(16),
        T);
    litefhe_u32_vec::vector_barrier();
    AscendC::Add(work[4096], work[4096], work[6144], T);
    litefhe_u32_vec::vector_barrier();
    AscendC::ShiftLeft(
        work[0].template ReinterpretCast<uint32_t>(), work[4096].template ReinterpretCast<uint32_t>(), uint32_t(16), T);
    AscendC::ShiftRight(
        work[2048].template ReinterpretCast<uint32_t>(), work[4096].template ReinterpretCast<uint32_t>(), uint32_t(16),
        T);
    litefhe_u32_vec::vector_barrier();
    AscendC::ShiftRight(
        work[0].template ReinterpretCast<uint32_t>(), work[0].template ReinterpretCast<uint32_t>(), uint32_t(16), T);
    AscendC::Add(work[10432], work[10432], work[2048], T);
    litefhe_u32_vec::vector_barrier();
    AscendC::Add(work[8256], work[8256], work[0], T);
    litefhe_u32_vec::vector_barrier();
    AscendC::ShiftRight(
        work[8256].template ReinterpretCast<uint32_t>(), work[8256].template ReinterpretCast<uint32_t>(), uint32_t(16),
        T);
    litefhe_u32_vec::vector_barrier();
    AscendC::Add(work[10432], work[10432], work[8256], T);
    litefhe_u32_vec::vector_barrier();
    AscendC::Muls(work[10432], work[10432], int32_t(sp.prime), T);
    litefhe_u32_vec::vector_barrier();
    AscendC::Sub(output, output, work[10432], T);
    litefhe_u32_vec::vector_barrier();
}

template <uint32_t T>
__aicore__ inline void middle_raw_arithmetic(
    AscendC::LocalTensor<int32_t> work, AscendC::LocalTensor<int32_t> cube, AscendC::LocalTensor<int32_t> output,
    AscendC::LocalTensor<int32_t> weights, AscendC::LocalTensor<int32_t> shoups, const NttScalarParams& sp)
{
    middle_ub_p0<T>(work, cube, output, shoups, sp);
    middle_ub_p1<T>(work, output, sp);
    middle_ub_p2<T>(work, output, sp);
    middle_ub_p3<T>(work, output, weights, sp);
    middle_ub_p4<T>(work, output, sp);
}

template <uint32_t T>
__aicore__ inline void finish_middle_ub(
    AscendC::LocalTensor<int32_t> work, AscendC::LocalTensor<int32_t> cube, AscendC::LocalTensor<int32_t> output,
    AscendC::LocalTensor<int32_t> weights, AscendC::LocalTensor<int32_t> shoups, uint32_t q, uint64_t mu)
{
    NttScalarParams sp{};
    if (make_ntt_scalar_params(q, mu, sp)) {
        middle_raw_arithmetic<T>(work, cube, output, weights, shoups, sp);
        ntt_canonicalize_u32<T>(output, work[0], sp);
        return;
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    auto values = output.template ReinterpretCast<uint32_t>();
    for (uint32_t i = 0; i < T; ++i) {
        int64_t sum = 0;
        for (uint32_t b = 0; b < 4; ++b) {
            sum += int64_t(cube.GetValue(middle_ub_input[b] + i)) * (int64_t(1) << (8U * b));
        }
        uint32_t value = reduce_u32_fast(uint64_t(sum + (int64_t(q) << 24)), q, mu);
        value = mul_shoup_scalar(value, uint32_t(weights.GetValue(i)), uint32_t(shoups.GetValue(i)), q);
        values.SetValue(i, value);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

} // namespace turbofhe_npu
