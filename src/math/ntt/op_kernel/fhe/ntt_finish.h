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
#include "common_u32.h"
#include "ntt_schedule.h"

#include "ntt_layout.h"

namespace turbofhe_npu {

__aicore__ inline bool make_ntt_scalar_params(uint32_t q, uint64_t mu, NttScalarParams& sp)
{
    if (q == 0U) {
        return false;
    }
    const uint64_t max_word = ~uint64_t(0);
    if (q <= 1U || q >= 0x80000000U || mu != max_word / q + (max_word % q == q - 1U)) {
        return false;
    }
    const uint32_t shift = 30U - uint32_t(__builtin_clz(q));
    const uint32_t inverseShift = (32U - shift) & 31U;
    const uint32_t u = uint32_t(mu >> (32U - shift));
    sp = {shift, inverseShift, u & 65535U, u >> 16, q, uint32_t(-q), 1U << 24, q - 65793U};
    return true;
}

template <uint32_t T, bool Middle>
__aicore__ inline void finish_ntt_scalar_fallback(
    AscendC::LocalTensor<int32_t> work, AscendC::LocalTensor<int32_t> cube, AscendC::LocalTensor<int32_t> columns,
    AscendC::LocalTensor<uint32_t> offsets, AscendC::LocalTensor<uint32_t> colOffsets,
    AscendC::LocalTensor<int32_t> correction, AscendC::LocalTensor<int32_t> invariants,
    AscendC::LocalTensor<int32_t> output, AscendC::LocalTensor<int32_t> weights, AscendC::LocalTensor<int32_t> shoups,
    uint32_t q, uint64_t mu)
{
    if constexpr (!ntt_signed_digits) {
        reconstruct_middle<T>(work, cube, columns, offsets, colOffsets, correction, invariants);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    auto values = output.template ReinterpretCast<uint32_t>();
    for (uint32_t i = 0; i < T; ++i) {
        uint64_t x = 0U;
        if constexpr (ntt_signed_digits) {
            int64_t sum = 0;
            for (uint32_t b = 0; b < 4; ++b) {
                const uint32_t index = ntt_byte_major ? b * T + i : 4U * i + b;
                sum += int64_t(cube.GetValue(index)) * (int64_t(1) << (8U * b));
            }
            x = uint64_t(sum + (int64_t(q) << 24));
        } else {
            auto lo = work[middle_lo_slot * T];
            auto hi = work[middle_hi_slot * T];
            x = uint32_t(lo.GetValue(i)) | (uint64_t(uint32_t(hi.GetValue(i))) << 32);
        }
        uint32_t value = reduce_u32_fast(x, q, mu);
        if constexpr (Middle) {
            value = mul_shoup_scalar(value, uint32_t(weights.GetValue(i)), uint32_t(shoups.GetValue(i)), q);
        }
        values.SetValue(i, value);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

// Live external inputs, persistent columns, work and output must be disjoint.
template <uint32_t T, bool Middle>
__aicore__ inline void finish_ntt(
    AscendC::LocalTensor<int32_t> work, AscendC::LocalTensor<int32_t> cube, AscendC::LocalTensor<int32_t> columns,
    AscendC::LocalTensor<uint32_t> offsets, AscendC::LocalTensor<uint32_t> colOffsets,
    AscendC::LocalTensor<int32_t> correction, AscendC::LocalTensor<int32_t> invariants,
    AscendC::LocalTensor<int32_t> output, AscendC::LocalTensor<int32_t> weights, AscendC::LocalTensor<int32_t> shoups,
    uint32_t q, uint64_t mu)
{
    NttScalarParams sp{};
    if (make_ntt_scalar_params(q, mu, sp)) {
        if constexpr (Middle) {
            ntt_finish_middle<T>(
                work, cube, columns, offsets, colOffsets, correction, invariants, output, weights, shoups, sp.shift,
                sp.inverseShift, sp.reciprocalLow, sp.reciprocalHigh, sp.prime, sp.negativePrime, sp.byteBias,
                sp.primeBiasHigh);
        } else {
            ntt_finish_plain<T>(
                work, cube, columns, offsets, colOffsets, correction, invariants, output, sp.shift, sp.inverseShift,
                sp.reciprocalLow, sp.reciprocalHigh, sp.prime, sp.negativePrime, sp.byteBias, sp.primeBiasHigh);
        }
        return;
    }
    finish_ntt_scalar_fallback<T, Middle>(
        work, cube, columns, offsets, colOffsets, correction, invariants, output, weights, shoups, q, mu);
}

} // namespace turbofhe_npu
