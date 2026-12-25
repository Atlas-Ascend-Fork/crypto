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
#include "fhe_u32_vector.h"
#include "ntt_representation_config.h"

namespace litefhe_u32_vec {

// Pack T uint32 values as four signed INT8 planes and sum their four digits.
// Scratch: words[4*T], sum[T], halves[4*T]. These and input/output are disjoint.
template <uint32_t T>
__aicore__ inline void pack_signed_bytes(
    AscendC::LocalTensor<int8_t> output, AscendC::LocalTensor<int32_t> sum, AscendC::LocalTensor<int32_t> input,
    AscendC::LocalTensor<int32_t> words, AscendC::LocalTensor<half> halves)
{
    using namespace AscendC;
    Duplicate(sum, int32_t(0), T);
    vector_barrier();
    for (uint32_t byte = 0; byte < 4; ++byte) {
        ShiftLeft(
            words.template ReinterpretCast<uint32_t>(), input.template ReinterpretCast<uint32_t>(),
            uint32_t(24 - 8 * byte), T);
        vector_barrier();
        ShiftRight(
            words.template ReinterpretCast<uint32_t>(), words.template ReinterpretCast<uint32_t>(), uint32_t(24), T);
        vector_barrier();
        Adds(words, words, int32_t(-128), T);
        vector_barrier();
        Add(sum, sum, words, T);
        Cast(halves, words, RoundMode::CAST_RINT, T);
        vector_barrier();
        Cast(output[byte * T], halves, RoundMode::CAST_RINT, T);
        vector_barrier();
    }
}

// Extract four signed balanced INT8 planes from an already-biased uint32 word.
template <uint32_t T>
__aicore__ inline void extract_biased_bytes(
    AscendC::LocalTensor<int8_t> output, AscendC::LocalTensor<int32_t> words, AscendC::LocalTensor<half> halves,
    AscendC::LocalTensor<int32_t> biased)
{
    using namespace AscendC;
    for (uint32_t b = 0; b < 3; ++b) {
        ShiftLeft(
            words[b * T].template ReinterpretCast<uint32_t>(), biased.template ReinterpretCast<uint32_t>(),
            uint32_t(24 - 8 * b), T);
    }
    ShiftRight(
        words[3 * T].template ReinterpretCast<uint32_t>(), biased.template ReinterpretCast<uint32_t>(), uint32_t(24),
        T);
    vector_barrier();
    for (uint32_t b = 0; b < 3; ++b) {
        ShiftRight(
            words[b * T].template ReinterpretCast<uint32_t>(), words[b * T].template ReinterpretCast<uint32_t>(),
            uint32_t(24), T);
    }
    vector_barrier();
    for (uint32_t b = 0; b < 4; ++b) {
        Adds(words[b * T], words[b * T], int32_t(-128), T);
    }
    vector_barrier();
    for (uint32_t b = 0; b < 4; ++b) {
        Cast(halves[b * T], words[b * T], RoundMode::CAST_RINT, T);
    }
    vector_barrier();
    for (uint32_t b = 0; b < 4; ++b) {
        Cast(output[b * T], halves[b * T], RoundMode::CAST_RINT, T);
    }
    vector_barrier();
}

// Canonical input < q < 2^31 is centered in [-q/2, q/2] and packed to four signed INT8 planes.
template <uint32_t T>
__aicore__ inline void pack_balanced_bytes(
    AscendC::LocalTensor<int8_t> output, AscendC::LocalTensor<int32_t> input, uint32_t q,
    AscendC::LocalTensor<int32_t> words, AscendC::LocalTensor<half> halves, AscendC::LocalTensor<int32_t> biased)
{
    using namespace AscendC;
    Adds(words, input, -int32_t(q / 2 + 1), T);
    vector_barrier();
    ShiftRight(words.template ReinterpretCast<uint32_t>(), words.template ReinterpretCast<uint32_t>(), uint32_t(31), T);
    vector_barrier();
    Adds(words, words, int32_t(-1), T);
    vector_barrier();
    Muls(words, words, int32_t(q), T);
    vector_barrier();
    Add(biased, input, words, T);
    vector_barrier();
    Adds(biased, biased, int32_t(0x80808080U), T);
    vector_barrier();
    extract_biased_bytes<T>(output, words, halves, biased);
}

} // namespace litefhe_u32_vec
