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
#include "kernel_operator.h"
#include "../../../../math/pqc/op_host/tiling.hpp"
#include "../../../../primitives/keccak/op_host/pqc/sha3_tiling.hpp"
#include "../../../../primitives/keccak/op_kernel/pqc/keccak_vector.hpp"
#include "../../../../primitives/keccak/op_kernel/pqc/keccak_vector_pipeline.hpp"
#include "../../../../math/pqc/op_kernel/matrix_seed_init.hpp"
#include "../../../../math/pqc/op_kernel/matrix_poly_layout.hpp"
#include "../../../../math/pqc/op_kernel/matrix_sample_grouped.hpp"

#ifndef PQC_DSA_MATRIX_SAMPLE_GROUPED
#define PQC_DSA_MATRIX_SAMPLE_GROUPED 0
#endif

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace {
// Unpack 56 23-bit candidates across 64 independent SHAKE128 streams.
__simd_callee__ inline void ReadMatrixCandidate(
    __ubuf__ uint32_t* state, uint16_t pos, AscendC::Reg::RegTensor<uint32_t>& u, AscendC::Reg::MaskReg& mask)
{
    using namespace AscendC::Reg;
    RegTensor<uint32_t> a, b, v;
    LoadAlign(a, state + (pos / 4) * 64);
    const int16_t shift = (pos % 4) * 8;
    ShiftRights(u, a, shift, mask);
    if (shift > 8) {
        LoadAlign(b, state + (pos / 4 + 1) * 64);
        ShiftLefts(v, b, int16_t(32 - shift), mask);
        Or(u, u, v, mask);
    }
    Duplicate(v, 0x7fffffU);
    And(u, u, v, mask);
}
__simd_vf__ inline void MatrixCandidates(__ubuf__ uint32_t* state, __ubuf__ uint32_t* candidates)
{
    using namespace AscendC::Reg;
    MaskReg mask = CreateMask<uint32_t>();
    RegTensor<uint32_t> u;
#pragma nounroll
    for (uint16_t pos = 0; pos < 168; pos += 3) {
        ReadMatrixCandidate(state, pos, u, mask);
        StoreAlign(candidates + (pos / 3) * 64, u, mask);
    }
}

// Keep rejection cursors in a SIMD register. Accepted coefficients scatter to
// [coefficient][stream], so adjacent streams address adjacent UB banks.
__simd_vf__ inline void MatrixSampleVector(
    __ubuf__ uint32_t* state, __ubuf__ uint32_t* polynomials, __ubuf__ uint32_t* cursors, uint32_t active)
{
#if PQC_DSA_MATRIX_SAMPLE_GROUPED
    ascend_pqc::MatrixSampleGroupedBody<false>(state, polynomials, cursors, active);
#else
    using namespace AscendC::Reg;
    uint32_t n = active;
    MaskReg mask = UpdateMask<uint32_t>(n), valid, unfinished;
    RegTensor<uint32_t> u, count, stream, index, ones, zero, increment;
    LoadAlign(count, cursors);
    Arange((RegTensor<int32_t>&)stream, int32_t(0));
    Duplicate(ones, 1U);
    Duplicate(zero, 0U);
#pragma nounroll
    for (uint16_t pos = 0; pos < 168; pos += 3) {
        ReadMatrixCandidate(state, pos, u, mask);
        Compares<uint32_t, AscendC::CMPMODE::LT>(valid, u, 8380417U, mask);
        Compares<uint32_t, AscendC::CMPMODE::LT>(unfinished, count, 256U, mask);
        And(valid, valid, unfinished, mask);
        ascend_pqc::MatrixPolyIndex(index, count, stream, mask);
        Scatter(polynomials, u, index, valid);
        Select(increment, ones, zero, valid);
        Add(count, count, increment, mask);
    }
    StoreAlign(cursors, count, mask);
#endif
}

__simd_vf__ inline void MatrixTranspose(__ubuf__ uint32_t* source, __ubuf__ uint32_t* destination, uint32_t active)
{
    ascend_pqc::MatrixPolyTransposeBody(source, destination, active);
}
// Request-major public keys are gathered into word-major SHAKE states. Each
// SIMD element owns an independent request; the polynomial buffers are reused
// after matrix expansion so this stage adds no UB allocation.
__simd_vf__ inline void PublicKeyAbsorb(
    __ubuf__ uint32_t* state, __ubuf__ uint32_t* keys, __ubuf__ uint32_t* second, uint32_t split, uint32_t words,
    uint32_t block, uint32_t active)
{
    using namespace AscendC::Reg;
    uint32_t count = active;
    MaskReg mask = UpdateMask<uint32_t>(count), firstMask, secondMask;
    RegTensor<uint32_t> lane, index, other, stride, value, a, padding, v;
    Arange((RegTensor<int32_t>&)lane, int32_t(0));
    Duplicate(stride, words);
    Mul(index, lane, stride, mask);
    Compares<uint32_t, AscendC::CMPMODE::LT>(firstMask, lane, split, mask);
    Compares<uint32_t, AscendC::CMPMODE::GE>(secondMask, lane, split, mask);
    Adds(other, lane, uint32_t(0) - split, mask);
    Mul(other, other, stride, mask);
    const uint32_t remaining = words - block * 34, used = remaining < 34 ? remaining : 34;
#pragma nounroll
    for (uint16_t word = 0; word < 34; ++word) {
        Duplicate(value, 0U);
        if (word < used) {
            Adds(stride, index, uint32_t(block * 34 + word), mask);
            Gather(value, keys, stride, firstMask);
            Adds(stride, other, uint32_t(block * 34 + word), mask);
            Gather(v, second, stride, secondMask);
            Or(value, value, v, mask);
        }
        if (used < 34 && word == used)
            Duplicate(value, 0x1fU);
        if (used < 34 && word == 33) {
            Duplicate(padding, 0x80000000U);
            Xor(value, value, padding, mask);
        }
        LoadAlign(a, state + word * 64);
        Xor(a, a, value, mask);
        StoreAlign(state + word * 64, a, mask);
    }
}
__simd_vf__ inline void PublicKeyDigest(__ubuf__ uint32_t* state, __ubuf__ uint32_t* digest, uint32_t active)
{
    using namespace AscendC::Reg;
    uint32_t count = 16;
    MaskReg mask = UpdateMask<uint32_t>(count);
    RegTensor<uint32_t> lane, index, value, target;
    Arange((RegTensor<int32_t>&)lane, int32_t(0));
    ShiftLefts(index, lane, int16_t(6), mask);
#pragma nounroll
    for (uint16_t stream = 0; stream < active; ++stream) {
        Adds(target, index, uint32_t(stream), mask);
        Gather(value, state, target, mask);
        Adds(target, lane, uint32_t(stream * 16), mask);
        Scatter(digest, value, target, mask);
    }
}

} // namespace
#endif
