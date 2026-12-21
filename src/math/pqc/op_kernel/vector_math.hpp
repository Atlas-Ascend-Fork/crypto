/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ASCEND_PQC_VECTOR_MATH_HPP
#define ASCEND_PQC_VECTOR_MATH_HPP

#include "kernel_operator.h"
#include "mldsa_arithmetic_vf.hpp"

namespace ascend_pqc {

using AscendC::LocalTensor;

constexpr int32_t kMlKemModulus = 3329;
constexpr int32_t kMlDsaModulus = 8380417;
constexpr int32_t kMlDsaInverseDegree = 8347681;

// Operations issued to the same vector pipeline retire in program order.
// Cross-pipe dependencies (DataCopy/Gather versus vector arithmetic) retain
// explicit barriers at their call sites; inserting PIPE_ALL after every
// arithmetic instruction serializes the vector pipeline and is unnecessary.
__aicore__ inline void MlDsaVectorFence() {}

// Map x from (-q,q) to [0,q).  Arithmetic right shift produces either zero
// or -1, so the correction is branch-free for every SIMD element.
__aicore__ inline void AddModulusIfNegative(
    LocalTensor<int32_t> x, LocalTensor<int32_t> scratch, LocalTensor<int32_t> auxiliary, int32_t q, uint32_t count)
{
    AscendC::ShiftRight(scratch, x, 31, count);
    if (q == kMlDsaModulus) {
        AscendC::ShiftLeft(auxiliary, scratch, 23, count);
        AscendC::Muls(scratch, scratch, 8191, count);
        AscendC::Sub(scratch, scratch, auxiliary, count);
    } else {
        AscendC::Muls(scratch, scratch, -q, count);
    }
    AscendC::Add(x, x, scratch, count);
}

// Map x from [0,2q) to [0,q) with one conditional subtraction expressed as
// an arithmetic mask, without a data-dependent branch.
__aicore__ inline void SubtractModulusIfNeeded(
    LocalTensor<int32_t> x, LocalTensor<int32_t> scratch, int32_t q, LocalTensor<int32_t> auxiliary, uint32_t count)
{
    if (q == kMlDsaModulus) {
        // For x in [0,2q), (x+8191)>>23 is exactly the predicate x>=q.
        // Materialize predicate*q using q=2^23-8191, avoiding a q tensor,
        // a subtract-and-restore path, and its sign-mask dependency chain.
        AscendC::Adds(scratch, x, 8191, count);
        AscendC::ShiftRight(scratch, scratch, 23, count);
        AscendC::ShiftLeft(auxiliary, scratch, 23, count);
        AscendC::Muls(scratch, scratch, 8191, count);
        AscendC::Sub(auxiliary, auxiliary, scratch, count);
        AscendC::Sub(x, x, auxiliary, count);
        return;
    } else {
        AscendC::Duplicate(auxiliary, q, count);
    }
    AscendC::Sub(x, x, auxiliary, count);
    AscendC::Muls(scratch, x, 1, count);
    AscendC::ShiftRight(scratch, scratch, 31, count);
    if (q == kMlDsaModulus) {
        AscendC::ShiftLeft(auxiliary, scratch, 23, count);
        AscendC::Muls(scratch, scratch, 8191, count);
        AscendC::Sub(scratch, scratch, auxiliary, count);
    } else {
        AscendC::Muls(scratch, scratch, -q, count);
    }
    AscendC::Add(x, x, scratch, count);
}

// Map x from (-q,2q) to its canonical representative in [0,q).
__aicore__ inline void CanonicalizeSigned(
    LocalTensor<int32_t> x, LocalTensor<int32_t> scratch, LocalTensor<int32_t> auxiliary, int32_t q, uint32_t count)
{
    AddModulusIfNegative(x, scratch, auxiliary, q, count);
    SubtractModulusIfNeeded(x, scratch, q, auxiliary, count);
}

// ML-DSA reduce32 specialized for q=2^23-8191. Callers keep |x| below 256q
// and within signed int32; the rounded 2^23 quotient leaves a value in
// (-q,q), after which one masked addition returns the canonical representative.
__aicore__ inline void MlDsaReduce32(
    LocalTensor<int32_t> x, LocalTensor<int32_t> scratch, LocalTensor<int32_t> auxiliary, uint32_t count)
{
    AscendC::Adds(scratch, x, 1 << 22, count);
    MlDsaVectorFence();
    AscendC::ShiftRight(scratch, scratch, 23, count);
    MlDsaVectorFence();
    AscendC::ShiftLeft(auxiliary, scratch, 23, count);
    MlDsaVectorFence();
    AscendC::Muls(scratch, scratch, 8191, count);
    MlDsaVectorFence();
    AscendC::Sub(auxiliary, auxiliary, scratch, count);
    MlDsaVectorFence();
    AscendC::Sub(x, x, auxiliary, count);
    MlDsaVectorFence();
    AddModulusIfNegative(x, scratch, auxiliary, kMlDsaModulus, count);
}

// Exact base-128 Horner multiplication with a lane-dependent multiplier.
// Every digit product and accumulator stays below INT32_MAX.
__aicore__ inline void MlDsaMulModVec(
    LocalTensor<int32_t> dst, LocalTensor<int32_t> src, LocalTensor<int32_t> rhs, LocalTensor<int32_t> term,
    LocalTensor<int32_t> scratch, uint32_t count)
{
    AscendC::Duplicate(dst, 0, count);
    for (int32_t shift = 21; shift >= 0; shift -= 7) {
        if (shift != 21) {
            AscendC::Muls(dst, dst, 128, count);
            MlDsaReduce32(dst, scratch, term, count);
        }
        if (shift == 0) {
            AscendC::Muls(term, rhs, 1, count);
        } else {
            AscendC::ShiftRight(term, rhs, shift, count);
        }
        AscendC::ShiftRight(scratch, term, 7, count);
        AscendC::ShiftLeft(scratch, scratch, 7, count);
        AscendC::Sub(term, term, scratch, count);
        AscendC::Mul(term, src, term, count);
        AscendC::Add(dst, dst, term, count);
        MlDsaReduce32(dst, scratch, term, count);
    }
}

__aicore__ inline void AddMod(
    LocalTensor<int32_t> dst, LocalTensor<int32_t> a, LocalTensor<int32_t> b, LocalTensor<int32_t> scratch,
    LocalTensor<int32_t> auxiliary, int32_t q, uint32_t count)
{
    AscendC::Add(dst, a, b, count);
    MlDsaVectorFence();
    SubtractModulusIfNeeded(dst, scratch, q, auxiliary, count);
}

__aicore__ inline void SubMod(
    LocalTensor<int32_t> dst, LocalTensor<int32_t> a, LocalTensor<int32_t> b, LocalTensor<int32_t> scratch,
    LocalTensor<int32_t> auxiliary, int32_t q, uint32_t count)
{
    AscendC::Sub(dst, a, b, count);
    MlDsaVectorFence();
    AddModulusIfNegative(dst, scratch, auxiliary, q, count);
}

// FIPS 203 MontgomeryReduce with R=2^16 and q^-1 mod R = 62209.
// All operations are int32; ShiftLeft+ShiftRight sign-extends the low 16 bits.
__aicore__ inline void MlKemMontgomeryReduce(LocalTensor<int32_t> x, LocalTensor<int32_t> scratch, uint32_t count)
{
    constexpr int32_t kQInvSigned = -3327; // 62209 interpreted as int16
    AscendC::Muls(scratch, x, kQInvSigned, count);
    AscendC::ShiftLeft(scratch, scratch, 16, count);
    AscendC::ShiftRight(scratch, scratch, 16, count);
    AscendC::Muls(scratch, scratch, kMlKemModulus, count);
    AscendC::Sub(x, x, scratch, count);
    AscendC::ShiftRight(x, x, 16, count);
}

__aicore__ inline void MlKemFqMul(
    LocalTensor<int32_t> dst, LocalTensor<int32_t> src, int32_t zeta, LocalTensor<int32_t> scratch, uint32_t count)
{
    AscendC::Muls(dst, src, zeta, count);
    MlKemMontgomeryReduce(dst, scratch, count);
}

__aicore__ inline void MlKemFqMulVec(
    LocalTensor<int32_t> dst, LocalTensor<int32_t> lhs, LocalTensor<int32_t> rhs, LocalTensor<int32_t> scratch,
    uint32_t count)
{
    AscendC::Mul(dst, lhs, rhs, count);
    MlKemMontgomeryReduce(dst, scratch, count);
}

// Centered Barrett reduction used by the FIPS 203 inverse transform and the
// fused K<=4 polyvec accumulator.  The largest input is bounded by 8q, so the
// 20159*x product remains within int32.
__aicore__ inline void MlKemBarrett(
    LocalTensor<int32_t> dst, LocalTensor<int32_t> src, LocalTensor<int32_t> scratch, uint32_t count)
{
    AscendC::Muls(scratch, src, 20159, count);
    AscendC::Adds(scratch, scratch, 1 << 25, count);
    AscendC::ShiftRight(scratch, scratch, 26, count);
    AscendC::Muls(scratch, scratch, kMlKemModulus, count);
    AscendC::Sub(dst, src, scratch, count);
}

// Scalar counterpart of the exact base-128 vector multiplication above.
__aicore__ inline void MlDsaMulMod(
    LocalTensor<int32_t> dst, LocalTensor<int32_t> src, int32_t rhs, LocalTensor<int32_t> term,
    LocalTensor<int32_t> scratch, uint32_t count)
{
    AscendC::Duplicate(dst, 0, count);
    for (int32_t shift = 21; shift >= 0; shift -= 7) {
        if (shift != 21) {
            AscendC::Muls(dst, dst, 128, count);
            MlDsaReduce32(dst, scratch, term, count);
        }
        const int32_t digit = (rhs >> shift) & 127;
        AscendC::Muls(term, src, digit, count);
        AscendC::Add(dst, dst, term, count);
        MlDsaReduce32(dst, scratch, term, count);
    }
}

// Optimized entry points preserve the legacy helpers for matched ablations.
__aicore__ inline void MlDsaMulModVecFast(
    LocalTensor<int32_t> dst, LocalTensor<int32_t> src, LocalTensor<int32_t> rhs, LocalTensor<int32_t> term,
    LocalTensor<int32_t> scratch, uint32_t count)
{
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    MlDsaArithmeticVF(
        (__ubuf__ int32_t*)dst.GetPhyAddr(), (__ubuf__ int32_t*)src.GetPhyAddr(), (__ubuf__ int32_t*)rhs.GetPhyAddr(),
        (__ubuf__ int32_t*)rhs.GetPhyAddr(), count, 0, 0);
#else
    MlDsaMulModVec(dst, src, rhs, term, scratch, count);
#endif
}
__aicore__ inline void MlDsaMulModFast(
    LocalTensor<int32_t> dst, LocalTensor<int32_t> src, int32_t rhs, LocalTensor<int32_t> term,
    LocalTensor<int32_t> scratch, uint32_t count)
{
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    MlDsaArithmeticVF(
        (__ubuf__ int32_t*)dst.GetPhyAddr(), (__ubuf__ int32_t*)src.GetPhyAddr(), (__ubuf__ int32_t*)src.GetPhyAddr(),
        (__ubuf__ int32_t*)src.GetPhyAddr(), count, 3, rhs);
#else
    MlDsaMulMod(dst, src, rhs, term, scratch, count);
#endif
}
} // namespace ascend_pqc

#endif
