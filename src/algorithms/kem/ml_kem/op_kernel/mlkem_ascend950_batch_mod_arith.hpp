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
 * Device-side generic vector math helpers (add/sub/mul/reduce inline).
 */
#ifndef CANN_CRYPTO_MLKEM_ASCEND950_BATCH_MOD_ARITH_HPP
#define CANN_CRYPTO_MLKEM_ASCEND950_BATCH_MOD_ARITH_HPP

#include "mlkem_ascend950_batch_math_constants.hpp"
#include "kernel_operator.h"

namespace ascend_pqc {

using AscendC::LocalTensor;

// Operations issued to the same vector pipeline retire in program order.
// Cross-pipe dependencies (DataCopy/Gather versus vector arithmetic) retain
// explicit barriers at their call sites; inserting PIPE_ALL after every
// arithmetic instruction serializes the vector pipeline and is unnecessary.
__aicore__ inline void MlKemVectorFence() {}

// Map x from (-q,q) to [0,q).  Arithmetic right shift produces either zero
// or -1, so the correction is branch-free for every SIMD element.
__aicore__ inline void AddModulusIfNegative(
    LocalTensor<int32_t> x, LocalTensor<int32_t> scratch, LocalTensor<int32_t> auxiliary, int32_t q, uint32_t count)
{
    AscendC::ShiftRight(scratch, x, 31, count);
    AscendC::Muls(scratch, scratch, -q, count);
    AscendC::Add(x, x, scratch, count);
}

// Map x from [0,2q) to [0,q) with one conditional subtraction expressed as
// an arithmetic mask, without a data-dependent branch.
__aicore__ inline void SubtractModulusIfNeeded(
    LocalTensor<int32_t> x, LocalTensor<int32_t> scratch, int32_t q, LocalTensor<int32_t> auxiliary, uint32_t count)
{
    AscendC::Duplicate(auxiliary, q, count);
    AscendC::Sub(x, x, auxiliary, count);
    AscendC::Muls(scratch, x, 1, count);
    AscendC::ShiftRight(scratch, scratch, 31, count);
    AscendC::Muls(scratch, scratch, -q, count);
    AscendC::Add(x, x, scratch, count);
}

// Map x from (-q,2q) to its canonical representative in [0,q).
__aicore__ inline void CanonicalizeSigned(
    LocalTensor<int32_t> x, LocalTensor<int32_t> scratch, LocalTensor<int32_t> auxiliary, int32_t q, uint32_t count)
{
    AddModulusIfNegative(x, scratch, auxiliary, q, count);
    SubtractModulusIfNeeded(x, scratch, q, auxiliary, count);
}

__aicore__ inline void AddMod(
    LocalTensor<int32_t> dst, LocalTensor<int32_t> a, LocalTensor<int32_t> b, LocalTensor<int32_t> scratch,
    LocalTensor<int32_t> auxiliary, int32_t q, uint32_t count)
{
    AscendC::Add(dst, a, b, count);
    MlKemVectorFence();
    SubtractModulusIfNeeded(dst, scratch, q, auxiliary, count);
}

__aicore__ inline void SubMod(
    LocalTensor<int32_t> dst, LocalTensor<int32_t> a, LocalTensor<int32_t> b, LocalTensor<int32_t> scratch,
    LocalTensor<int32_t> auxiliary, int32_t q, uint32_t count)
{
    AscendC::Sub(dst, a, b, count);
    MlKemVectorFence();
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
// kMlKemBarrettMu*x product remains within int32.
__aicore__ inline void MlKemBarrett(
    LocalTensor<int32_t> dst, LocalTensor<int32_t> src, LocalTensor<int32_t> scratch, uint32_t count)
{
    AscendC::Muls(scratch, src, kMlKemBarrettMu, count);
    AscendC::Adds(scratch, scratch, 1 << 25, count);
    AscendC::ShiftRight(scratch, scratch, 26, count);
    AscendC::Muls(scratch, scratch, kMlKemModulus, count);
    AscendC::Sub(dst, src, scratch, count);
}

} // namespace ascend_pqc

#endif
