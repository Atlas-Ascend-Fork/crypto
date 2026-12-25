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
 * ML-KEM fused matrix-row dot product (NTT-domain basemul accumulate) as an AIV register VF.
 *
 * Caller: mlkem_fast_operators.hpp::tryMatrixProduct (1).
 * Semantics: for a fixed row, compute
 *   out[i] = Σ_{col=0..k-1} BaseMul( A[row,col] , v[col] )
 * where BaseMul is the ML-KEM NTT-domain quadratic multiply of (even,odd) coefficient pairs:
 *   (a0 + a1·X)(b0 + b1·X) = (a0·b0 + a1·b1·ζ) + (a0·b1 + a1·b0)·X
 * zeta comes from roots (NTT roots / gamma already laid out by coefficient pair).
 *
 * Layout (matches tiling / matrix batch kernels):
 *   - each polynomial has 256 int32 coefficients; this kernel does not split [0..127] even and [128..] as halves;
 *     this kernel gathers pairs with i=2*t, j=2*t+1 (matching basemul (a0,a1)).
 *   - matrix polynomials are addressed row-major or transposed: transpose ? (col*k+row) : (row*k+col).
 *   - vector is a length-k polynomial array, 256 coefficients each.
 *
 * Template Mode = 0:
 *   - 0: after multiply/accumulate use MlKemDivideReg (exact quotient/remainder for wider intermediates)
 *   - otherwise: use MlKemRemainderReg (remainder only, faster)
 *   - 2: cross term uses (a0+a1)*(b0+b1)-a0*b0-a1*b1, saving one Mul (Karatsuba-style)
 *
 * Numeric range: for k<=4 the unreduced sum is < 8*q*q < 2^31, so the reciprocal estimate is low by at most 1.
 * Compiled only for __NPU_ARCH__==3510 (950); reduction primitives live in mlkem_codec_vf.hpp / basemul_vf.hpp.
 */
#pragma once
#include "mlkem_matrix_dot_vf_body.hpp"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace ascend_pqc {

// At k<=4 both unreduced sums are below 8*q*q < 2^31. The reciprocal
// quotient is low by at most one throughout this wider nonnegative interval.
template <uint32_t Mode = 0>
__simd_vf__ inline void MlKemMatrixDotVF(
    __ubuf__ int32_t* out, __ubuf__ int32_t* matrix, __ubuf__ int32_t* vector, __ubuf__ int32_t* roots, uint32_t k,
    uint32_t row, bool transpose)
{
    MlKemMatrixDotStridedVF<Mode, 256>(out, matrix, vector, roots, k, row, transpose);
}

} // namespace ascend_pqc
#endif
