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
 * Cube (AIC) small-kernel vector primitives (VF).
 *
 * Provides AIC-side __simd_vf__ implementations for the ML-KEM noise Cube path.
 */
#pragma once
#include "mlkem_ascend950_batch_math_constants.hpp"
#include "kernel_operator.h"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
__simd_callee__ inline void SmallSignedReduce(AscendC::Reg::RegTensor<int32_t>& a, uint32_t q, AscendC::Reg::MaskReg& m)
{
    using namespace AscendC::Reg;
    RegTensor<int32_t> c, h, l, r;
    Duplicate(c, kMlKemReciprocal32);
    Mull(l, h, a, c, m);
    Duplicate(c, kMlKemModulus);
    Mul(r, h, c, m);
    Sub(a, a, r, m);
    Duplicate(c, int32_t(q));
    ShiftRights(r, a, int16_t(31), m);
    And(r, r, c, m);
    Add(a, a, r, m);
    Sub(a, a, c, m);
    ShiftRights(r, a, int16_t(31), m);
    And(r, r, c, m);
    Add(a, a, r, m);
}
__simd_callee__ inline void SmallCenterDigit(
    AscendC::Reg::RegTensor<int32_t>& a, uint32_t digit, uint32_t q, int bias, AscendC::Reg::MaskReg& m)
{
    using namespace AscendC::Reg;
    RegTensor<int32_t> b, c, h;
    Adds(b, a, -int32_t(q / 2 + 1), m);
    ShiftRights(b, b, int16_t(31), m);
    Adds(b, b, int32_t(1), m);
    Duplicate(c, int32_t(q));
    Mul(b, b, c, m);
    Sub(a, a, b, m);
    Adds(a, a, int32_t(bias), m);
    ShiftRights(a, a, int16_t(6 * digit), m);
    if (digit < 3) {
        Adds(h, a, int32_t(32), m);
        ShiftRights(h, h, int16_t(6), m);
        ShiftLefts(h, h, int16_t(6), m);
        Sub(a, a, h, m);
    }
}
__simd_vf__ inline void SmallReconstruct(
    __ubuf__ int32_t* dst, __ubuf__ int32_t* low, __ubuf__ int32_t* high, uint32_t count, uint32_t q)
{
    using namespace AscendC::Reg;
    uint32_t remaining = count;
#pragma nounroll
    for (uint16_t off = 0; off < count; off += 64) {
        MaskReg m = UpdateMask<int32_t>(remaining);
        RegTensor<int32_t> a, b, c, h, l, r;
        LoadAlign(a, low + off);
        (void)high;
        // Signed reciprocal quotient; at most one correction on either
        // side for the <=1.3M small-coefficient accumulator.
        SmallSignedReduce(a, q, m);
        StoreAlign(dst + off, a, m);
    }
}
// Reconstruct a balanced digit and apply Horner before a single reduction.
// DSA: the unreduced digit is below 2^26 in magnitude; adding a canonical
// accumulator times 64 remains inside signed int32. The q=2^23-8191 fold
// leaves a value in (-q,2q), corrected exactly below. KEM stays below 2^24
// and uses the same signed reciprocal correction as the unfused path.
__simd_vf__ inline void SmallReconstructHorner(
    __ubuf__ int32_t* acc, __ubuf__ int32_t* low, __ubuf__ int32_t* high, uint32_t count, uint32_t q, bool multiply)
{
    using namespace AscendC::Reg;
    MaskReg m = CreateMask<int32_t>();
#pragma nounroll
    for (uint16_t off = 0; off < count; off += 64) {
        RegTensor<int32_t> a, b, c, h, l, r;
        LoadAlign(a, low + off);
        (void)high;
        if (multiply) {
            LoadAlign(b, acc + off);
            ShiftLefts(b, b, int16_t(6), m);
            Add(a, a, b, m);
        }
        SmallSignedReduce(a, q, m);
        StoreAlign(acc + off, a, m);
    }
}
__simd_vf__ inline void SmallDigit(
    __ubuf__ int32_t* dst, __ubuf__ int32_t* src, uint32_t count, uint32_t digit, uint32_t q)
{
    using namespace AscendC::Reg;
    MaskReg m = CreateMask<int32_t>();
    const int bias = digit == 3 ? 133152 : digit == 2 ? 2080 : digit == 1 ? 32 : 0;
#pragma nounroll
    for (uint16_t off = 0; off < count; off += 64) {
        RegTensor<int32_t> a, b, c, h;
        LoadAlign(a, src + off);
        SmallCenterDigit(a, digit, q, bias, m);
        StoreAlign(dst + off, a, m);
    }
}
// Gather directly in the L0A-native NZ order before centering/digit extraction.
// All indices depend only on the public tile shape. A subsequent exact integer
// to half cast writes the final packed buffer without a dense half temporary.
__simd_vf__ inline void SmallDigitPackNz(
    __ubuf__ int32_t* dstNz, __ubuf__ int32_t* srcDense, uint32_t rows, uint32_t n, uint32_t digit, uint32_t q)
{
    using namespace AscendC::Reg;
    MaskReg m = CreateMask<int32_t>();
    const uint32_t count = rows * n;
    const int bias = digit == 3 ? 133152 : digit == 2 ? 2080 : digit == 1 ? 32 : 0;
#pragma nounroll
    for (uint16_t off = 0; off < count; off += 64) {
        RegTensor<uint32_t> idx, kb, row, kin, u;
        RegTensor<int32_t> a, b, c, h;
        Arange((RegTensor<int32_t>&)idx, int32_t(0));
        Adds(idx, idx, uint32_t(off), m);
        ShiftRights(kb, idx, int16_t(rows == 32 ? 9 : 8), m);
        ShiftLefts(kb, kb, int16_t(4), m);
        ShiftRights(row, idx, int16_t(4), m);
        Duplicate(u, rows - 1);
        And(row, row, u, m);
        ShiftLefts(row, row, int16_t(n == 256 ? 8 : 7), m);
        Duplicate(u, 15U);
        And(kin, idx, u, m);
        Add(idx, kb, row, m);
        Add(idx, idx, kin, m);
        Gather(a, srcDense, idx, m);
        SmallCenterDigit(a, digit, q, bias, m);
        StoreAlign(dstNz + off, a, m);
    }
}
__simd_vf__ inline void SmallHorner(
    __ubuf__ int32_t* acc, __ubuf__ int32_t* term, uint32_t count, uint32_t q, bool multiply)
{
    using namespace AscendC::Reg;
    MaskReg m = CreateMask<int32_t>();
#pragma nounroll
    for (uint16_t off = 0; off < count; off += 64) {
        RegTensor<int32_t> a, b, c, h, l;
        LoadAlign(b, term + off);
        if (multiply) {
            LoadAlign(a, acc + off);
            ShiftLefts(a, a, int16_t(6), m);
            Add(a, a, b, m);
        } else
            a = b;
        Duplicate(c, kMlKemReciprocal32);
        Mull(l, h, a, c, m);
        Duplicate(c, kMlKemModulus);
        Mul(h, h, c, m);
        Sub(a, a, h, m);
        Duplicate(c, int32_t(q));
        Sub(a, a, c, m);
        ShiftRights(h, a, int16_t(31), m);
        And(h, h, c, m);
        Add(a, a, h, m);
        StoreAlign(acc + off, a, m);
    }
}
__simd_vf__ inline void SmallAddCanonical(__ubuf__ int32_t* acc, __ubuf__ int32_t* rhs, uint32_t count, uint32_t q)
{
    using namespace AscendC::Reg;
    MaskReg m = CreateMask<int32_t>();
#pragma nounroll
    for (uint16_t off = 0; off < count; off += 64) {
        RegTensor<int32_t> a, b, c, h;
        LoadAlign(a, acc + off);
        LoadAlign(b, rhs + off);
        Add(a, a, b, m);
        Duplicate(c, int32_t(q));
        ShiftRights(h, a, int16_t(31), m);
        And(h, h, c, m);
        Add(a, a, h, m);
        Sub(a, a, c, m);
        ShiftRights(h, a, int16_t(31), m);
        And(h, h, c, m);
        Add(a, a, h, m);
        StoreAlign(acc + off, a, m);
    }
}
#endif

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
__simd_vf__ inline void SmallParity(__ubuf__ int32_t* dst, __ubuf__ int32_t* src, uint32_t count, bool unpack)
{
    using namespace AscendC::Reg;
    MaskReg m = CreateMask<int32_t>();
#pragma nounroll
    for (uint16_t off = 0; off < count; off += 64) {
        RegTensor<uint32_t> idx, base, inner, bit, c;
        RegTensor<int32_t> v;
        Arange((RegTensor<int32_t>&)idx, int32_t(0));
        Adds(idx, idx, uint32_t(off), m);
        Duplicate(c, ~255U);
        And(base, idx, c, m);
        if (unpack) {
            Duplicate(c, 1U);
            And(bit, idx, c, m);
            ShiftLefts(bit, bit, int16_t(7), m);
            Duplicate(c, 255U);
            And(inner, idx, c, m);
            ShiftRights(inner, inner, int16_t(1), m);
        } else {
            ShiftRights(bit, idx, int16_t(7), m);
            Duplicate(c, 1U);
            And(bit, bit, c, m);
            Duplicate(c, 127U);
            And(inner, idx, c, m);
            ShiftLefts(inner, inner, int16_t(1), m);
        }
        Add(idx, base, inner, m);
        Add(idx, idx, bit, m);
        Gather(v, src, idx, m);
        StoreAlign(dst + off, v, m);
    }
}
#endif

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
__simd_vf__ inline void SmallPackNz(__ubuf__ uint16_t* dst, __ubuf__ uint16_t* src, uint32_t rows, uint32_t n)
{
    using namespace AscendC::Reg;
    MaskReg m = CreateMask<uint16_t>();
    const uint32_t count = rows * n;
#pragma nounroll
    for (uint16_t off = 0; off < count; off += 128) {
        RegTensor<uint16_t> idx, kb, row, kin, c, v;
        Arange((RegTensor<int16_t>&)idx, int16_t(0));
        Adds(idx, idx, uint16_t(off), m);
        ShiftRights(kb, idx, int16_t(rows == 32 ? 9 : 8), m);
        ShiftLefts(kb, kb, int16_t(4), m);
        ShiftRights(row, idx, int16_t(4), m);
        Duplicate(c, uint16_t(rows - 1));
        And(row, row, c, m);
        ShiftLefts(row, row, int16_t(n == 256 ? 8 : 7), m);
        Duplicate(c, uint16_t(15));
        And(kin, idx, c, m);
        Add(idx, kb, row, m);
        Add(idx, idx, kin, m);
        Gather(v, src, idx, m);
        StoreAlign(dst + off, v, m);
    }
}
#endif
