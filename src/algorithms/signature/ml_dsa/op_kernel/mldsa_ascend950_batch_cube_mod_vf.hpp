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
 * Provides AIC-side __simd_vf__ implementations for the ML-DSA noise Cube path.
 * Input convention: DSA canonical residues; column-sum bounds stay exact with reduce32 + sign correction.
 */
#pragma once
#include "mldsa_ascend950_batch_math_constants.hpp"
#include "kernel_operator.h"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
// Inputs are canonical DSA residues. The largest sum is 7*(q-1)<2^26;
// reduce32 plus one sign correction is exact throughout this interval.
__simd_vf__ inline void SmallSumDsaColumns(__ubuf__ int32_t* out, __ubuf__ int32_t* columns, uint32_t count)
{
    using namespace AscendC::Reg;
    MaskReg m = CreateMask<int32_t>();
#pragma nounroll
    for (uint16_t off = 0; off < 256; off += 64) {
        RegTensor<int32_t> sum, a, h, l, c;
        Duplicate(sum, 0);
#pragma nounroll
        for (uint16_t col = 0; col < count; ++col) {
            LoadAlign(a, columns + col * 256 + off);
            Add(sum, sum, a, m);
        }
        Adds(h, sum, 4194304, m);
        ShiftRights(h, h, int16_t(23), m);
        ShiftLefts(l, h, int16_t(23), m);
        Duplicate(c, 8191);
        Mul(h, h, c, m);
        Sub(l, l, h, m);
        Sub(sum, sum, l, m);
        ShiftRights(h, sum, int16_t(31), m);
        Duplicate(c, kMlDsaModulus);
        And(h, h, c, m);
        Add(sum, sum, h, m);
        StoreAlign(out + off, sum, m);
    }
}
/** 由 low/high 半字还原一个 DSA 系数，尚未做最终模 q。 */
__simd_callee__ inline void SmallReconstructDigit(
    AscendC::Reg::RegTensor<int32_t>& a, AscendC::Reg::RegTensor<int32_t>& b, __ubuf__ int32_t* low,
    __ubuf__ int32_t* high, AscendC::Reg::MaskReg& m)
{
    using namespace AscendC::Reg;
    RegTensor<int32_t> c, h, l;
    LoadAlign(a, low);
    LoadAlign(b, high);
    ShiftRights(h, b, int16_t(11), m);
    ShiftLefts(l, h, int16_t(11), m);
    Sub(l, b, l, m);
    ShiftLefts(l, l, int16_t(12), m);
    Duplicate(c, 8191);
    Mul(h, h, c, m);
    Add(a, a, l, m);
    Add(a, a, h, m);
}

/** 2^23-8191 折叠后再做两次符号修正，得到规范剩余。 */
__simd_callee__ inline void SmallFoldCanonical(
    AscendC::Reg::RegTensor<int32_t>& a, uint32_t q, AscendC::Reg::MaskReg& m)
{
    using namespace AscendC::Reg;
    RegTensor<int32_t> c, h, l, r;
    ShiftRights(h, a, int16_t(23), m);
    ShiftLefts(l, h, int16_t(23), m);
    Sub(a, a, l, m);
    Duplicate(c, 8191);
    Mul(h, h, c, m);
    Add(a, a, h, m);
    Duplicate(c, int32_t(q));
    ShiftRights(r, a, int16_t(31), m);
    And(r, r, c, m);
    Add(a, a, r, m);
    Sub(a, a, c, m);
    ShiftRights(r, a, int16_t(31), m);
    And(r, r, c, m);
    Add(a, a, r, m);
}

__simd_vf__ inline void SmallReconstruct(
    __ubuf__ int32_t* dst, __ubuf__ int32_t* low, __ubuf__ int32_t* high, uint32_t count, uint32_t q)
{
    using namespace AscendC::Reg;
    uint32_t remaining = count;
#pragma nounroll
    for (uint16_t off = 0; off < count; off += 64) {
        RegTensor<int32_t> a, b, c, h, l, r;
        MaskReg m = UpdateMask<int32_t>(remaining);
        SmallReconstructDigit(a, b, low + off, high + off, m);
        SmallFoldCanonical(a, q, m);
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
    uint32_t remaining = count;
#pragma nounroll
    for (uint16_t off = 0; off < count; off += 64) {
        (void)remaining;
        RegTensor<int32_t> a, b, c, h, l, r;
        SmallReconstructDigit(a, b, low + off, high + off, m);
        if (multiply) {
            LoadAlign(b, acc + off);
            ShiftLefts(b, b, int16_t(6), m);
            Add(a, a, b, m);
        }
        SmallFoldCanonical(a, q, m);
        StoreAlign(acc + off, a, m);
    }
}
__simd_vf__ inline void SmallRoundDsa(__ubuf__ int32_t* t0, __ubuf__ int32_t* t1AndS2)
{
    using namespace AscendC::Reg;
    MaskReg m = CreateMask<int32_t>();
#pragma nounroll
    for (uint16_t off = 0; off < 256; off += 64) {
        RegTensor<int32_t> a, b, c, h;
        LoadAlign(a, t0 + off);
        LoadAlign(b, t1AndS2 + off);
        Add(a, a, b, m);
        Duplicate(c, kMlDsaModulus);
        ShiftRights(h, a, int16_t(31), m);
        And(h, h, c, m);
        Add(a, a, h, m);
        Sub(a, a, c, m);
        ShiftRights(h, a, int16_t(31), m);
        And(h, h, c, m);
        Add(a, a, h, m);
        Adds(b, a, 4095, m);
        ShiftRights(b, b, int16_t(13), m);
        StoreAlign(t1AndS2 + off, b, m);
        ShiftLefts(b, b, int16_t(13), m);
        Sub(a, a, b, m);
        StoreAlign(t0 + off, a, m);
    }
}
/** 中心化后提取 digit：先加 bias 再右移，顺序与原实现一致。 */
__simd_callee__ inline void SmallCenterDigit(
    AscendC::Reg::RegTensor<int32_t>& a, AscendC::Reg::RegTensor<int32_t>& b, AscendC::Reg::RegTensor<int32_t>& c,
    uint32_t q, int bias, uint32_t digit, AscendC::Reg::MaskReg& m)
{
    using namespace AscendC::Reg;
    Duplicate(c, int32_t(q));
    Adds(b, a, -int32_t(q / 2 + 1), m);
    ShiftRights(b, b, int16_t(31), m);
    Adds(b, b, int32_t(1), m);
    Mul(b, b, c, m);
    Sub(a, a, b, m);
    Adds(a, a, int32_t(bias), m);
    ShiftRights(a, a, int16_t(6 * digit), m);
}

__simd_vf__ inline void SmallDigit(
    __ubuf__ int32_t* dst, __ubuf__ int32_t* src, uint32_t count, uint32_t digit, uint32_t q)
{
    using namespace AscendC::Reg;
    const int bias = digit == 3 ? 133152 : digit == 2 ? 2080 : digit == 1 ? 32 : 0;
    MaskReg m = CreateMask<int32_t>();
#pragma nounroll
    for (uint16_t off = 0; off < count; off += 64) {
        RegTensor<int32_t> a, b, c, h;
        LoadAlign(a, src + off);
        SmallCenterDigit(a, b, c, q, bias, digit, m);
        if (digit < 3) {
            Adds(h, a, int32_t(32), m);
            ShiftRights(h, h, int16_t(6), m);
            ShiftLefts(h, h, int16_t(6), m);
            Sub(a, a, h, m);
        }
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
    const uint32_t count = rows * n;
    const int bias = digit == 3 ? 133152 : digit == 2 ? 2080 : digit == 1 ? 32 : 0;
    MaskReg m = CreateMask<int32_t>();
#pragma nounroll
    for (uint16_t off = 0; off < count; off += 64) {
        RegTensor<uint32_t> idx, kb, row, kin, u;
        RegTensor<int32_t> a, b, c, h;
        Arange((RegTensor<int32_t>&)idx, int32_t(0));
        Adds(idx, idx, uint32_t(off), m);
        ShiftRights(row, idx, int16_t(4), m);
        ShiftRights(kb, idx, int16_t(rows == 32 ? 9 : 8), m);
        ShiftLefts(kb, kb, int16_t(4), m);
        Duplicate(u, rows - 1);
        And(row, row, u, m);
        ShiftLefts(row, row, int16_t(n == 256 ? 8 : 7), m);
        Duplicate(u, 15U);
        And(kin, idx, u, m);
        Add(idx, kb, row, m);
        Add(idx, idx, kin, m);
        Gather(a, srcDense, idx, m);
        SmallCenterDigit(a, b, c, q, bias, digit, m);
        if (digit < 3) {
            Adds(h, a, int32_t(32), m);
            ShiftRights(h, h, int16_t(6), m);
            ShiftLefts(h, h, int16_t(6), m);
            Sub(a, a, h, m);
        }
        StoreAlign(dstNz + off, a, m);
    }
}
__simd_vf__ inline void SmallHorner(
    __ubuf__ int32_t* acc, __ubuf__ int32_t* term, uint32_t count, uint32_t q, bool multiply)
{
    using namespace AscendC::Reg;
    MaskReg m = CreateMask<int32_t>();
    const uint32_t step = 64;
#pragma nounroll
    for (uint16_t off = 0; off < count; off += step) {
        RegTensor<int32_t> a, b, c, h, l;
        LoadAlign(b, term + off);
        if (multiply) {
            LoadAlign(a, acc + off);
            ShiftLefts(a, a, int16_t(6), m);
            Add(a, a, b, m);
        } else
            a = b;
        ShiftRights(h, a, int16_t(23), m);
        ShiftLefts(l, h, int16_t(23), m);
        Sub(a, a, l, m);
        Duplicate(c, 8191);
        Mul(h, h, c, m);
        Add(a, a, h, m);
        Duplicate(c, int32_t(q));
        Sub(a, a, c, m);
        ShiftRights(h, a, int16_t(31), m);
        And(h, h, c, m);
        Add(a, a, h, m);
        AscendC::Reg::StoreAlign(acc + off, a, m);
    }
}
/** 单 tile：acc+rhs 后做两次符号修正，得到 [0,q) 规范剩余。 */
__simd_callee__ inline void SmallAddCanonicalTile(
    __ubuf__ int32_t* acc, __ubuf__ int32_t* rhs, uint32_t q, AscendC::Reg::MaskReg& m)
{
    using namespace AscendC::Reg;
    RegTensor<int32_t> a, b, c, h;
    LoadAlign(a, acc);
    LoadAlign(b, rhs);
    Add(a, a, b, m);
    Duplicate(c, int32_t(q));
    ShiftRights(h, a, int16_t(31), m);
    And(h, h, c, m);
    Add(a, a, h, m);
    Sub(a, a, c, m);
    ShiftRights(h, a, int16_t(31), m);
    And(h, h, c, m);
    Add(a, a, h, m);
    StoreAlign(acc, a, m);
}

__simd_vf__ inline void SmallAddCanonical(__ubuf__ int32_t* acc, __ubuf__ int32_t* rhs, uint32_t count, uint32_t q)
{
    using namespace AscendC::Reg;
    MaskReg m = CreateMask<int32_t>();
#pragma nounroll
    for (uint16_t off = 0; off < count; off += 64)
        SmallAddCanonicalTile(acc + off, rhs + off, q, m);
}
#endif

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
/** 线性 lane 下标：arange + tile 偏移。 */
__simd_callee__ inline void SmallParityLinear(
    AscendC::Reg::RegTensor<uint32_t>& idx, uint16_t off, AscendC::Reg::MaskReg& m)
{
    using namespace AscendC::Reg;
    Arange((RegTensor<int32_t>&)idx, int32_t(0));
    Adds(idx, idx, uint32_t(off), m);
}

/** 256 对齐的多项式基址。 */
__simd_callee__ inline void SmallParityBase(
    AscendC::Reg::RegTensor<uint32_t>& base, AscendC::Reg::RegTensor<uint32_t>& idx, AscendC::Reg::MaskReg& m)
{
    using namespace AscendC::Reg;
    RegTensor<uint32_t> c;
    Duplicate(c, ~255U);
    And(base, idx, c, m);
}

/** unpack：偶位置取低半，奇位置映到 +128。 */
__simd_callee__ inline void SmallParityUnpackParts(
    AscendC::Reg::RegTensor<uint32_t>& idx, AscendC::Reg::RegTensor<uint32_t>& bit,
    AscendC::Reg::RegTensor<uint32_t>& inner, AscendC::Reg::MaskReg& m)
{
    using namespace AscendC::Reg;
    RegTensor<uint32_t> c;
    Duplicate(c, 1U);
    And(bit, idx, c, m);
    ShiftLefts(bit, bit, int16_t(7), m);
    Duplicate(c, 255U);
    And(inner, idx, c, m);
    ShiftRights(inner, inner, int16_t(1), m);
}

/** pack：按 128 交错还原线性顺序。 */
__simd_callee__ inline void SmallParityPackParts(
    AscendC::Reg::RegTensor<uint32_t>& idx, AscendC::Reg::RegTensor<uint32_t>& bit,
    AscendC::Reg::RegTensor<uint32_t>& inner, AscendC::Reg::MaskReg& m)
{
    using namespace AscendC::Reg;
    RegTensor<uint32_t> c;
    ShiftRights(bit, idx, int16_t(7), m);
    Duplicate(c, 1U);
    And(bit, bit, c, m);
    Duplicate(c, 127U);
    And(inner, idx, c, m);
    ShiftLefts(inner, inner, int16_t(1), m);
}

/** 由线性下标生成偶/奇交错 Gather 下标；unpack 与 pack 互为逆置换。 */
__simd_callee__ inline void SmallParityIndex(
    AscendC::Reg::RegTensor<uint32_t>& idx, uint16_t off, bool unpack, AscendC::Reg::MaskReg& m)
{
    using namespace AscendC::Reg;
    RegTensor<uint32_t> base, inner, bit;
    SmallParityLinear(idx, off, m);
    SmallParityBase(base, idx, m);
    if (unpack)
        SmallParityUnpackParts(idx, bit, inner, m);
    else
        SmallParityPackParts(idx, bit, inner, m);
    Add(idx, base, inner, m);
    Add(idx, idx, bit, m);
}

__simd_vf__ inline void SmallParity(__ubuf__ int32_t* dst, __ubuf__ int32_t* src, uint32_t count, bool unpack)
{
    using namespace AscendC::Reg;
    MaskReg m = CreateMask<int32_t>();
#pragma nounroll
    for (uint16_t off = 0; off < count; off += 64) {
        RegTensor<uint32_t> idx;
        RegTensor<int32_t> v;
        SmallParityIndex(idx, off, unpack, m);
        Gather(v, src, idx, m);
        StoreAlign(dst + off, v, m);
    }
}
#endif

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
/** NZ tile 的 16 列块下标。 */
__simd_callee__ inline void SmallPackNzKb(
    AscendC::Reg::RegTensor<uint16_t>& kb, AscendC::Reg::RegTensor<uint16_t>& idx, uint32_t rows,
    AscendC::Reg::MaskReg& m)
{
    using namespace AscendC::Reg;
    ShiftRights(kb, idx, int16_t(rows == 32 ? 9 : 8), m);
    ShiftLefts(kb, kb, int16_t(4), m);
}

/** NZ tile 内的行下标，并按 n 扩成 dense 行跨距。 */
__simd_callee__ inline void SmallPackNzRow(
    AscendC::Reg::RegTensor<uint16_t>& row, AscendC::Reg::RegTensor<uint16_t>& idx, uint32_t rows, uint32_t n,
    AscendC::Reg::MaskReg& m)
{
    using namespace AscendC::Reg;
    RegTensor<uint16_t> c;
    ShiftRights(row, idx, int16_t(4), m);
    Duplicate(c, uint16_t(rows - 1));
    And(row, row, c, m);
    ShiftLefts(row, row, int16_t(n == 256 ? 8 : 7), m);
}

/** 由 NZ 线性下标还原 dense 下标；rows/n 只依赖公开 tile 形状。 */
__simd_callee__ inline void SmallPackNzIndex(
    AscendC::Reg::RegTensor<uint16_t>& idx, uint16_t off, uint32_t rows, uint32_t n, AscendC::Reg::MaskReg& m)
{
    using namespace AscendC::Reg;
    RegTensor<uint16_t> kb, row, kin, c;
    Arange((RegTensor<int16_t>&)idx, int16_t(0));
    Adds(idx, idx, uint16_t(off), m);
    SmallPackNzKb(kb, idx, rows, m);
    SmallPackNzRow(row, idx, rows, n, m);
    Duplicate(c, uint16_t(15));
    And(kin, idx, c, m);
    Add(idx, kb, row, m);
    Add(idx, idx, kin, m);
}

__simd_vf__ inline void SmallPackNz(__ubuf__ uint16_t* dst, __ubuf__ uint16_t* src, uint32_t rows, uint32_t n)
{
    using namespace AscendC::Reg;
    MaskReg m = CreateMask<uint16_t>();
    const uint32_t count = rows * n;
#pragma nounroll
    for (uint16_t off = 0; off < count; off += 128) {
        RegTensor<uint16_t> idx, v;
        SmallPackNzIndex(idx, off, rows, n, m);
        Gather(v, src, idx, m);
        StoreAlign(dst + off, v, m);
    }
}
#endif
