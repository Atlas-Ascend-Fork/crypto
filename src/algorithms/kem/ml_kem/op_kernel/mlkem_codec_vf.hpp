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
#include "../../../../math/pqc/op_kernel/compact_positions.hpp"
#include "mlkem_difference.hpp"
#include "../../../../math/pqc/op_kernel/mlkem_basemul_vf.hpp"
#ifndef PQC_MLKEM_BASE_REDUCTION
#define PQC_MLKEM_BASE_REDUCTION 0
#endif
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace ascend_pqc {
// Only the remainder is needed by base multiplication. For |n|<2^26,
// floor(2^32/q) differs from the exact reciprocal by less than 2^-32;
// signed high multiplication leaves -q < r < 2q. Correct both signs without
// constructing the corrected quotient used by compression/division.
__simd_callee__ inline void MlKemRemainderReg(
    AscendC::Reg::RegTensor<int32_t>& r, AscendC::Reg::RegTensor<int32_t>& n, AscendC::Reg::MaskReg& m)
{
    using namespace AscendC::Reg;
    RegTensor<int32_t> lo, h, c, t;
    Duplicate(c, 1290167);
    Mull(lo, h, n, c, m);
    Duplicate(c, 3329);
    Mul(t, h, c, m);
    Sub(r, n, t, m);
    ShiftRights(t, r, int16_t(31), m);
    And(t, t, c, m);
    Add(r, r, t, m);
    Sub(r, r, c, m);
    ShiftRights(t, r, int16_t(31), m);
    And(t, t, c, m);
    Add(r, r, t, m);
}
// Exact unsigned division on [0, 2*q*q+q]. The low reciprocal estimate
// underestimates floor(n/q) by at most one; the residual fixes that case.
__simd_callee__ inline void MlKemDivideReg(
    AscendC::Reg::RegTensor<int32_t>& quotient, AscendC::Reg::RegTensor<int32_t>& remainder,
    AscendC::Reg::RegTensor<int32_t>& n, AscendC::Reg::MaskReg& mask)
{
    using namespace AscendC::Reg;
    RegTensor<int32_t> low, c, t;
    Duplicate(c, 1290167);
    Mull(low, quotient, n, c, mask);
    Duplicate(c, 3329);
    Mul(t, quotient, c, mask);
    Sub(remainder, n, t, mask);
    Adds(t, remainder, int32_t(-3329), mask);
    ShiftRights(t, t, int16_t(31), mask);
    Duplicate(c, -1);
    Xor(t, t, c, mask);
    Duplicate(c, 1);
    And(t, t, c, mask);
    Add(quotient, quotient, t, mask);
    Duplicate(c, 3329);
    Mul(t, t, c, mask);
    Sub(remainder, remainder, t, mask);
}
__simd_callee__ inline void MlKemCanonicalReg(AscendC::Reg::RegTensor<int32_t>& a, AscendC::Reg::MaskReg& mask)
{
    using namespace AscendC::Reg;
    RegTensor<int32_t> t, c;
    Duplicate(c, 3329);
    ShiftRights(t, a, int16_t(31), mask);
    And(t, t, c, mask);
    Add(a, a, t, mask);
    Sub(a, a, c, mask);
    ShiftRights(t, a, int16_t(31), mask);
    And(t, t, c, mask);
    Add(a, a, t, mask);
}
__simd_vf__ inline void MlKemCopyWordsVF(__ubuf__ uint32_t* dst, __ubuf__ uint32_t* src, uint32_t words)
{
    using namespace AscendC::Reg;
    uint32_t remaining = words;
#pragma nounroll
    for (uint16_t offset = 0; offset < words; offset += 64) {
        MaskReg m = UpdateMask<uint32_t>(remaining);
        RegTensor<uint32_t> i, v;
        Arange((RegTensor<int32_t>&)i, int32_t(0));
        Adds(i, i, uint32_t(offset), m);
        Gather(v, src, i, m);
        StoreAlign(dst + offset, v, m);
    }
}
// Fixed-length ciphertext comparison: every word is read, independent of value.
__simd_vf__ inline void MlKemQuantizeVF(__ubuf__ int32_t* dst, __ubuf__ int32_t* src, uint32_t bits, bool compressed)
{
    using namespace AscendC::Reg;
    MaskReg m = CreateMask<int32_t>();
#pragma nounroll
    for (uint16_t offset = 0; offset < 256; offset += 64) {
        RegTensor<int32_t> a, q, r, c;
        LoadAlign(a, src + offset);
        if (compressed) {
            ShiftLefts(a, a, int16_t(bits), m);
            Adds(a, a, int32_t(1664), m);
            MlKemDivideReg(q, r, a, m);
            Duplicate(c, int32_t((1U << bits) - 1));
            And(a, q, c, m);
        }
        StoreAlign(dst + offset, a, m);
    }
}
__simd_vf__ inline void MlKemPackVF(__ubuf__ uint32_t* dst, __ubuf__ uint32_t* src, uint32_t bits)
{
    using namespace AscendC::Reg;
    uint32_t words = bits * 8, remaining = words;
#pragma nounroll
    for (uint16_t offset = 0; offset < words; offset += 64) {
        MaskReg m = UpdateMask<uint32_t>(remaining);
        RegTensor<uint32_t> lane, bit, index, shift, value, out, c, t, jindex;
        Arange((RegTensor<int32_t>&)lane, int32_t(0));
        Adds(lane, lane, uint32_t(offset), m);
        ShiftLefts(bit, lane, int16_t(5), m);
        Duplicate(c, (65536U + bits - 1) / bits);
        Mul(index, bit, c, m);
        ShiftRights(index, index, int16_t(16), m);
        Duplicate(c, bits);
        Mul(t, index, c, m);
        Sub(shift, bit, t, m);
        Gather(value, src, index, m);
        ShiftRight(out, value, (RegTensor<int32_t>&)shift, m);
#pragma nounroll
        for (uint16_t j = 1; j <= (31 + bits - 1) / bits; ++j) {
            Adds(jindex, index, uint32_t(j), m);
            Duplicate(t, uint32_t(j * bits));
            Sub(t, t, shift, m);
            MaskReg valid;
            Compares<uint32_t, AscendC::CMPMODE::LT>(valid, t, 32U, m);
            Duplicate(value, 0U);
            Gather(value, src, jindex, valid);
            ShiftLeft(value, value, (RegTensor<int32_t>&)t, valid);
            Or(out, out, value, m);
        }
        StoreAlign(dst + offset, out, m);
    }
}
__simd_callee__ inline void MlKemReadBits(
    __ubuf__ uint32_t* src, uint16_t offset, uint32_t bits, AscendC::Reg::RegTensor<uint32_t>& a,
    AscendC::Reg::MaskReg& m)
{
    using namespace AscendC::Reg;
    RegTensor<uint32_t> lane, bit, index, shift, b, c, t;
    Arange((RegTensor<int32_t>&)lane, int32_t(0));
    Adds(lane, lane, uint32_t(offset), m);
    Duplicate(c, bits);
    Mul(bit, lane, c, m);
    ShiftRights(index, bit, int16_t(5), m);
    Duplicate(c, 31U);
    And(shift, bit, c, m);
    Gather(a, src, index, m);
    ShiftRight(a, a, (RegTensor<int32_t>&)shift, m);
    MaskReg crossing;
    Compares<uint32_t, AscendC::CMPMODE::GT>(crossing, shift, 32U - bits, m);
    Adds(index, index, 1U, m);
    Duplicate(b, 0U);
    Gather(b, src, index, crossing);
    Duplicate(c, 32U);
    Sub(t, c, shift, m);
    ShiftLeft(b, b, (RegTensor<int32_t>&)t, crossing);
    Or(a, a, b, m);
    Duplicate(c, (1U << bits) - 1);
    And(a, a, c, m);
}
__simd_callee__ inline void MlKemPairIndices(
    AscendC::Reg::RegTensor<uint32_t>& i, AscendC::Reg::RegTensor<uint32_t>& j, uint16_t offset,
    AscendC::Reg::MaskReg& m)
{
    using namespace AscendC::Reg;
    Arange((RegTensor<int32_t>&)i, int32_t(0));
    Adds(i, i, uint32_t(offset), m);
    ShiftLefts(i, i, int16_t(1), m);
    Adds(j, i, 1U, m);
}

__simd_vf__ inline void MlKemUnpackVF(
    __ubuf__ int32_t* dst, __ubuf__ uint32_t* src, __ubuf__ int32_t* badOut, uint32_t bits, bool compressed)
{
    using namespace AscendC::Reg;
    MaskReg m = CreateMask<int32_t>();
    RegTensor<int32_t> bad;
    Duplicate(bad, 0);
#pragma nounroll
    for (uint16_t offset = 0; offset < 256; offset += 64) {
        RegTensor<uint32_t> a, c;
        RegTensor<int32_t> value, invalid;
        MlKemReadBits(src, offset, bits, a, m);
        value = (RegTensor<int32_t>&)a;
        if (compressed) {
            Duplicate(c, 3329U);
            Mul(a, a, c, m);
            Adds(a, a, uint32_t(1U << (bits - 1)), m);
            ShiftRights(a, a, int16_t(bits), m);
            value = (RegTensor<int32_t>&)a;
        } else {
            Duplicate(invalid, 3328);
            Sub(invalid, invalid, value, m);
            ShiftRights(invalid, invalid, int16_t(31), m);
            Or(bad, bad, invalid, m);
            Duplicate(c, 3329U);
            And(c, c, (RegTensor<uint32_t>&)invalid, m);
            Sub(value, value, (RegTensor<int32_t>&)c, m);
        }
        StoreAlign(dst + offset, value, m);
    }
    Reduce<AscendC::Reg::ReduceType::MIN>(bad, bad, m);
    StoreAlign(badOut, bad, m);
}
__simd_vf__ inline void MlKemAddVF(
    __ubuf__ int32_t* dst, __ubuf__ int32_t* rhs, __ubuf__ uint32_t* message, uint32_t mode)
{
    using namespace AscendC::Reg;
    MaskReg m = CreateMask<int32_t>();
#pragma nounroll
    for (uint16_t offset = 0; offset < 256; offset += 64) {
        RegTensor<int32_t> a, b, c;
        LoadAlign(a, dst + offset);
        LoadAlign(b, rhs + offset);
        if (mode == 1)
            Sub(a, a, b, m);
        else
            Add(a, a, b, m);
        if (mode == 2) {
            RegTensor<uint32_t> lane, index, shift, word, t;
            Arange((RegTensor<int32_t>&)lane, int32_t(0));
            Adds(lane, lane, uint32_t(offset), m);
            ShiftRights(index, lane, int16_t(5), m);
            Duplicate(t, 31U);
            And(shift, lane, t, m);
            Gather(word, message, index, m);
            ShiftRight(word, word, (RegTensor<int32_t>&)shift, m);
            Duplicate(t, 1U);
            And(word, word, t, m);
            Duplicate(t, 1665U);
            Mul(word, word, t, m);
            Add(a, a, (RegTensor<int32_t>&)word, m);
        }
        // Message addition is at most 2*q+1663: use two conditional subtractions.
        MlKemCanonicalReg(a, m);
        MlKemCanonicalReg(a, m);
        StoreAlign(dst + offset, a, m);
    }
}
__simd_vf__ inline void MlKemCbdVF(__ubuf__ int32_t* dst, __ubuf__ uint32_t* src, uint32_t eta)
{
    using namespace AscendC::Reg;
    MaskReg m = CreateMask<int32_t>();
#pragma nounroll
    for (uint16_t offset = 0; offset < 256; offset += 64) {
        RegTensor<uint32_t> lane, bit, index, shift, a, b, c, t, u;
        RegTensor<int32_t> value, x, y;
        Arange((RegTensor<int32_t>&)lane, int32_t(0));
        Adds(lane, lane, uint32_t(offset), m);
        Duplicate(c, 2 * eta);
        Mul(bit, lane, c, m);
        ShiftRights(index, bit, int16_t(5), m);
        Duplicate(c, 31U);
        And(shift, bit, c, m);
        Gather(a, src, index, m);
        ShiftRight(a, a, (RegTensor<int32_t>&)shift, m);
        MaskReg crossing;
        Compares<uint32_t, AscendC::CMPMODE::GT>(crossing, shift, 32U - 2 * eta, m);
        Adds(index, index, 1U, m);
        Duplicate(b, 0U);
        Gather(b, src, index, crossing);
        Duplicate(c, 32U);
        Sub(t, c, shift, m);
        ShiftLeft(b, b, (RegTensor<int32_t>&)t, crossing);
        Or(a, a, b, m);
        Duplicate(value, 0);
#pragma nounroll
        for (uint16_t j = 0; j < eta; ++j) {
            ShiftRights(t, a, int16_t(j), m);
            ShiftRights(u, a, int16_t(j + eta), m);
            Duplicate(c, 1U);
            And(t, t, c, m);
            And(u, u, c, m);
            Sub(x, (RegTensor<int32_t>&)t, (RegTensor<int32_t>&)u, m);
            Add(value, value, x, m);
        }
        MlKemCanonicalReg(value, m);
        StoreAlign(dst + offset, value, m);
    }
}
// Stable parallel rejection: a six-step inclusive scan preserves the exact
// SHAKE byte order. The caller restarts the unbounded reference sampler if
// these first four blocks ever contain fewer than 256 accepted candidates.
__simd_vf__ inline void MlKemRejectVF(__ubuf__ int32_t* dst, __ubuf__ uint32_t* src, __ubuf__ uint32_t* countOut)
{
    using namespace AscendC::Reg;
    MaskReg m = CreateMask<uint32_t>();
    RegTensor<uint32_t> base;
    Duplicate(base, 0U);
#pragma nounroll
    for (uint16_t offset = 0; offset < 448; offset += 64) {
        RegTensor<uint32_t> lane, a, c, t, flags, scan, target;
        Arange((RegTensor<int32_t>&)lane, int32_t(0));
        MlKemReadBits(src, offset, 12, a, m);
        Adds(t, a, uint32_t(0U - 3329U), m);
        ShiftRights((RegTensor<int32_t>&)t, (RegTensor<int32_t>&)t, int16_t(31), m);
        Duplicate(c, 1U);
        And(flags, t, c, m);
        scan = flags;
        CompactPositions64(scan, lane, base, target, m);
        MaskReg valid, room;
        Compares<uint32_t, AscendC::CMPMODE::NE>(valid, flags, 0U, m);
        Compares<uint32_t, AscendC::CMPMODE::LT>(room, target, 256U, valid);
        Scatter((__ubuf__ uint32_t*)dst, a, target, room);
    }
    StoreAlign(countOut, base, m);
}
template <uint32_t Mode>
__simd_callee__ inline void MlKemCrossProduct(
    AscendC::Reg::RegTensor<int32_t>& a0, AscendC::Reg::RegTensor<int32_t>& a1, AscendC::Reg::RegTensor<int32_t>& b0,
    AscendC::Reg::RegTensor<int32_t>& b1, AscendC::Reg::RegTensor<int32_t>& p0, AscendC::Reg::RegTensor<int32_t>& p1,
    AscendC::Reg::RegTensor<int32_t>& o, AscendC::Reg::MaskReg& m)
{
    using namespace AscendC::Reg;
    RegTensor<int32_t> t;
    if constexpr (Mode == 2) {
        // Karatsuba for the quadratic base ring: three coefficient products
        // plus the root product, trading one multiply for additions.
        Add(t, a0, a1, m);
        Add(o, b0, b1, m);
        Mul(o, o, t, m);
        Sub(o, o, p0, m);
        Sub(o, o, p1, m);
    } else {
        Mul(o, a0, b1, m);
        Mul(t, a1, b0, m);
        Add(o, o, t, m);
    }
}
template <uint32_t Mode = PQC_MLKEM_BASE_REDUCTION>
__simd_vf__ inline void MlKemBaseMulNaturalVF(
    __ubuf__ int32_t* acc, __ubuf__ int32_t* a, __ubuf__ int32_t* b, __ubuf__ int32_t* roots)
{
    using namespace AscendC::Reg;
    MaskReg m = CreateMask<int32_t>();
#pragma nounroll
    for (uint16_t offset = 0; offset < 128; offset += 64) {
        RegTensor<uint32_t> i, j;
        RegTensor<int32_t> a0, a1, b0, b1, r, e, o, t, u, q, old;
        MlKemPairIndices(i, j, offset, m);
        Gather(a0, a, i, m);
        Gather(a1, a, j, m);
        Gather(b0, b, i, m);
        Gather(b1, b, j, m);
        LoadAlign(r, roots + offset);
        MlKemMontgomeryReg(r, m);
        if constexpr (Mode != 0) {
            RegTensor<int32_t> p0, p1;
            Mul(p0, a0, b0, m);
            Mul(p1, a1, b1, m);
            MlKemRemainderReg(u, p1, m);
            Mul(t, u, r, m);
            Add(e, p0, t, m);
            Gather(old, acc, i, m);
            Add(e, e, old, m);
            MlKemRemainderReg(u, e, m);
            MlKemCrossProduct<Mode>(a0, a1, b0, b1, p0, p1, o, m);
            Gather(old, acc, j, m);
            Add(o, o, old, m);
            MlKemRemainderReg(e, o, m);
        } else {
            Mul(t, a1, b1, m);
            MlKemDivideReg(q, u, t, m);
            Mul(t, u, r, m);
            Mul(e, a0, b0, m);
            Add(e, e, t, m);
            Gather(old, acc, i, m);
            Add(e, e, old, m);
            MlKemDivideReg(q, u, e, m);
            Mul(o, a0, b1, m);
            Mul(t, a1, b0, m);
            Add(o, o, t, m);
            Gather(old, acc, j, m);
            Add(o, o, old, m);
            MlKemDivideReg(q, e, o, m);
        }
        Scatter(acc, u, i, m);
        Scatter(acc, e, j, m);
    }
}
} // namespace ascend_pqc
#endif
