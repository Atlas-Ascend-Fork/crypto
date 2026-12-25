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
 * ML-DSA signature codec VF (pack/unpack z / h / c-tilde).
 */
#pragma once
#include "kernel_operator.h"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace ascend_pqc {
__simd_vf__ inline void MlDsaSecretUnpackVF(
    __ubuf__ int32_t* output, __ubuf__ uint32_t* input, uint32_t bits, int32_t bias)
{
    using namespace AscendC::Reg;
    MaskReg m = CreateMask<int32_t>();
#pragma nounroll
    for (uint16_t off = 0; off < 256; off += 64) {
        RegTensor<uint32_t> lane, bit, index, shift, a, b, c, t;
        RegTensor<int32_t> v;
        Arange((RegTensor<int32_t>&)lane, int32_t(0));
        Adds(lane, lane, uint32_t(off), m);
        Duplicate(c, bits);
        Mul(bit, lane, c, m);
        ShiftRights(index, bit, int16_t(5), m);
        Duplicate(c, 31U);
        And(shift, bit, c, m);
        Gather(a, input, index, m);
        Adds(index, index, 1U, m);
        Gather(b, input, index, m);
        ShiftRight(a, a, (RegTensor<int32_t>&)shift, m);
        Duplicate(c, 32U);
        Sub(t, c, shift, m);
        ShiftLeft(b, b, (RegTensor<int32_t>&)t, m);
        Duplicate(t, 0U);
        Sub(t, t, shift, m);
        ShiftRights((RegTensor<int32_t>&)t, (RegTensor<int32_t>&)t, int16_t(31), m);
        And(b, b, t, m);
        Or(a, a, b, m);
        Duplicate(c, (1U << bits) - 1);
        And(a, a, c, m);
        Duplicate(v, bias);
        Sub(v, v, (RegTensor<int32_t>&)a, m);
        StoreAlign(output + off, v, m);
    }
}
__simd_vf__ inline void MlDsaPackZVF(
    __ubuf__ uint32_t* packed, __ubuf__ int32_t* polynomial, uint32_t bits, int32_t gamma1)
{
    using namespace AscendC::Reg;
    uint32_t words = bits * 8, remaining = words;
#pragma nounroll
    for (uint16_t off = 0; off < words; off += 64) {
        MaskReg m = UpdateMask<uint32_t>(remaining);
        RegTensor<uint32_t> lane, bit, index, shift, a, out, c, t, other;
        RegTensor<int32_t> value;
        Arange((RegTensor<int32_t>&)lane, int32_t(0));
        Adds(lane, lane, uint32_t(off), m);
        ShiftLefts(bit, lane, int16_t(5), m);
        Duplicate(c, (65536U + bits - 1) / bits);
        Mul(index, bit, c, m);
        ShiftRights(index, index, int16_t(16), m);
        Duplicate(c, bits);
        Mul(t, index, c, m);
        Sub(shift, bit, t, m);
        Duplicate(value, gamma1);
        RegTensor<int32_t> src;
        Gather(src, polynomial, index, m);
        Sub(value, value, src, m);
        a = (RegTensor<uint32_t>&)value;
        ShiftRight(out, a, (RegTensor<int32_t>&)shift, m);
#pragma unroll
        for (uint16_t j = 1; j <= 2; ++j) {
            Adds(other, index, uint32_t(j), m);
            Duplicate(t, uint32_t(j * bits));
            Sub(t, t, shift, m);
            MaskReg valid;
            Compares<uint32_t, AscendC::CMPMODE::LT>(valid, t, 32U, m);
            Duplicate(src, 0);
            Gather(src, polynomial, other, valid);
            Duplicate(value, gamma1);
            Sub(value, value, src, valid);
            Duplicate(a, 0U);
            ShiftLeft(a, (RegTensor<uint32_t>&)value, (RegTensor<int32_t>&)t, valid);
            Or(out, out, a, m);
        }
        StoreAlign(packed + off, out, m);
    }
}
// Stable ordered indices, bounded writes, and cumulative row counts. Even
// rejected candidates scan all rows; positions after omega are never stored.
/** hint 判定：low 超出 ±gamma2，或 low==-gamma2 且 high!=0。 */
__simd_callee__ inline void MlDsaHintFlags(
    AscendC::Reg::RegTensor<uint32_t>& flags, AscendC::Reg::RegTensor<int32_t>& lo,
    AscendC::Reg::RegTensor<int32_t>& hi, int32_t gamma2, AscendC::Reg::MaskReg& m)
{
    using namespace AscendC::Reg;
    RegTensor<uint32_t> part, zero, one;
    Duplicate(zero, 0U);
    Duplicate(one, 1U);
    MaskReg gt, lt, eq, ne;
    Compares<int32_t, AscendC::CMPMODE::GT>(gt, lo, gamma2, m);
    Compares<int32_t, AscendC::CMPMODE::LT>(lt, lo, -gamma2, m);
    Select(flags, one, zero, gt);
    Select(part, one, zero, lt);
    Or(flags, flags, part, m);
    Compares<int32_t, AscendC::CMPMODE::EQ>(eq, lo, -gamma2, m);
    Compares<int32_t, AscendC::CMPMODE::NE>(ne, hi, 0, m);
    Select(part, one, zero, ne);
    Select(part, part, zero, eq);
    Or(flags, flags, part, m);
}

/** 64 路 inclusive scan，步长顺序与原实现一致。 */
__simd_callee__ inline void MlDsaHintScan(
    AscendC::Reg::RegTensor<uint32_t>& scan, AscendC::Reg::RegTensor<uint32_t>& lane, AscendC::Reg::MaskReg& m)
{
    using namespace AscendC::Reg;
    RegTensor<uint32_t> prior, index, t, c;
#pragma nounroll
    for (uint16_t step = 1; step < 64; step *= 2) {
        Adds(index, lane, uint32_t(0U - step), m);
        Duplicate(c, 63U);
        And(index, index, c, m);
        Gather(prior, scan, index);
        Duplicate(c, 63U);
        Adds(t, lane, uint32_t(-int32_t(step)), m);
        ShiftRights((RegTensor<int32_t>&)t, (RegTensor<int32_t>&)t, int16_t(31), m);
        Not(t, t, m);
        And(prior, prior, t, m);
        Add(scan, scan, prior, m);
    }
}

__simd_vf__ inline void MlDsaHintCompactVF(
    __ubuf__ uint32_t* out, __ubuf__ int32_t* low, __ubuf__ int32_t* high, uint32_t rows, int32_t gamma2,
    uint32_t omega)
{
    using namespace AscendC::Reg;
    MaskReg m = CreateMask<uint32_t>();
    RegTensor<uint32_t> base, counts, countLane;
    Duplicate(base, 0U);
    Duplicate(counts, 0U);
    Arange((RegTensor<int32_t>&)countLane, int32_t(0));
#pragma nounroll
    for (uint16_t off = 0; off < rows * 256; off += 64) {
        RegTensor<int32_t> lo, hi;
        RegTensor<uint32_t> lane, flags, scan, index, t, c, target, last;
        LoadAlign(lo, low + off);
        LoadAlign(hi, high + off);
        MlDsaHintFlags(flags, lo, hi, gamma2, m);
        scan = flags;
        Arange((RegTensor<int32_t>&)lane, int32_t(0));
        MlDsaHintScan(scan, lane, m);
        Add(target, base, scan, m);
        Adds(target, target, uint32_t(-1), m);
        MaskReg valid, room;
        Compares<uint32_t, AscendC::CMPMODE::NE>(valid, flags, 0U, m);
        Duplicate(c, 0xffffffffU);
        Select(target, target, c, valid);
        Compares<uint32_t, AscendC::CMPMODE::LT>(room, target, omega, m);
        Adds(index, lane, uint32_t(off), m);
        Duplicate(c, 255U);
        And(index, index, c, m);
        Scatter(out, index, target, room);
        Duplicate(index, 63U);
        Gather(last, scan, index);
        Add(base, base, last, m);
        RegTensor<uint32_t> countRow, row;
        ShiftRights(countRow, countLane, int16_t(3), m);
        Duplicate(row, uint32_t(off));
        ShiftRights(row, row, int16_t(8), m);
        Sub(countRow, countRow, row, m);
        MaskReg cm;
        Compares<uint32_t, AscendC::CMPMODE::EQ>(cm, countRow, 0U, m);
        Select(counts, base, counts, cm);
    }
    StoreAlign(out + 128, counts, m);
}
} // namespace ascend_pqc
#endif
