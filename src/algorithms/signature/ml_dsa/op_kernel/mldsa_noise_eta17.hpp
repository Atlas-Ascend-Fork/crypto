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
 * ML-DSA batch device/host component (950).
 * Cross-request batch throughput path.
 */
#pragma once
#include "kernel_operator.h"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace {
__simd_vf__ inline void EtaReject(
    __ubuf__ uint32_t* state, __ubuf__ int32_t* poly, __ubuf__ uint32_t* cursors, uint32_t active, uint32_t eta,
    __ubuf__ uint32_t* lut)
{
    using namespace AscendC::Reg;
    uint32_t n = active;
    MaskReg m = UpdateMask<uint32_t>(n), valid, unfinished;
    RegTensor<uint32_t> count, stream, a, v, u, c, index, one, zero, inc, term;
    RegTensor<int32_t> value;
    LoadAlign(count, cursors);
    Arange((RegTensor<int32_t>&)stream, int32_t(0));
    Duplicate(one, 1U);
    Duplicate(zero, 0U);
#pragma nounroll
    for (uint16_t pos = 0; pos < 136; ++pos) {
        LoadAlign(a, state + (pos / 4) * 64);
        ShiftRights(a, a, int16_t((pos % 4) * 8), m);
#pragma unroll
        for (uint16_t half = 0; half < 2; ++half) {
            ShiftRights(u, a, int16_t(half * 4), m);
            Duplicate(c, 15U);
            And(u, u, c, m);
            Compares<uint32_t, AscendC::CMPMODE::LT>(valid, u, eta == 2 ? 15U : 9U, m);
            Compares<uint32_t, AscendC::CMPMODE::LT>(unfinished, count, 256U, m);
            And(valid, valid, unfinished, m);
            if (eta == 2) {
                Duplicate(c, 205U);
                Mul(term, u, c, m);
                ShiftRights(term, term, int16_t(10), m);
                Duplicate(c, 5U);
                Mul(term, term, c, m);
                Sub(u, u, term, m);
            }
            Duplicate(v, eta);
            Sub(value, (RegTensor<int32_t>&)v, (RegTensor<int32_t>&)u, m);
            ShiftLefts(index, count, int16_t(6), m);
            Add(index, index, stream, m);
            Scatter(poly, value, index, valid);
            Select(inc, one, zero, valid);
            Add(count, count, inc, m);
        }
    }
    StoreAlign(cursors, count, m);
}
__simd_vf__ inline void EtaPack(__ubuf__ uint32_t* dst, __ubuf__ int32_t* src, uint32_t eta)
{
    using namespace AscendC::Reg;
    const uint32_t bits = eta == 2 ? 3 : 4;
    uint32_t remain = bits * 8;
    MaskReg m = UpdateMask<uint32_t>(remain);
    RegTensor<uint32_t> lane, bit, index, shift, c, tmp, jindex, value, out;
    Arange((RegTensor<int32_t>&)lane, int32_t(0));
    ShiftLefts(bit, lane, int16_t(5), m);
    Duplicate(c, (65536U + bits - 1) / bits);
    Mul(index, bit, c, m);
    ShiftRights(index, index, int16_t(16), m);
    Duplicate(c, bits);
    Mul(tmp, index, c, m);
    Sub(shift, bit, tmp, m);
    Gather(value, (__ubuf__ uint32_t*)src, index, m);
    Duplicate(c, eta);
    Sub(value, c, value, m);
    ShiftRight(out, value, (RegTensor<int32_t>&)shift, m);
#pragma nounroll
    for (uint16_t j = 1; j <= (31 + bits - 1) / bits; ++j) {
        Adds(jindex, index, uint32_t(j), m);
        Duplicate(tmp, uint32_t(j * bits));
        Sub(tmp, tmp, shift, m);
        MaskReg valid;
        Compares<uint32_t, AscendC::CMPMODE::LT>(valid, tmp, 32U, m);
        Duplicate(value, 0U);
        Gather(value, (__ubuf__ uint32_t*)src, jindex, valid);
        Duplicate(c, eta);
        Sub(value, c, value, valid);
        ShiftLeft(value, value, (RegTensor<int32_t>&)tmp, valid);
        Or(out, out, value, m);
    }
    StoreAlign(dst, out, m);
}

// Pack every active SoA polynomial into contiguous FIPS SK bytes in one VF.
// eta2 uses 24 words/polynomial; eta4 uses 32. At most 8192 bytes are written.
// The reciprocal division by 24 is exact for every linear word index <1536.
/** 把若干 eta 系数拼进一个 32-bit 字。 */
__simd_callee__ inline void EtaPackWord(
    AscendC::Reg::RegTensor<uint32_t>& out, __ubuf__ int32_t* soa, AscendC::Reg::RegTensor<uint32_t>& index,
    AscendC::Reg::RegTensor<uint32_t>& shift, uint32_t bits, uint32_t eta, AscendC::Reg::MaskReg& mask)
{
    using namespace AscendC::Reg;
    RegTensor<uint32_t> c, tmp, jindex, value;
    Gather(value, (__ubuf__ uint32_t*)soa, index, mask);
    Duplicate(c, eta);
    Sub(value, c, value, mask);
    ShiftRight(out, value, (RegTensor<int32_t>&)shift, mask);
#pragma nounroll
    for (uint16_t j = 1; j <= (31 + bits - 1) / bits; ++j) {
        Adds(jindex, index, uint32_t(j * 64), mask);
        Duplicate(tmp, uint32_t(j * bits));
        Sub(tmp, tmp, shift, mask);
        MaskReg valid;
        Compares<uint32_t, AscendC::CMPMODE::LT>(valid, tmp, 32U, mask);
        Duplicate(value, 0U);
        Gather(value, (__ubuf__ uint32_t*)soa, jindex, valid);
        Duplicate(c, eta);
        Sub(value, c, value, valid);
        ShiftLeft(value, value, (RegTensor<int32_t>&)tmp, valid);
        Or(out, out, value, mask);
    }
}

__simd_vf__ inline void EtaPackAll(__ubuf__ uint32_t* dst, __ubuf__ int32_t* soa, uint32_t active, uint32_t eta)
{
    using namespace AscendC::Reg;
    const uint32_t bits = eta == 2 ? 3 : 4, words = bits * 8;
#pragma nounroll
    for (uint16_t off = 0; off < active * words; off += 64) {
        uint32_t remain = active * words - off;
        MaskReg mask = UpdateMask<uint32_t>(remain);
        RegTensor<uint32_t> linear, poly, word, bit, index, shift, c, tmp, jindex, value, out;
        Arange((RegTensor<int32_t>&)linear, int32_t(0));
        Adds(linear, linear, uint32_t(off), mask);
        if (eta == 2) {
            Duplicate(c, 2731U);
            Mul(poly, linear, c, mask);
            ShiftRights(poly, poly, int16_t(16), mask);
            Duplicate(c, 24U);
            Mul(tmp, poly, c, mask);
            Sub(word, linear, tmp, mask);
        } else {
            ShiftRights(poly, linear, int16_t(5), mask);
            Duplicate(c, 31U);
            And(word, linear, c, mask);
        }
        ShiftLefts(bit, word, int16_t(5), mask);
        Duplicate(c, (65536U + bits - 1) / bits);
        Mul(index, bit, c, mask);
        ShiftRights(index, index, int16_t(16), mask);
        Duplicate(c, bits);
        Mul(tmp, index, c, mask);
        Sub(shift, bit, tmp, mask);
        ShiftLefts(index, index, int16_t(6), mask);
        Add(index, index, poly, mask);
        EtaPackWord(out, soa, index, shift, bits, eta, mask);
        StoreAlign(dst + off, out, mask);
    }
}

// Gather public mapped eta rows into compact ordinary-coefficient AoS S2.
// At most 36 rows occur in any 64-task interval of supported parameter sets.
__simd_vf__ inline void EtaGatherMappedRows(
    __ubuf__ int32_t* dst, __ubuf__ int32_t* soa, __ubuf__ uint32_t* laneMap, uint32_t rows)
{
    using namespace AscendC::Reg;
    MaskReg mask = CreateMask<int32_t>();
#pragma nounroll
    for (uint16_t off = 0; off < rows * 256; off += 64) {
        RegTensor<uint32_t> linear, row, k, c, index, sourceRow;
        RegTensor<int32_t> value;
        Arange((RegTensor<int32_t>&)linear, int32_t(0));
        Adds(linear, linear, uint32_t(off), mask);
        ShiftRights(row, linear, int16_t(8), mask);
        Gather(sourceRow, laneMap, row, mask);
        Duplicate(c, 255U);
        And(k, linear, c, mask);
        ShiftLefts(index, k, int16_t(6), mask);
        Add(index, index, sourceRow, mask);
        Gather(value, soa, index, mask);
        StoreAlign(dst + off, value, mask);
    }
}

// Keep exact nonce assignment: S1 uses 0..l-1; S2 uses l..l+k-1.
__simd_vf__ inline void EtaNonceBase(__ubuf__ uint32_t* state, uint32_t active, uint32_t base)
{
    using namespace AscendC::Reg;
    uint32_t n = active;
    MaskReg mask = UpdateMask<uint32_t>(n);
    RegTensor<uint32_t> a;
    LoadAlign(a, state + 16 * 64);
    Adds(a, a, base, mask);
    StoreAlign(state + 16 * 64, a, mask);
}
__simd_vf__ inline void EtaGatherPolynomial(__ubuf__ int32_t* dst, __ubuf__ int32_t* soa, uint32_t stream)
{
    using namespace AscendC::Reg;
    MaskReg mask = CreateMask<int32_t>();
#pragma nounroll
    for (uint16_t chunk = 0; chunk < 4; ++chunk) {
        RegTensor<uint32_t> index;
        RegTensor<int32_t> value;
        Arange((RegTensor<int32_t>&)index, int32_t(0));
        Adds(index, index, uint32_t(chunk * 64), mask);
        ShiftLefts(index, index, int16_t(6), mask);
        Adds(index, index, stream, mask);
        Gather(value, soa, index, mask);
        StoreAlign(dst + chunk * 64, value, mask);
    }
}

} // namespace
#endif
