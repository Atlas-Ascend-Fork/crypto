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
#ifndef PQC_ETA_LUT
#define PQC_ETA_LUT 0
#endif
#ifndef PQC_ETA_REGISTER_LUT
#define PQC_ETA_REGISTER_LUT 0
#endif
#ifndef PQC_ETA_WORD_REGISTER
#define PQC_ETA_WORD_REGISTER 0
#endif
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace {
__simd_callee__ inline void EtaAccept(
    __ubuf__ int32_t* poly, uint32_t eta, AscendC::Reg::RegTensor<uint32_t>& u,
    AscendC::Reg::RegTensor<uint32_t>& count, AscendC::Reg::RegTensor<uint32_t>& stream,
    AscendC::Reg::RegTensor<uint32_t>& one, AscendC::Reg::RegTensor<uint32_t>& zero,
    AscendC::Reg::RegTensor<uint32_t>& etaTable, AscendC::Reg::MaskReg& m)
{
    using namespace AscendC::Reg;
    MaskReg valid, unfinished;
    RegTensor<uint32_t> c, v, index, inc, term;
    RegTensor<int32_t> value;
    Duplicate(c, 15U);
    And(u, u, c, m);
    Compares<uint32_t, AscendC::CMPMODE::LT>(valid, u, eta == 2 ? 15U : 9U, m);
    Compares<uint32_t, AscendC::CMPMODE::LT>(unfinished, count, 256U, m);
    And(valid, valid, unfinished, m);
    if (eta == 2) {
#if PQC_ETA_REGISTER_LUT || PQC_ETA_LUT
        Gather(u, etaTable, u);
#else
        Duplicate(c, 205U);
        Mul(term, u, c, m);
        ShiftRights(term, term, int16_t(10), m);
        Duplicate(c, 5U);
        Mul(term, term, c, m);
        Sub(u, u, term, m);
#endif
    }
    Duplicate(v, eta);
    Sub(value, (RegTensor<int32_t>&)v, (RegTensor<int32_t>&)u, m);
    ShiftLefts(index, count, int16_t(6), m);
    Add(index, index, stream, m);
    Scatter(poly, value, index, valid);
    Select(inc, one, zero, valid);
    Add(count, count, inc, m);
}
__simd_callee__ inline void EtaLoadTable(
    AscendC::Reg::RegTensor<uint32_t>& etaTable, __ubuf__ uint32_t* lut, uint32_t eta)
{
    using namespace AscendC::Reg;
    RegTensor<uint32_t> c, term;
#if PQC_ETA_REGISTER_LUT || PQC_ETA_LUT
#if PQC_ETA_REGISTER_LUT
    if (eta == 2) {
        // Build all entries in registers, independent of active lane count or
        // a UB LUT pointer. The reciprocal is exact on public indices 0..63.
        MaskReg tableMask = CreateMask<uint32_t>();
        Arange((RegTensor<int32_t>&)etaTable, int32_t(0));
        Duplicate(c, 205U);
        Mul(term, etaTable, c, tableMask);
        ShiftRights(term, term, int16_t(10), tableMask);
        Duplicate(c, 5U);
        Mul(term, term, c, tableMask);
        Sub(etaTable, etaTable, term, tableMask);
    }
#else
    LoadAlign(etaTable, lut);
#endif
#endif
}
__simd_vf__ inline void EtaReject(
    __ubuf__ uint32_t* state, __ubuf__ int32_t* poly, __ubuf__ uint32_t* cursors, uint32_t active, uint32_t eta,
    __ubuf__ uint32_t* lut)
{
    using namespace AscendC::Reg;
    uint32_t n = active;
    MaskReg m = UpdateMask<uint32_t>(n);
    RegTensor<uint32_t> count, stream, a, u, one, zero, etaTable;
    EtaLoadTable(etaTable, lut, eta);
    LoadAlign(count, cursors);
    Arange((RegTensor<int32_t>&)stream, int32_t(0));
    Duplicate(one, 1U);
    Duplicate(zero, 0U);
#if PQC_ETA_WORD_REGISTER == 1
#pragma nounroll
    for (uint16_t word = 0; word < 34; ++word) {
        LoadAlign(a, state + word * 64);
#pragma unroll
        for (uint16_t nibble = 0; nibble < 8; ++nibble) {
            ShiftRights(u, a, int16_t(nibble * 4), m);
            EtaAccept(poly, eta, u, count, stream, one, zero, etaTable, m);
        }
    }
#elif PQC_ETA_WORD_REGISTER == 2
#pragma nounroll
    for (uint16_t word = 0; word < 34; ++word) {
        LoadAlign(a, state + word * 64);
#pragma nounroll
        for (uint16_t byte = 0; byte < 4; ++byte) {
            RegTensor<uint32_t> byteValue;
            ShiftRights(byteValue, a, int16_t(byte * 8), m);
#pragma unroll
            for (uint16_t half = 0; half < 2; ++half) {
                ShiftRights(u, byteValue, int16_t(half * 4), m);
                EtaAccept(poly, eta, u, count, stream, one, zero, etaTable, m);
            }
        }
    }
#else
#pragma nounroll
    for (uint16_t pos = 0; pos < 136; ++pos) {
        LoadAlign(a, state + (pos / 4) * 64);
        ShiftRights(a, a, int16_t((pos % 4) * 8), m);
#pragma unroll
        for (uint16_t half = 0; half < 2; ++half) {
            ShiftRights(u, a, int16_t(half * 4), m);
            EtaAccept(poly, eta, u, count, stream, one, zero, etaTable, m);
        }
    }
#endif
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
__simd_callee__ inline void EtaPackedOffsets(
    AscendC::Reg::RegTensor<uint32_t>& poly, AscendC::Reg::RegTensor<uint32_t>& word, uint16_t off, uint32_t eta,
    AscendC::Reg::MaskReg& mask)
{
    using namespace AscendC::Reg;
    RegTensor<uint32_t> linear, c, tmp;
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
}
__simd_vf__ inline void EtaPackAll(__ubuf__ uint32_t* dst, __ubuf__ int32_t* soa, uint32_t active, uint32_t eta)
{
    using namespace AscendC::Reg;
    const uint32_t bits = eta == 2 ? 3 : 4, words = bits * 8;
#pragma nounroll
    for (uint16_t off = 0; off < active * words; off += 64) {
        uint32_t remain = active * words - off;
        MaskReg mask = UpdateMask<uint32_t>(remain);
        RegTensor<uint32_t> poly, word, bit, index, shift, c, tmp, jindex, value, out;
        EtaPackedOffsets(poly, word, off, eta, mask);
        ShiftLefts(bit, word, int16_t(5), mask);
        Duplicate(c, (65536U + bits - 1) / bits);
        Mul(index, bit, c, mask);
        ShiftRights(index, index, int16_t(16), mask);
        Duplicate(c, bits);
        Mul(tmp, index, c, mask);
        Sub(shift, bit, tmp, mask);
        ShiftLefts(index, index, int16_t(6), mask);
        Add(index, index, poly, mask);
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
