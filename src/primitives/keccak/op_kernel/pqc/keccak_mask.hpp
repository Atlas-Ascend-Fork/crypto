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
#include "keccak_single.hpp"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace ascend_pqc {
template <int Count>
__simd_callee__ inline void KeccakMaskRounds(
    __ubuf__ uint32_t* table, AscendC::Reg::RegTensor<uint32_t>& a0, AscendC::Reg::RegTensor<uint32_t>& a1,
    AscendC::Reg::RegTensor<uint32_t>& a2, AscendC::Reg::RegTensor<uint32_t>& a3, AscendC::Reg::RegTensor<uint32_t>& a4,
    AscendC::Reg::RegTensor<uint32_t>& a5, AscendC::Reg::RegTensor<uint32_t>& a6, AscendC::Reg::MaskReg& mask)
{
    using namespace AscendC::Reg;
    RegTensor<uint32_t> row1, row2, row3, row4, left, right, cross;
    RegTensor<uint32_t> source, other, crossMask, next1, next2;
    RegTensor<int32_t> shl, shr;
    LoadKeccakIndices(
        table, row1, row2, row3, row4, left, right, cross, source, other, crossMask, next1, next2, shl, shr);
    RegTensor<uint32_t> w;
#pragma nounroll
    for (uint16_t round = 0; round < 24; ++round) {
        LoadAlign(w, table + (14 + round) * 64);
        KeccakRegisterRound(
            a0, w, mask, row1, row2, row3, row4, left, right, cross, source, other, crossMask, next1, next2, shl, shr);
        KeccakRegisterRound(
            a1, w, mask, row1, row2, row3, row4, left, right, cross, source, other, crossMask, next1, next2, shl, shr);
        if constexpr (Count > 2)
            KeccakRegisterRound(
                a2, w, mask, row1, row2, row3, row4, left, right, cross, source, other, crossMask, next1, next2, shl,
                shr);
        if constexpr (Count > 3)
            KeccakRegisterRound(
                a3, w, mask, row1, row2, row3, row4, left, right, cross, source, other, crossMask, next1, next2, shl,
                shr);
        if constexpr (Count > 4)
            KeccakRegisterRound(
                a4, w, mask, row1, row2, row3, row4, left, right, cross, source, other, crossMask, next1, next2, shl,
                shr);
        if constexpr (Count > 5)
            KeccakRegisterRound(
                a5, w, mask, row1, row2, row3, row4, left, right, cross, source, other, crossMask, next1, next2, shl,
                shr);
        if constexpr (Count > 6)
            KeccakRegisterRound(
                a6, w, mask, row1, row2, row3, row4, left, right, cross, source, other, crossMask, next1, next2, shl,
                shr);
    }
}
// Each input state occupies 64 words. Two-stream outputs use a 256-word
// stride; the four-, five- and seven-stream layouts use 192 words.
template <int Count>
__simd_vf__ inline void KeccakMaskSqueeze(__ubuf__ uint32_t* io, __ubuf__ uint32_t* table, uint32_t outputWords)
{
    using namespace AscendC::Reg;
    static_assert(Count == 2 || Count == 4 || Count == 5 || Count == 7);
    constexpr int stride = Count == 2 ? 256 : 192;
    RegTensor<uint32_t> a0, a1, a2, a3, a4, a5, a6, index, target;
    MaskReg mask = CreateMask<uint32_t>();
    LoadAlign(a0, io + 0);
    LoadAlign(a1, io + 64);
    if constexpr (Count > 2)
        LoadAlign(a2, io + 128);
    if constexpr (Count > 3)
        LoadAlign(a3, io + 192);
    if constexpr (Count > 4)
        LoadAlign(a4, io + 256);
    if constexpr (Count > 5)
        LoadAlign(a5, io + 320);
    if constexpr (Count > 6)
        LoadAlign(a6, io + 384);
    Arange((RegTensor<int32_t>&)index, int32_t(0));
#pragma nounroll
    for (uint16_t generated = 0; generated < outputWords; generated += 34) {
        KeccakMaskRounds<Count>(table, a0, a1, a2, a3, a4, a5, a6, mask);
        uint32_t count = outputWords - generated;
        if (count > 34)
            count = 34;
        MaskReg outMask = UpdateMask<uint32_t>(count);
        Adds(target, index, uint32_t(generated), mask);
        Scatter(io + 0 * stride, a0, target, outMask);
        Scatter(io + 1 * stride, a1, target, outMask);
        if constexpr (Count > 2)
            Scatter(io + 2 * stride, a2, target, outMask);
        if constexpr (Count > 3)
            Scatter(io + 3 * stride, a3, target, outMask);
        if constexpr (Count > 4)
            Scatter(io + 4 * stride, a4, target, outMask);
        if constexpr (Count > 5)
            Scatter(io + 5 * stride, a5, target, outMask);
        if constexpr (Count > 6)
            Scatter(io + 6 * stride, a6, target, outMask);
    }
}
} // namespace ascend_pqc
#endif
