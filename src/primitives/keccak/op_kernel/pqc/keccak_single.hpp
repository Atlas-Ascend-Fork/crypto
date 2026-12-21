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

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace ascend_pqc {

// One Keccak state occupies 50 of the 64 uint32 elements in a vector register.
// Even/odd elements hold the low/high halves of each little-endian lane.
// The complete 24-round permutation stays inside one VF invocation.
constexpr uint32_t kKeccakSingleTableWords = 38 * 64;

__aicore__ inline void InitKeccakSingleTables(
    AscendC::LocalTensor<uint32_t> table, const uint32_t* rcLo, const uint32_t* rcHi)
{
    constexpr uint32_t rho[25] = {0,  1,  62, 28, 27, 36, 44, 6,  55, 20, 3,  10, 43,
                                  25, 39, 41, 45, 15, 21, 8,  18, 2,  61, 56, 14};
    AscendC::Duplicate(table, 0U, kKeccakSingleTableWords);
    AscendC::PipeBarrier<PIPE_ALL>();
    for (uint32_t lane = 0; lane < 25; ++lane) {
        const uint32_t x = lane % 5, y = lane / 5;
        const uint32_t destination = y + 5 * ((2 * x + 3 * y) % 5);
        const uint32_t rotation = rho[lane];
        for (uint32_t half = 0; half < 2; ++half) {
            const uint32_t i = 2 * lane + half;
            for (uint32_t row = 1; row <= 4; ++row)
                table.SetValue((row - 1) * 64 + i, (i + row * 10) % 50);
            table.SetValue(4 * 64 + i, 2 * ((x + 4) % 5) + half);
            table.SetValue(5 * 64 + i, 2 * ((x + 1) % 5) + half);
            table.SetValue(6 * 64 + i, 2 * ((x + 1) % 5) + (half ^ 1U));
            const uint32_t d = 2 * destination + half;
            const uint32_t source = 2 * lane + (half ^ (rotation >= 32 ? 1U : 0U));
            table.SetValue(7 * 64 + d, source);
            table.SetValue(8 * 64 + d, source ^ 1U);
            table.SetValue(9 * 64 + d, rotation & 31U);
            table.SetValue(10 * 64 + d, 32U - (rotation & 31U));
            table.SetValue(11 * 64 + d, (rotation & 31U) == 0 ? 0U : 0xffffffffU);
            table.SetValue(12 * 64 + i, 2 * (5 * y + (x + 1) % 5) + half);
            table.SetValue(13 * 64 + i, 2 * (5 * y + (x + 2) % 5) + half);
        }
    }
    for (uint32_t round = 0; round < 24; ++round) {
        table.SetValue((14 + round) * 64, rcLo[round]);
        table.SetValue((14 + round) * 64 + 1, rcHi[round]);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

__simd_callee__ inline void LoadKeccakIndices(
    __ubuf__ uint32_t* table, AscendC::Reg::RegTensor<uint32_t>& row1, AscendC::Reg::RegTensor<uint32_t>& row2,
    AscendC::Reg::RegTensor<uint32_t>& row3, AscendC::Reg::RegTensor<uint32_t>& row4,
    AscendC::Reg::RegTensor<uint32_t>& left, AscendC::Reg::RegTensor<uint32_t>& right,
    AscendC::Reg::RegTensor<uint32_t>& cross, AscendC::Reg::RegTensor<uint32_t>& source,
    AscendC::Reg::RegTensor<uint32_t>& other, AscendC::Reg::RegTensor<uint32_t>& crossMask,
    AscendC::Reg::RegTensor<uint32_t>& next1, AscendC::Reg::RegTensor<uint32_t>& next2,
    AscendC::Reg::RegTensor<int32_t>& shl, AscendC::Reg::RegTensor<int32_t>& shr)
{
    using namespace AscendC::Reg;
    LoadAlign(row1, table);
    LoadAlign(row2, table + 64);
    LoadAlign(row3, table + 128);
    LoadAlign(row4, table + 192);
    LoadAlign(left, table + 4 * 64);
    LoadAlign(right, table + 5 * 64);
    LoadAlign(cross, table + 6 * 64);
    LoadAlign(source, table + 7 * 64);
    LoadAlign(other, table + 8 * 64);
    LoadAlign(shl, reinterpret_cast<__ubuf__ int32_t*>(table + 9 * 64));
    LoadAlign(shr, reinterpret_cast<__ubuf__ int32_t*>(table + 10 * 64));
    LoadAlign(crossMask, table + 11 * 64);
    LoadAlign(next1, table + 12 * 64);
    LoadAlign(next2, table + 13 * 64);
}
__simd_callee__ inline void KeccakRegisterRound(
    AscendC::Reg::RegTensor<uint32_t>& a, AscendC::Reg::RegTensor<uint32_t>& w, AscendC::Reg::MaskReg& mask,
    AscendC::Reg::RegTensor<uint32_t>& row1, AscendC::Reg::RegTensor<uint32_t>& row2,
    AscendC::Reg::RegTensor<uint32_t>& row3, AscendC::Reg::RegTensor<uint32_t>& row4,
    AscendC::Reg::RegTensor<uint32_t>& left, AscendC::Reg::RegTensor<uint32_t>& right,
    AscendC::Reg::RegTensor<uint32_t>& cross, AscendC::Reg::RegTensor<uint32_t>& source,
    AscendC::Reg::RegTensor<uint32_t>& other, AscendC::Reg::RegTensor<uint32_t>& crossMask,
    AscendC::Reg::RegTensor<uint32_t>& next1, AscendC::Reg::RegTensor<uint32_t>& next2,
    AscendC::Reg::RegTensor<int32_t>& shl, AscendC::Reg::RegTensor<int32_t>& shr)
{
    using namespace AscendC::Reg;
    RegTensor<uint32_t> c, d, u, v;
    Gather(u, a, row1);
    Xor(c, a, u, mask);
#if PQC_SINGLE_THETA_TREE
    // c contains two adjacent rows. Rotating it by two contributes rows
    // two and three together, leaving only row four to merge.
    Gather(u, c, row2);
    Xor(c, c, u, mask);
#else
    Gather(u, a, row2);
    Xor(c, c, u, mask);
    Gather(u, a, row3);
    Xor(c, c, u, mask);
#endif
    Gather(u, a, row4);
    Xor(c, c, u, mask);
    Gather(d, c, left);
    Gather(u, c, right);
    Gather(v, c, cross);
    ShiftLefts(u, u, int16_t(1), mask);
    ShiftRights(v, v, int16_t(31), mask);
    Or(u, u, v, mask);
    Xor(d, d, u, mask);
    Xor(a, a, d, mask);
    Gather(u, a, source);
    Gather(v, a, other);
    ShiftLeft(u, u, shl, mask);
    ShiftRight(v, v, shr, mask);
    And(v, v, crossMask, mask);
    Or(a, u, v, mask);
    Gather(u, a, next1);
    Gather(v, a, next2);
    Not(u, u, mask);
    And(u, u, v, mask);
    Xor(a, a, u, mask);
    Xor(a, a, w, mask);
}
__simd_callee__ inline void PermuteKeccakRegister(
    __ubuf__ uint32_t* table, AscendC::Reg::RegTensor<uint32_t>& a, AscendC::Reg::MaskReg& mask,
    AscendC::Reg::RegTensor<uint32_t>& row1, AscendC::Reg::RegTensor<uint32_t>& row2,
    AscendC::Reg::RegTensor<uint32_t>& row3, AscendC::Reg::RegTensor<uint32_t>& row4,
    AscendC::Reg::RegTensor<uint32_t>& left, AscendC::Reg::RegTensor<uint32_t>& right,
    AscendC::Reg::RegTensor<uint32_t>& cross, AscendC::Reg::RegTensor<uint32_t>& source,
    AscendC::Reg::RegTensor<uint32_t>& other, AscendC::Reg::RegTensor<uint32_t>& crossMask,
    AscendC::Reg::RegTensor<uint32_t>& next1, AscendC::Reg::RegTensor<uint32_t>& next2,
    AscendC::Reg::RegTensor<int32_t>& shl, AscendC::Reg::RegTensor<int32_t>& shr)
{
    using namespace AscendC::Reg;
    RegTensor<uint32_t> w;
#pragma nounroll
    for (uint16_t round = 0; round < 24; ++round) {
        LoadAlign(w, table + (14 + round) * 64);
        KeccakRegisterRound(
            a, w, mask, row1, row2, row3, row4, left, right, cross, source, other, crossMask, next1, next2, shl, shr);
    }
}
__simd_vf__ inline void KeccakSinglePermutation(__ubuf__ uint32_t* state, __ubuf__ uint32_t* table)
{
    using namespace AscendC::Reg;
    MaskReg mask = CreateMask<uint32_t>();
    RegTensor<uint32_t> a;
    LoadAlign(a, state);
    RegTensor<uint32_t> row1, row2, row3, row4, left, right, cross;
    RegTensor<uint32_t> source, other, crossMask, next1, next2;
    RegTensor<int32_t> shl, shr;

    LoadKeccakIndices(
        table, row1, row2, row3, row4, left, right, cross, source, other, crossMask, next1, next2, shl, shr);
    PermuteKeccakRegister(
        table, a, mask, row1, row2, row3, row4, left, right, cross, source, other, crossMask, next1, next2, shl, shr);
    StoreAlign(state, a, mask);
}
__simd_vf__ inline void KeccakSingleSqueeze(
    __ubuf__ uint32_t* state, __ubuf__ uint32_t* table, __ubuf__ uint32_t* output, uint32_t outputWords,
    uint32_t rateWords)
{
    using namespace AscendC::Reg;
    MaskReg mask = CreateMask<uint32_t>();
    RegTensor<uint32_t> a;
    RegTensor<uint32_t> row1, row2, row3, row4, left, right, cross;
    RegTensor<uint32_t> source, other, crossMask, next1, next2;
    RegTensor<int32_t> shl, shr;
    LoadAlign(a, state);
    LoadKeccakIndices(
        table, row1, row2, row3, row4, left, right, cross, source, other, crossMask, next1, next2, shl, shr);
    RegTensor<uint32_t> index, target;
    Arange((RegTensor<int32_t>&)index, int32_t(0));
#pragma nounroll
    for (uint16_t generated = 0; generated < outputWords; generated += rateWords) {
        PermuteKeccakRegister(
            table, a, mask, row1, row2, row3, row4, left, right, cross, source, other, crossMask, next1, next2, shl,
            shr);
        uint32_t count = outputWords - generated;
        if (count > rateWords)
            count = rateWords;
        MaskReg outMask = UpdateMask<uint32_t>(count);
        Adds(target, index, uint32_t(generated), mask);
        Scatter(output, a, target, outMask);
    }
    StoreAlign(state, a, mask);
}
__simd_callee__ inline void KeccakHashRegister(
    __ubuf__ uint32_t* input, __ubuf__ uint32_t* table, __ubuf__ uint32_t* output, uint32_t inputWords,
    uint32_t outputWords, uint32_t rateWords, AscendC::Reg::RegTensor<uint32_t>& a)
{
    using namespace AscendC::Reg;
    MaskReg mask = CreateMask<uint32_t>();
    RegTensor<uint32_t> u;
    RegTensor<uint32_t> row1, row2, row3, row4, left, right, cross;
    RegTensor<uint32_t> source, other, crossMask, next1, next2;
    RegTensor<int32_t> shl, shr;
    Duplicate(a, uint32_t(0));
    LoadKeccakIndices(
        table, row1, row2, row3, row4, left, right, cross, source, other, crossMask, next1, next2, shl, shr);
    RegTensor<uint32_t> index, target;
    Arange((RegTensor<int32_t>&)index, int32_t(0));
#pragma nounroll
    for (uint16_t step = 0; step < inputWords / rateWords + (outputWords + rateWords - 1) / rateWords - 1; ++step) {
        if (step < inputWords / rateWords) {
            uint32_t count = rateWords;
            MaskReg inputMask = UpdateMask<uint32_t>(count);
            Duplicate(u, uint32_t(0));
            Adds(target, index, uint32_t(step * rateWords), mask);
            Gather(u, input, target, inputMask);
            Xor(a, a, u, mask);
        }
        PermuteKeccakRegister(
            table, a, mask, row1, row2, row3, row4, left, right, cross, source, other, crossMask, next1, next2, shl,
            shr);
        if (step + 1 >= inputWords / rateWords) {
            uint32_t generated = (step + 1 - inputWords / rateWords) * rateWords;
            uint32_t count = outputWords - generated;
            if (count > rateWords)
                count = rateWords;
            MaskReg outMask = UpdateMask<uint32_t>(count);
            Adds(target, index, uint32_t(generated), mask);
            Scatter(output, a, target, outMask);
        }
    }
}
__simd_vf__ inline void KeccakSingleHash(
    __ubuf__ uint32_t* input, __ubuf__ uint32_t* table, __ubuf__ uint32_t* output, uint32_t inputWords,
    uint32_t outputWords, uint32_t rateWords)
{
    AscendC::Reg::RegTensor<uint32_t> a;
    KeccakHashRegister(input, table, output, inputWords, outputWords, rateWords, a);
}
} // namespace ascend_pqc
#endif
