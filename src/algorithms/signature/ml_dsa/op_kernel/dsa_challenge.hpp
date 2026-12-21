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
#include "../../../../primitives/keccak/op_kernel/pqc/keccak_single.hpp"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace ascend_pqc {
__simd_callee__ inline void DsaPadAndPermuteChallenge(
    AscendC::Reg::RegTensor<uint32_t>& a, uint32_t digestWords, __ubuf__ uint32_t* table, __ubuf__ uint32_t* state)
{
    using namespace AscendC::Reg;
    MaskReg mask = CreateMask<uint32_t>();
    RegTensor<uint32_t> row1, row2, row3, row4, left, right, cross;
    RegTensor<uint32_t> source, other, crossMask, next1, next2;
    RegTensor<int32_t> shl, shr;

    RegTensor<uint32_t> lane, zero, pad;
    RegTensor<int32_t> ilane;
    Arange(ilane, int32_t(0));
    lane = (RegTensor<uint32_t>&)ilane;
    Duplicate(zero, 0U);
    uint32_t count = digestWords;
    MaskReg valid = UpdateMask<uint32_t>(count), atPad, atEnd;
    Select(a, a, zero, valid);
    Compares<uint32_t, AscendC::CMPMODE::EQ>(atPad, lane, digestWords, mask);
    Duplicate(pad, 0x1fU);
    Select(pad, pad, zero, atPad);
    Xor(a, a, pad, mask);
    Compares<uint32_t, AscendC::CMPMODE::EQ>(atEnd, lane, 33U, mask);
    Duplicate(pad, 0x80000000U);
    Select(pad, pad, zero, atEnd);
    Xor(a, a, pad, mask);
    LoadKeccakIndices(
        table, row1, row2, row3, row4, left, right, cross, source, other, crossMask, next1, next2, shl, shr);
    PermuteKeccakRegister(
        table, a, mask, row1, row2, row3, row4, left, right, cross, source, other, crossMask, next1, next2, shl, shr);
    StoreAlign(state, a, mask);
}
__simd_vf__ inline void DsaChallengeInitVF(
    __ubuf__ uint32_t* state, __ubuf__ uint32_t* digest, uint32_t digestWords, __ubuf__ uint32_t* table)
{
    using namespace AscendC::Reg;
    RegTensor<uint32_t> a;
    LoadAlign(a, digest);
    DsaPadAndPermuteChallenge(a, digestWords, table, state);
}
__simd_vf__ inline void DsaChallengeHashVF(
    __ubuf__ uint32_t* input, __ubuf__ uint32_t* nextState, __ubuf__ uint32_t* table, __ubuf__ uint32_t* output,
    uint32_t inputWords, uint32_t outputWords, uint32_t rateWords)
{
    using namespace AscendC::Reg;
    RegTensor<uint32_t> a;
    KeccakHashRegister(input, table, output, inputWords, outputWords, rateWords, a);
    DsaPadAndPermuteChallenge(a, outputWords, table, nextState);
}
} // namespace ascend_pqc
#endif
