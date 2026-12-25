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
 * ML-DSA challenge (c-tilde) sampling vector primitive.
 *
 * Used by mldsa_flow during Sign/Verify to build the sparse challenge polynomial.
 * Serves the batch path where one AIV owns one independent request.
 */
#pragma once
#include "kernel_operator.h"
#include "pqc_keccak_single.hpp"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace ascend_pqc {
/** 对已在寄存器中的 digest/状态做 SHAKE 填充。 */
__simd_callee__ inline void DsaChallengePadState(
    AscendC::Reg::RegTensor<uint32_t>& a, AscendC::Reg::RegTensor<uint32_t>& source, uint32_t digestWords,
    AscendC::Reg::MaskReg& mask)
{
    using namespace AscendC::Reg;
    RegTensor<uint32_t> lane, zero, pad;
    RegTensor<int32_t> ilane;
    Arange(ilane, int32_t(0));
    lane = (RegTensor<uint32_t>&)ilane;
    Duplicate(zero, 0U);
    uint32_t count = digestWords;
    MaskReg valid = UpdateMask<uint32_t>(count), atPad, atEnd;
    Select(a, source, zero, valid);
    Compares<uint32_t, AscendC::CMPMODE::EQ>(atPad, lane, digestWords, mask);
    Duplicate(pad, 0x1fU);
    Select(pad, pad, zero, atPad);
    Xor(a, a, pad, mask);
    Compares<uint32_t, AscendC::CMPMODE::EQ>(atEnd, lane, 33U, mask);
    Duplicate(pad, 0x80000000U);
    Select(pad, pad, zero, atEnd);
    Xor(a, a, pad, mask);
}

/** 将 digest 填入 Keccak 状态并做 SHAKE 填充。 */
__simd_callee__ inline void DsaChallengePadDigest(
    AscendC::Reg::RegTensor<uint32_t>& a, __ubuf__ uint32_t* digest, uint32_t digestWords, AscendC::Reg::MaskReg& mask)
{
    using namespace AscendC::Reg;
    RegTensor<uint32_t> u;
    LoadAlign(u, digest);
    DsaChallengePadState(a, u, digestWords, mask);
}

/** 对单个 Keccak 状态做 24 轮置换。 */
__simd_callee__ inline void DsaChallengePermute(
    AscendC::Reg::RegTensor<uint32_t>& a, __ubuf__ uint32_t* table, AscendC::Reg::MaskReg& mask)
{
#pragma nounroll
    for (uint16_t round = 0; round < 24; ++round)
        KeccakSingleRound(a, table, round, mask);
}

__simd_vf__ inline void DsaChallengeInitVF(
    __ubuf__ uint32_t* state, __ubuf__ uint32_t* digest, uint32_t digestWords, __ubuf__ uint32_t* table)
{
    using namespace AscendC::Reg;
    MaskReg mask = CreateMask<uint32_t>();
    RegTensor<uint32_t> a;
    DsaChallengePadDigest(a, digest, digestWords, mask);
    DsaChallengePermute(a, table, mask);
    StoreAlign(state, a, mask);
}

/** 挑战哈希：吸收一个 rate 块。 */
__simd_callee__ inline void DsaChallengeAbsorbRate(
    AscendC::Reg::RegTensor<uint32_t>& a, __ubuf__ uint32_t* input, uint16_t step, uint32_t rateWords,
    AscendC::Reg::RegTensor<uint32_t>& index, AscendC::Reg::MaskReg& mask)
{
    using namespace AscendC::Reg;
    uint32_t count = rateWords;
    MaskReg inputMask = UpdateMask<uint32_t>(count);
    RegTensor<uint32_t> u, target;
    Duplicate(u, uint32_t(0));
    Adds(target, index, uint32_t(step * rateWords), mask);
    Gather(u, input, target, inputMask);
    Xor(a, a, u, mask);
}

/** 挑战哈希：挤出一段输出。 */
__simd_callee__ inline void DsaChallengeScatterOut(
    __ubuf__ uint32_t* output, AscendC::Reg::RegTensor<uint32_t>& a, uint32_t generated, uint32_t outputWords,
    uint32_t rateWords, AscendC::Reg::RegTensor<uint32_t>& index, AscendC::Reg::MaskReg& mask)
{
    using namespace AscendC::Reg;
    uint32_t count = outputWords - generated;
    if (count > rateWords)
        count = rateWords;
    MaskReg outMask = UpdateMask<uint32_t>(count);
    RegTensor<uint32_t> target;
    Adds(target, index, uint32_t(generated), mask);
    Scatter(output, a, target, outMask);
}

__simd_vf__ inline void DsaChallengeHashVF(
    __ubuf__ uint32_t* input, __ubuf__ uint32_t* nextState, __ubuf__ uint32_t* table, __ubuf__ uint32_t* output,
    uint32_t inputWords, uint32_t outputWords, uint32_t rateWords)
{
    using namespace AscendC::Reg;
    MaskReg mask = CreateMask<uint32_t>();
    RegTensor<uint32_t> a, index;
    Duplicate(a, uint32_t(0));
    Arange((RegTensor<int32_t>&)index, int32_t(0));
#pragma nounroll
    for (uint16_t step = 0; step < inputWords / rateWords + (outputWords + rateWords - 1) / rateWords - 1; ++step) {
        if (step < inputWords / rateWords)
            DsaChallengeAbsorbRate(a, input, step, rateWords, index, mask);
        DsaChallengePermute(a, table, mask);
        if (step + 1 >= inputWords / rateWords) {
            const uint32_t generated = (step + 1 - inputWords / rateWords) * rateWords;
            DsaChallengeScatterOut(output, a, generated, outputWords, rateWords, index, mask);
        }
    }
    DsaChallengePadState(a, a, outputWords, mask);
    DsaChallengePermute(a, table, mask);
    StoreAlign(nextState, a, mask);
}
} // namespace ascend_pqc
#endif
