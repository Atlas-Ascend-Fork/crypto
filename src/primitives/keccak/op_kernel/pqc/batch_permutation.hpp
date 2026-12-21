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
#include "keccak_vector_pipeline.hpp"
#include "../../op_host/pqc/sha3_tiling.hpp"
#ifndef PQC_BATCH_REGISTER_PAIR
#define PQC_BATCH_REGISTER_PAIR 0
#endif
#if PQC_BATCH_REGISTER_PAIR
#include "keccak_register_pair.hpp"
#include "keccak_plane_early.hpp"
#endif

// 0: round-wise baseline. 1/2: whole-round and four-round VF schedules.
// Modes 3..7 were retired after end-to-end regressions or compiler spills.
// 8: plane-wise early parity, two half-planes with bounded register pressure.
// 9: opt-in two-round VF using the same plane round body and parity scratch.
// Modes 8/9 require PQC_BATCH_TEMP_WORDS words, including 2560 parity bytes.
#ifndef PQC_BATCH_PERMUTATION_MODE
#define PQC_BATCH_PERMUTATION_MODE 0
#endif
#if PQC_BATCH_PERMUTATION_MODE == 8 || PQC_BATCH_PERMUTATION_MODE == 9
#include "keccak_plane_early.hpp"
#define PQC_BATCH_TEMP_WORDS 3840
#else
#if PQC_BATCH_REGISTER_PAIR
#define PQC_BATCH_TEMP_WORDS 3840
#else
#define PQC_BATCH_TEMP_WORDS 3200
#endif
#endif
#if PQC_BATCH_PERMUTATION_MODE >= 3 && PQC_BATCH_PERMUTATION_MODE <= 7
#error "Keccak modes 3..7 have been retired; use 0, 1, 2, 8 or 9"
#endif
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace ascend_pqc {
__aicore__ inline void InitBatchRoundConstants(AscendC::LocalTensor<uint32_t> rc)
{
#pragma nounroll
    for (uint32_t r = 0; r < 24; ++r) {
        rc.SetValue(2 * r, uint32_t(sha3::RoundConstants[r]));
        rc.SetValue(2 * r + 1, uint32_t(sha3::RoundConstants[r] >> 32));
    }
}
} // namespace ascend_pqc
// VF back edges have a shorter branch range than scalar code. Spell out the
// fixed round count instead of depending on a long vector-loop branch.
__simd_vf__ inline void PqcFourRounds(__ubuf__ uint32_t* a, __ubuf__ uint32_t* b, __ubuf__ uint32_t* c)
{
    ascend_pqc::KeccakVectorRoundPipelineBody(a, b, c, 0);
    ascend_pqc::KeccakVectorRoundPipelineBody(a, b, c, 1);
    ascend_pqc::KeccakVectorRoundPipelineBody(a, b, c, 2);
    ascend_pqc::KeccakVectorRoundPipelineBody(a, b, c, 3);
}
__simd_vf__ inline void PqcAllRounds(__ubuf__ uint32_t* a, __ubuf__ uint32_t* b, __ubuf__ uint32_t* c)
{
    ascend_pqc::KeccakVectorRoundPipelineBody(a, b, c, 0);
    ascend_pqc::KeccakVectorRoundPipelineBody(a, b, c, 1);
    ascend_pqc::KeccakVectorRoundPipelineBody(a, b, c, 2);
    ascend_pqc::KeccakVectorRoundPipelineBody(a, b, c, 3);
    ascend_pqc::KeccakVectorRoundPipelineBody(a, b, c, 4);
    ascend_pqc::KeccakVectorRoundPipelineBody(a, b, c, 5);
    ascend_pqc::KeccakVectorRoundPipelineBody(a, b, c, 6);
    ascend_pqc::KeccakVectorRoundPipelineBody(a, b, c, 7);
    ascend_pqc::KeccakVectorRoundPipelineBody(a, b, c, 8);
    ascend_pqc::KeccakVectorRoundPipelineBody(a, b, c, 9);
    ascend_pqc::KeccakVectorRoundPipelineBody(a, b, c, 10);
    ascend_pqc::KeccakVectorRoundPipelineBody(a, b, c, 11);
    ascend_pqc::KeccakVectorRoundPipelineBody(a, b, c, 12);
    ascend_pqc::KeccakVectorRoundPipelineBody(a, b, c, 13);
    ascend_pqc::KeccakVectorRoundPipelineBody(a, b, c, 14);
    ascend_pqc::KeccakVectorRoundPipelineBody(a, b, c, 15);
    ascend_pqc::KeccakVectorRoundPipelineBody(a, b, c, 16);
    ascend_pqc::KeccakVectorRoundPipelineBody(a, b, c, 17);
    ascend_pqc::KeccakVectorRoundPipelineBody(a, b, c, 18);
    ascend_pqc::KeccakVectorRoundPipelineBody(a, b, c, 19);
    ascend_pqc::KeccakVectorRoundPipelineBody(a, b, c, 20);
    ascend_pqc::KeccakVectorRoundPipelineBody(a, b, c, 21);
    ascend_pqc::KeccakVectorRoundPipelineBody(a, b, c, 22);
    ascend_pqc::KeccakVectorRoundPipelineBody(a, b, c, 23);
}
#endif
__aicore__ inline void PqcBatchPermutation(
    __ubuf__ uint32_t* state, __ubuf__ uint32_t* temp, __ubuf__ uint32_t* constants)
{
#if PQC_BATCH_REGISTER_PAIR
    auto* parity = temp + 3200;
#if PQC_BATCH_REGISTER_PAIR == 2
    asc_vf_call<ascend_pqc::PqcPlaneInit>(state, parity);
    AscendC::PipeBarrier<PIPE_V>();
#endif
#if PQC_BATCH_REGISTER_PAIR >= 3
    constexpr uint16_t rounds = PQC_BATCH_REGISTER_PAIR == 3 ? 2 : 4;
    for (uint16_t r = 0; r < 24; r += rounds) {
        asc_vf_call<ascend_pqc::RegisterPairBurst<rounds>>(state, temp, constants + 2 * r, parity);
        AscendC::PipeBarrier<PIPE_V>();
    }
#else
    for (uint16_t r = 0; r < 24; ++r) {
        asc_vf_call<ascend_pqc::RegisterPairRound<PQC_BATCH_REGISTER_PAIR == 2>>(
            state, temp, constants + 2 * r, parity);
        AscendC::PipeBarrier<PIPE_V>();
        auto* previous = state;
        state = temp;
        temp = previous;
    }
#endif
#else

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
#if PQC_BATCH_PERMUTATION_MODE == 8
    ascend_pqc::PqcPlanePermutation<true>(state, temp, constants);
#elif PQC_BATCH_PERMUTATION_MODE == 9
    ascend_pqc::PqcPlanePairPermutation(state, temp, constants);
#elif PQC_BATCH_PERMUTATION_MODE == 1
    asc_vf_call<PqcAllRounds>(state, temp, constants);
    AscendC::PipeBarrier<PIPE_V>();
#elif PQC_BATCH_PERMUTATION_MODE == 2
#pragma nounroll
    for (uint32_t group = 0; group < 6; ++group) {
        asc_vf_call<PqcFourRounds>(state, temp, constants + group * 8);
        AscendC::PipeBarrier<PIPE_V>();
    }

#else
#pragma nounroll
    for (uint32_t round = 0; round < 24; ++round) {
        asc_vf_call<ascend_pqc::KeccakVectorRoundPipeline>(state, temp, constants + 2 * round);
        AscendC::PipeBarrier<PIPE_V>();
    }
#endif
#endif
#endif
}
