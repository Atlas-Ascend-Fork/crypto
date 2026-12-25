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
 * Batch permutation / reorder helpers (cross-request or cross-lane placement).
 */
#pragma once
#include "pqc_keccak_vector_pipeline.hpp"
#include "pqc_keccak_register_pair.hpp"
#include "pqc_keccak_plane_early.hpp"

// 0: round-wise baseline. 1/2: whole-round and four-round VF schedules.
// Modes 3..7 were retired after end-to-end regressions or compiler spills.
// 8: plane-wise early parity, two half-planes with bounded register pressure.
// 9: opt-in two-round VF using the same plane round body and parity scratch.
// Modes 8/9 require 3840 words, including 2560 parity bytes.
#include "pqc_keccak_plane_early.hpp"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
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
    auto* parity = temp + 3200;
    constexpr uint16_t rounds = 3 == 3 ? 2 : 4;
    for (uint16_t r = 0; r < 24; r += rounds) {
        asc_vf_call<ascend_pqc::RegisterPairBurst<rounds>>(state, temp, constants + 2 * r, parity);
        AscendC::PipeBarrier<PIPE_V>();
    }
}
