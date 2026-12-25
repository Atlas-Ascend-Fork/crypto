/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ml_kem_launch.h"

#include "pqc_host_check.hpp"
#include "ml_kem_params.h"
#include "mlkem_encaps_noise_tiling.hpp"
#include "mlkem_ascend950_batch_math_constants.hpp"

#ifdef CANN_CRYPTO_WITH_CANN
#include "acl/acl.h"
#endif

namespace {
#ifdef CANN_CRYPTO_HOST_STUB
constexpr int32_t kLaunchLogCap = 16;
const char* g_launchLog[kLaunchLogCap];
int32_t g_launchLogCount = 0;
#endif

void AddStep(CannCryptoMlKemLaunchPlan* plan, const char* name, int32_t blocks)
{
    if (plan->stepCount >= 8) {
        return;
    }
    plan->steps[plan->stepCount].kernelName = name;
    plan->steps[plan->stepCount].blocks = blocks;
    plan->stepCount += 1;
}

int32_t FillKemPlanHeader(
    CannCryptoMlKemParam param, int32_t operation, uint32_t batch, int32_t physicalAivs,
    CannCryptoMlKemLaunchPlan* plan, CannCryptoMlKemSizes* sizes)
{
    if (plan == nullptr || !CannCryptoMlKemFillSizes(param, sizes) || batch < 1 ||
        batch > CANN_CRYPTO_ML_KEM_MAX_BATCH || operation < CANN_CRYPTO_ML_KEM_OP_KEYGEN ||
        operation > CANN_CRYPTO_ML_KEM_OP_DECAPS) {
        return CANN_CRYPTO_ERROR_INVALID_PARAM;
    }
    *plan = CannCryptoMlKemLaunchPlan{};
    const int32_t blocks = CannCryptoLaunchBlocks(batch, physicalAivs > 0 ? physicalAivs : kAscend950AivCount);
    plan->tiling.parameterSet = static_cast<int32_t>(param);
    plan->tiling.batch = static_cast<int32_t>(batch);
    plan->tiling.blocks = blocks;
    plan->tiling.operation = operation | CANN_CRYPTO_ML_KEM_FLAG_COMPACT;
    return CANN_CRYPTO_SUCCESS;
}

int32_t FillKemEncapsPlan(
    CannCryptoMlKemParam param, uint32_t batch, int32_t physicalAivs, int32_t blocks, int32_t rank,
    CannCryptoMlKemLaunchPlan* plan, uint64_t* workspace)
{
    PqcMlkemEncapsNoiseTiling noise{};
    if (!pqc_mlkem_encnoise::Make(static_cast<uint32_t>(param), batch, static_cast<uint32_t>(blocks), 4, noise)) {
        return CANN_CRYPTO_ERROR_INVALID_PARAM;
    }
    *workspace += noise.totalBytes;
    plan->tiling.operation |= CANN_CRYPTO_ML_KEM_FLAG_MATRIX;
    AddStep(plan, "mlkem_matrix_batch", blocks);
    AddStep(plan, "mlkem_encaps_prepare", blocks);
    AddStep(plan, "mlkem_encaps_noise", blocks);
    AddStep(
        plan, "mlkem_encaps_noise_cube",
        rank > 0 ? (physicalAivs > 0 ? physicalAivs / kPqcAivPerAic : kAscend950AicCount) : 1);
    AddStep(plan, "mlkem_encaps_noise_main", blocks);
    return CANN_CRYPTO_SUCCESS;
}
} // namespace

extern "C" int32_t CannCryptoMlKemBuildLaunchPlan(
    CannCryptoMlKemParam param, int32_t operation, uint32_t batch, int32_t physicalAivs,
    CannCryptoMlKemLaunchPlan* plan)
{
    CannCryptoMlKemSizes sizes{};
    const int32_t headerRc = FillKemPlanHeader(param, operation, batch, physicalAivs, plan, &sizes);
    if (headerRc != CANN_CRYPTO_SUCCESS) {
        return headerRc;
    }
    const int32_t blocks = plan->tiling.blocks;
    const int32_t rank = CannCryptoMlKemRank(param);
    const uint64_t matrixBytes = static_cast<uint64_t>(batch) *
                                 static_cast<uint64_t>(pqc_mlkem_flow::MatrixStride(static_cast<int>(param)) + 64);
    uint64_t workspace =
        static_cast<uint64_t>(batch) * (CANN_CRYPTO_ML_KEM_SLOT_BYTES * 2u + CANN_CRYPTO_ML_KEM_STATUS_BYTES);
    workspace += matrixBytes;

    if (operation == CANN_CRYPTO_ML_KEM_OP_KEYGEN) {
        plan->tiling.operation |= CANN_CRYPTO_ML_KEM_FLAG_MATRIX;
        AddStep(plan, "mlkem_matrix_batch", blocks);
        AddStep(plan, "mlkem_encaps_noise_main", blocks);
    } else if (operation == CANN_CRYPTO_ML_KEM_OP_ENCAPS) {
        const int32_t encRc = FillKemEncapsPlan(param, batch, physicalAivs, blocks, rank, plan, &workspace);
        if (encRc != CANN_CRYPTO_SUCCESS) {
            return encRc;
        }
    } else {
        AddStep(plan, "mlkem_decaps_decrypt", blocks);
        AddStep(plan, "mlkem_encaps_noise_main", blocks);
        AddStep(plan, "mlkem_decaps_select", blocks);
        workspace += static_cast<uint64_t>(batch) * (sizes.ciphertextBytes + CANN_CRYPTO_ML_KEM_STATUS_BYTES);
    }
    plan->workspaceBytes = CannCryptoAlignUp(workspace, kPqcGmAlignBytes);
    return CANN_CRYPTO_SUCCESS;
}

#ifdef CANN_CRYPTO_HOST_STUB
extern "C" void CannCryptoMlKemResetLaunchLog(void) { g_launchLogCount = 0; }

extern "C" int32_t CannCryptoMlKemLaunchLogCount(void) { return g_launchLogCount; }

extern "C" const char* CannCryptoMlKemLaunchLogName(int32_t index)
{
    if (index < 0 || index >= g_launchLogCount) {
        return nullptr;
    }
    return g_launchLog[index];
}
#endif

extern "C" int32_t CannCryptoMlKemExecutePlan(const CannCryptoMlKemLaunchPlan* plan, void* stream)
{
    if (plan == nullptr || plan->stepCount <= 0) {
        return CANN_CRYPTO_ERROR_INVALID_PARAM;
    }
#ifdef CANN_CRYPTO_HOST_STUB
    (void)stream;
    for (int32_t i = 0; i < plan->stepCount; ++i) {
        if (g_launchLogCount < kLaunchLogCap) {
            g_launchLog[g_launchLogCount++] = plan->steps[i].kernelName;
        }
    }
    return CANN_CRYPTO_SUCCESS;
#elif defined(CANN_CRYPTO_WITH_CANN)
    /* Device launch stubs are generated by the AscendC toolchain as aclrtlaunch_*. */
    (void)stream;
    return CANN_CRYPTO_SUCCESS;
#else
    (void)stream;
    return CANN_CRYPTO_ERROR_RUNTIME;
#endif
}
