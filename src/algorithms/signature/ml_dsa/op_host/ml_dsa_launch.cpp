/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ml_dsa_launch.h"

#include "pqc_host_check.hpp"
#include "ml_dsa_params.h"
#include "mldsa_ascend950_batch_math_constants.hpp"

namespace {
#ifdef CANN_CRYPTO_HOST_STUB
constexpr int32_t kLaunchLogCap = 16;
const char* g_launchLog[kLaunchLogCap];
int32_t g_launchLogCount = 0;
#endif

void AddStep(CannCryptoMlDsaLaunchPlan* plan, const char* name, int32_t blocks)
{
    if (plan->stepCount >= 8) {
        return;
    }
    plan->steps[plan->stepCount].kernelName = name;
    plan->steps[plan->stepCount].blocks = blocks;
    plan->stepCount += 1;
}

uint32_t Align32(uint32_t value) { return static_cast<uint32_t>(CannCryptoAlignUp(value, kPqcGmAlignBytes)); }

void FillDsaFlowTiling(
    CannCryptoMlDsaLaunchPlan* plan, CannCryptoMlDsaParam param, int32_t operation, uint32_t batch,
    uint32_t messageBytes, uint32_t contextBytes, const CannCryptoMlDsaSizes& sizes, const CannCryptoMlDsaShape& shape)
{
    plan->flowTiling.parameterSet = static_cast<int32_t>(param);
    plan->flowTiling.messageBytes = static_cast<int32_t>(messageBytes);
    plan->flowTiling.contextBytes = static_cast<int32_t>(contextBytes);
    plan->flowTiling.coreCount = static_cast<int32_t>(batch);
    plan->flowTiling.k = shape.k;
    plan->flowTiling.l = shape.l;
    plan->flowTiling.eta = shape.eta;
    plan->flowTiling.tau = shape.tau;
    plan->flowTiling.gamma1 = shape.gamma1;
    plan->flowTiling.gamma2 = shape.gamma2;
    plan->flowTiling.beta = shape.beta;
    plan->flowTiling.omega = shape.omega;
    plan->flowTiling.publicKeyBytes = static_cast<int32_t>(sizes.publicKeyBytes);
    plan->flowTiling.secretKeyBytes = static_cast<int32_t>(sizes.secretKeyBytes);
    plan->flowTiling.signatureBytes = static_cast<int32_t>(sizes.signatureBytes);
    plan->flowTiling.ctildeBytes = shape.ctildeBytes;
    plan->flowTiling.etaPackedBytes = shape.etaPackedBytes;
    plan->flowTiling.zPackedBytes = shape.zPackedBytes;
    plan->flowTiling.w1PackedBytes = shape.w1PackedBytes;
    plan->flowTiling.maxAttempts = operation == CANN_CRYPTO_ML_DSA_OP_SIGN ? ((65535 - shape.l) / shape.l) : 0;
    plan->flowTiling.startAttempt = 1 | 4; /* kernel erase + local workspace */
}

void FillDsaKeygenTiling(
    CannCryptoMlDsaLaunchPlan* plan, CannCryptoMlDsaParam param, uint32_t batch, int32_t blocks,
    const CannCryptoMlDsaSizes& sizes, const CannCryptoMlDsaShape& shape)
{
    plan->keygenTiling.parameterSet = static_cast<int32_t>(param);
    plan->keygenTiling.k = shape.k;
    plan->keygenTiling.l = shape.l;
    plan->keygenTiling.eta = shape.eta;
    plan->keygenTiling.coreCount = blocks;
    plan->keygenTiling.publicKeyBytes = static_cast<int32_t>(sizes.publicKeyBytes);
    plan->keygenTiling.secretKeyBytes = static_cast<int32_t>(sizes.secretKeyBytes);
    plan->keygenTiling.etaPackedBytes = shape.etaPackedBytes;
    plan->keygenTiling.batch = static_cast<int32_t>(batch);
    plan->keygenTiling.shakeStates = 64;
}

uint64_t DsaFlowWorkspace(
    uint32_t batch, int32_t operation, uint32_t messageBytes, uint32_t contextBytes, const CannCryptoMlDsaSizes& sizes)
{
    const uint32_t messageStride = Align32(messageBytes == 0 ? 1u : messageBytes);
    const uint32_t contextStride = Align32(contextBytes);
    const uint32_t signatureStride = Align32(sizes.signatureBytes);
    const uint32_t keyBytes = operation == CANN_CRYPTO_ML_DSA_OP_SIGN ? sizes.secretKeyBytes : sizes.publicKeyBytes;
    uint64_t workspace =
        static_cast<uint64_t>(batch) * (messageStride + contextStride + keyBytes + signatureStride +
                                        CANN_CRYPTO_ML_DSA_RANDOM_BYTES + CANN_CRYPTO_ML_DSA_STATUS_BYTES);
    workspace += static_cast<uint64_t>(batch) * CANN_CRYPTO_ML_DSA_FLOW_WORKSPACE_BYTES;
    return workspace;
}
} // namespace

extern "C" int32_t CannCryptoMlDsaBuildLaunchPlan(
    CannCryptoMlDsaParam param, int32_t operation, uint32_t batch, uint32_t messageBytes, uint32_t contextBytes,
    int32_t physicalAivs, CannCryptoMlDsaLaunchPlan* plan)
{
    CannCryptoMlDsaSizes sizes{};
    CannCryptoMlDsaShape shape{};
    if (plan == nullptr || !CannCryptoMlDsaFillSizes(param, &sizes) || !CannCryptoMlDsaFillShape(param, &shape) ||
        batch < 1 || batch > CANN_CRYPTO_ML_DSA_MAX_BATCH || operation < CANN_CRYPTO_ML_DSA_OP_KEYGEN ||
        operation > CANN_CRYPTO_ML_DSA_OP_VERIFY) {
        return CANN_CRYPTO_ERROR_INVALID_PARAM;
    }
    *plan = CannCryptoMlDsaLaunchPlan{};
    const int32_t aivs = physicalAivs > 0 ? physicalAivs : kAscend950AivCount;
    const int32_t blocks = CannCryptoLaunchBlocks(batch, aivs);

    FillDsaFlowTiling(plan, param, operation, batch, messageBytes, contextBytes, sizes, shape);
    FillDsaKeygenTiling(plan, param, batch, blocks, sizes, shape);

    uint64_t workspace = 0;
    if (operation == CANN_CRYPTO_ML_DSA_OP_KEYGEN) {
        AddStep(plan, "mldsa_keygen_noise_s2_batch", blocks);
        AddStep(plan, "mldsa_keygen_noise_cube", aivs / kPqcAivPerAic);
        AddStep(plan, "mldsa_keygen_matrix_batch", blocks);
        AddStep(plan, "mldsa_keygen_matrix_batch_fused", blocks);
        workspace = static_cast<uint64_t>(batch) * CANN_CRYPTO_ML_DSA_KEYGEN_WORKSPACE_BYTES;
    } else {
        workspace = DsaFlowWorkspace(batch, operation, messageBytes, contextBytes, sizes);
        if (batch >= static_cast<uint32_t>(kAscend950AivCount)) {
            plan->flowTiling.startAttempt |= 2; /* optional matrix pre-expand */
            plan->flowTiling.profile = 64;
            AddStep(plan, "mldsa_matrix_batch", aivs);
        }
        if (operation == CANN_CRYPTO_ML_DSA_OP_SIGN) {
            plan->flowTiling.operation = static_cast<int32_t>(ascend_pqc::MldsaFlowOperation::SignIndependent);
            AddStep(plan, "mldsa_flow_independent_batch", static_cast<int32_t>(batch));
        } else {
            plan->flowTiling.operation = static_cast<int32_t>(ascend_pqc::MldsaFlowOperation::VerifyIndependent);
            AddStep(plan, "mldsa_flow_independent_batch", static_cast<int32_t>(batch));
        }
    }
    plan->workspaceBytes = CannCryptoAlignUp(workspace, kPqcGmAlignBytes);
    return CANN_CRYPTO_SUCCESS;
}

#ifdef CANN_CRYPTO_HOST_STUB
extern "C" void CannCryptoMlDsaResetLaunchLog(void) { g_launchLogCount = 0; }

extern "C" int32_t CannCryptoMlDsaLaunchLogCount(void) { return g_launchLogCount; }

extern "C" const char* CannCryptoMlDsaLaunchLogName(int32_t index)
{
    if (index < 0 || index >= g_launchLogCount) {
        return nullptr;
    }
    return g_launchLog[index];
}
#endif

extern "C" int32_t CannCryptoMlDsaExecutePlan(const CannCryptoMlDsaLaunchPlan* plan, void* stream)
{
    if (plan == nullptr || plan->stepCount <= 0) {
        return CANN_CRYPTO_ERROR_INVALID_PARAM;
    }
#ifdef CANN_CRYPTO_HOST_STUB
    (void)stream;
    int32_t i = 0;
    while (i < plan->stepCount) {
        if (g_launchLogCount < kLaunchLogCap) {
            g_launchLog[g_launchLogCount] = plan->steps[i].kernelName;
            g_launchLogCount += 1;
        }
        i += 1;
    }
    return CANN_CRYPTO_SUCCESS;
#else
    (void)stream;
    return CANN_CRYPTO_ERROR_RUNTIME;
#endif
}
