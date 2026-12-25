/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "cann_crypto/ml_kem.h"

#include "pqc_host_check.hpp"
#include "ml_kem_launch.h"
#include "ml_kem_params.h"
#include "mlkem_ascend950_batch_math_constants.hpp"
#if defined(CANN_CRYPTO_WITH_CANN)
#include "ml_kem_device.h"
#endif

namespace {
int32_t ValidateCommon(
    CannCryptoMlKemParam param, uint32_t batch, void* workspace, uint64_t workspaceBytes, void* stream,
    CannCryptoMlKemSizes* sizes, CannCryptoMlKemLaunchPlan* plan, int32_t operation)
{
    if (!CannCryptoMlKemFillSizes(param, sizes) || batch < 1 || batch > CANN_CRYPTO_ML_KEM_MAX_BATCH ||
        workspace == nullptr || stream == nullptr) {
        return CANN_CRYPTO_ERROR_INVALID_PARAM;
    }
    const int32_t rc = CannCryptoMlKemBuildLaunchPlan(param, operation, batch, kAscend950AivCount, plan);
    if (rc != CANN_CRYPTO_SUCCESS) {
        return rc;
    }
    if (workspaceBytes < plan->workspaceBytes) {
        return CANN_CRYPTO_ERROR_INVALID_SIZE;
    }
    return CANN_CRYPTO_SUCCESS;
}
} // namespace

extern "C" int32_t CannCryptoMlKemGetSizes(CannCryptoMlKemParam param, CannCryptoMlKemSizes* sizes)
{
    if (!CannCryptoMlKemFillSizes(param, sizes)) {
        return CANN_CRYPTO_ERROR_INVALID_PARAM;
    }
    return CANN_CRYPTO_SUCCESS;
}

extern "C" int32_t CannCryptoMlKemGetWorkspaceSize(CannCryptoMlKemParam param, uint32_t batch, uint64_t* workspaceBytes)
{
    CannCryptoMlKemLaunchPlan plan{};
    if (workspaceBytes == nullptr) {
        return CANN_CRYPTO_ERROR_INVALID_PARAM;
    }
    /* Report the maximum of the three operations so one workspace fits every call. */
    uint64_t maxBytes = 0;
    for (int32_t op = CANN_CRYPTO_ML_KEM_OP_KEYGEN; op <= CANN_CRYPTO_ML_KEM_OP_DECAPS; ++op) {
        const int32_t rc = CannCryptoMlKemBuildLaunchPlan(param, op, batch, kAscend950AivCount, &plan);
        if (rc != CANN_CRYPTO_SUCCESS) {
            return rc;
        }
        if (plan.workspaceBytes > maxBytes) {
            maxBytes = plan.workspaceBytes;
        }
    }
    *workspaceBytes = maxBytes;
    return CANN_CRYPTO_SUCCESS;
}

extern "C" int32_t CannCryptoMlKemKeyGen(
    CannCryptoMlKemParam param, uint8_t* publicKeys, uint8_t* secretKeys, const uint8_t* coins, uint32_t batch,
    void* workspace, uint64_t workspaceBytes, void* stream)
{
    CannCryptoMlKemSizes sizes{};
    CannCryptoMlKemLaunchPlan plan{};
    const int32_t rc =
        ValidateCommon(param, batch, workspace, workspaceBytes, stream, &sizes, &plan, CANN_CRYPTO_ML_KEM_OP_KEYGEN);
    if (rc != CANN_CRYPTO_SUCCESS) {
        return rc;
    }
    if (publicKeys == nullptr || secretKeys == nullptr || coins == nullptr) {
        return CANN_CRYPTO_ERROR_INVALID_PARAM;
    }
    const uint64_t pkBytes = static_cast<uint64_t>(batch) * sizes.publicKeyBytes;
    const uint64_t skBytes = static_cast<uint64_t>(batch) * sizes.secretKeyBytes;
    const uint64_t coinBytes = static_cast<uint64_t>(batch) * sizes.keyGenCoinsBytes;
    if (CannCryptoBuffersOverlap(publicKeys, pkBytes, secretKeys, skBytes) ||
        CannCryptoBuffersOverlap(publicKeys, pkBytes, coins, coinBytes) ||
        CannCryptoBuffersOverlap(secretKeys, skBytes, coins, coinBytes)) {
        return CANN_CRYPTO_ERROR_BUFFER_OVERLAP;
    }
#if defined(CANN_CRYPTO_WITH_CANN)
    return CannCryptoMlKemDeviceKeyGen(param, publicKeys, secretKeys, coins, batch, stream);
#else
    return CannCryptoMlKemExecutePlan(&plan, stream);
#endif
}

extern "C" int32_t CannCryptoMlKemEncaps(
    CannCryptoMlKemParam param, uint8_t* ciphertexts, uint8_t* sharedSecrets, const uint8_t* publicKeys,
    const uint8_t* coins, uint32_t batch, void* workspace, uint64_t workspaceBytes, void* stream)
{
    CannCryptoMlKemSizes sizes{};
    CannCryptoMlKemLaunchPlan plan{};
    const int32_t rc =
        ValidateCommon(param, batch, workspace, workspaceBytes, stream, &sizes, &plan, CANN_CRYPTO_ML_KEM_OP_ENCAPS);
    if (rc != CANN_CRYPTO_SUCCESS) {
        return rc;
    }
    if (ciphertexts == nullptr || sharedSecrets == nullptr || publicKeys == nullptr || coins == nullptr) {
        return CANN_CRYPTO_ERROR_INVALID_PARAM;
    }
    const uint64_t ctBytes = static_cast<uint64_t>(batch) * sizes.ciphertextBytes;
    const uint64_t ssBytes = static_cast<uint64_t>(batch) * sizes.sharedSecretBytes;
    if (CannCryptoBuffersOverlap(ciphertexts, ctBytes, sharedSecrets, ssBytes)) {
        return CANN_CRYPTO_ERROR_BUFFER_OVERLAP;
    }
#if defined(CANN_CRYPTO_WITH_CANN)
    return CannCryptoMlKemDeviceEncaps(param, ciphertexts, sharedSecrets, publicKeys, coins, batch, stream);
#else
    return CannCryptoMlKemExecutePlan(&plan, stream);
#endif
}

extern "C" int32_t CannCryptoMlKemDecaps(
    CannCryptoMlKemParam param, uint8_t* sharedSecrets, const uint8_t* secretKeys, const uint8_t* ciphertexts,
    uint32_t batch, void* workspace, uint64_t workspaceBytes, void* stream)
{
    CannCryptoMlKemSizes sizes{};
    CannCryptoMlKemLaunchPlan plan{};
    const int32_t rc =
        ValidateCommon(param, batch, workspace, workspaceBytes, stream, &sizes, &plan, CANN_CRYPTO_ML_KEM_OP_DECAPS);
    if (rc != CANN_CRYPTO_SUCCESS) {
        return rc;
    }
    if (sharedSecrets == nullptr || secretKeys == nullptr || ciphertexts == nullptr) {
        return CANN_CRYPTO_ERROR_INVALID_PARAM;
    }
    const uint64_t ssBytes = static_cast<uint64_t>(batch) * sizes.sharedSecretBytes;
    const uint64_t ctBytes = static_cast<uint64_t>(batch) * sizes.ciphertextBytes;
    if (CannCryptoBuffersOverlap(sharedSecrets, ssBytes, ciphertexts, ctBytes)) {
        return CANN_CRYPTO_ERROR_BUFFER_OVERLAP;
    }
#if defined(CANN_CRYPTO_WITH_CANN)
    return CannCryptoMlKemDeviceDecaps(param, sharedSecrets, secretKeys, ciphertexts, batch, stream);
#else
    return CannCryptoMlKemExecutePlan(&plan, stream);
#endif
}
