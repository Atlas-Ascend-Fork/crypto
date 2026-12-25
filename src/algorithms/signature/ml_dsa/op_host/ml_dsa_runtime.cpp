/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "cann_crypto/ml_dsa.h"

#include "pqc_host_check.hpp"
#include "ml_dsa_launch.h"
#include "ml_dsa_params.h"
#include "mldsa_ascend950_batch_math_constants.hpp"
#if defined(CANN_CRYPTO_WITH_CANN)
#include "ml_dsa_device.h"
#endif

extern "C" int32_t CannCryptoMlDsaGetSizes(CannCryptoMlDsaParam param, CannCryptoMlDsaSizes* sizes)
{
    if (!CannCryptoMlDsaFillSizes(param, sizes)) {
        return CANN_CRYPTO_ERROR_INVALID_PARAM;
    }
    return CANN_CRYPTO_SUCCESS;
}

extern "C" int32_t CannCryptoMlDsaGetWorkspaceSize(
    CannCryptoMlDsaParam param, uint32_t batch, uint32_t messageBytes, uint32_t contextBytes, uint64_t* workspaceBytes)
{
    CannCryptoMlDsaLaunchPlan plan{};
    if (workspaceBytes == nullptr) {
        return CANN_CRYPTO_ERROR_INVALID_PARAM;
    }
    uint64_t maxBytes = 0;
    int32_t op = CANN_CRYPTO_ML_DSA_OP_KEYGEN;
    while (op <= CANN_CRYPTO_ML_DSA_OP_VERIFY) {
        const int32_t rc =
            CannCryptoMlDsaBuildLaunchPlan(param, op, batch, messageBytes, contextBytes, kAscend950AivCount, &plan);
        if (rc != CANN_CRYPTO_SUCCESS) {
            return rc;
        }
        maxBytes = plan.workspaceBytes > maxBytes ? plan.workspaceBytes : maxBytes;
        op += 1;
    }
    *workspaceBytes = maxBytes;
    return CANN_CRYPTO_SUCCESS;
}

extern "C" int32_t CannCryptoMlDsaKeyGen(
    CannCryptoMlDsaParam param, uint8_t* publicKeys, uint8_t* secretKeys, const uint8_t* seeds, uint32_t batch,
    void* workspace, uint64_t workspaceBytes, void* stream)
{
    CannCryptoMlDsaSizes sizes{};
    CannCryptoMlDsaLaunchPlan plan{};
    if (!CannCryptoMlDsaFillSizes(param, &sizes) || publicKeys == nullptr || secretKeys == nullptr ||
        seeds == nullptr || workspace == nullptr || stream == nullptr) {
        return CANN_CRYPTO_ERROR_INVALID_PARAM;
    }
    int32_t rc =
        CannCryptoMlDsaBuildLaunchPlan(param, CANN_CRYPTO_ML_DSA_OP_KEYGEN, batch, 0, 0, kAscend950AivCount, &plan);
    if (rc != CANN_CRYPTO_SUCCESS) {
        return rc;
    }
    if (workspaceBytes < plan.workspaceBytes) {
        return CANN_CRYPTO_ERROR_INVALID_SIZE;
    }
    const uint64_t pkBytes = static_cast<uint64_t>(batch) * sizes.publicKeyBytes;
    const uint64_t skBytes = static_cast<uint64_t>(batch) * sizes.secretKeyBytes;
    if (CannCryptoBuffersOverlap(publicKeys, pkBytes, secretKeys, skBytes)) {
        return CANN_CRYPTO_ERROR_BUFFER_OVERLAP;
    }
#if defined(CANN_CRYPTO_WITH_CANN)
    return CannCryptoMlDsaDeviceKeyGen(param, publicKeys, secretKeys, seeds, batch, stream);
#else
    return CannCryptoMlDsaExecutePlan(&plan, stream);
#endif
}

extern "C" int32_t CannCryptoMlDsaSign(
    CannCryptoMlDsaParam param, uint8_t* signatures, const uint8_t* messages, uint32_t messageBytes,
    const uint8_t* contexts, uint32_t contextBytes, const uint8_t* secretKeys, const uint8_t* randomness,
    uint32_t batch, void* workspace, uint64_t workspaceBytes, void* stream)
{
    CannCryptoMlDsaSizes sizes{};
    CannCryptoMlDsaLaunchPlan plan{};
    if (!CannCryptoMlDsaFillSizes(param, &sizes) || signatures == nullptr || secretKeys == nullptr ||
        randomness == nullptr || workspace == nullptr || stream == nullptr) {
        return CANN_CRYPTO_ERROR_INVALID_PARAM;
    }
    if ((messageBytes > 0 && messages == nullptr) || (contextBytes > 0 && contexts == nullptr)) {
        return CANN_CRYPTO_ERROR_INVALID_PARAM;
    }
    int32_t rc = CannCryptoMlDsaBuildLaunchPlan(
        param, CANN_CRYPTO_ML_DSA_OP_SIGN, batch, messageBytes, contextBytes, kAscend950AivCount, &plan);
    if (rc != CANN_CRYPTO_SUCCESS) {
        return rc;
    }
    if (workspaceBytes < plan.workspaceBytes) {
        return CANN_CRYPTO_ERROR_INVALID_SIZE;
    }
    const uint64_t sigBytes = static_cast<uint64_t>(batch) * sizes.signatureBytes;
    const uint64_t skBytes = static_cast<uint64_t>(batch) * sizes.secretKeyBytes;
    if (CannCryptoBuffersOverlap(signatures, sigBytes, secretKeys, skBytes)) {
        return CANN_CRYPTO_ERROR_BUFFER_OVERLAP;
    }
#if defined(CANN_CRYPTO_WITH_CANN)
    return CannCryptoMlDsaDeviceSign(
        param, signatures, messages, messageBytes, contexts, contextBytes, secretKeys, randomness, batch, stream);
#else
    return CannCryptoMlDsaExecutePlan(&plan, stream);
#endif
}

extern "C" int32_t CannCryptoMlDsaVerify(
    CannCryptoMlDsaParam param, int32_t* verifyStatus, const uint8_t* messages, uint32_t messageBytes,
    const uint8_t* contexts, uint32_t contextBytes, const uint8_t* publicKeys, const uint8_t* signatures,
    uint32_t batch, void* workspace, uint64_t workspaceBytes, void* stream)
{
    CannCryptoMlDsaSizes sizes{};
    CannCryptoMlDsaLaunchPlan plan{};
    if (!CannCryptoMlDsaFillSizes(param, &sizes) || verifyStatus == nullptr || publicKeys == nullptr ||
        signatures == nullptr || workspace == nullptr || stream == nullptr) {
        return CANN_CRYPTO_ERROR_INVALID_PARAM;
    }
    if ((messageBytes > 0 && messages == nullptr) || (contextBytes > 0 && contexts == nullptr)) {
        return CANN_CRYPTO_ERROR_INVALID_PARAM;
    }
    int32_t rc = CannCryptoMlDsaBuildLaunchPlan(
        param, CANN_CRYPTO_ML_DSA_OP_VERIFY, batch, messageBytes, contextBytes, kAscend950AivCount, &plan);
    if (rc != CANN_CRYPTO_SUCCESS) {
        return rc;
    }
    if (workspaceBytes < plan.workspaceBytes) {
        return CANN_CRYPTO_ERROR_INVALID_SIZE;
    }
#if defined(CANN_CRYPTO_WITH_CANN)
    return CannCryptoMlDsaDeviceVerify(
        param, verifyStatus, messages, messageBytes, contexts, contextBytes, publicKeys, signatures, batch, stream);
#else
    return CannCryptoMlDsaExecutePlan(&plan, stream);
#endif
}
