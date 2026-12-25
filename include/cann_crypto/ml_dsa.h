/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_ML_DSA_H
#define CANN_CRYPTO_ML_DSA_H

#include "cann_crypto/cann_crypto.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    CANN_CRYPTO_ML_DSA_44 = 44,
    CANN_CRYPTO_ML_DSA_65 = 65,
    CANN_CRYPTO_ML_DSA_87 = 87
} CannCryptoMlDsaParam;

typedef struct {
    uint32_t publicKeyBytes;
    uint32_t secretKeyBytes;
    uint32_t signatureBytes;
    uint32_t seedBytes;
    uint32_t randomnessBytes;
} CannCryptoMlDsaSizes;

/*
 * Device-resident equal-length batch ABI.
 * Message and context lengths must be uniform across the batch.
 * Sign consumes secret keys and 32-byte randomness; Verify consumes public keys
 * and writes a per-request status word (0 = accept).
 */
int32_t CannCryptoMlDsaGetSizes(CannCryptoMlDsaParam param, CannCryptoMlDsaSizes* sizes);

int32_t CannCryptoMlDsaGetWorkspaceSize(
    CannCryptoMlDsaParam param, uint32_t batch, uint32_t messageBytes, uint32_t contextBytes, uint64_t* workspaceBytes);

int32_t CannCryptoMlDsaKeyGen(
    CannCryptoMlDsaParam param, uint8_t* publicKeys, uint8_t* secretKeys, const uint8_t* seeds, uint32_t batch,
    void* workspace, uint64_t workspaceBytes, void* stream);

int32_t CannCryptoMlDsaSign(
    CannCryptoMlDsaParam param, uint8_t* signatures, const uint8_t* messages, uint32_t messageBytes,
    const uint8_t* contexts, uint32_t contextBytes, const uint8_t* secretKeys, const uint8_t* randomness,
    uint32_t batch, void* workspace, uint64_t workspaceBytes, void* stream);

int32_t CannCryptoMlDsaVerify(
    CannCryptoMlDsaParam param, int32_t* verifyStatus, const uint8_t* messages, uint32_t messageBytes,
    const uint8_t* contexts, uint32_t contextBytes, const uint8_t* publicKeys, const uint8_t* signatures,
    uint32_t batch, void* workspace, uint64_t workspaceBytes, void* stream);

#ifdef __cplusplus
}
#endif

#endif /* CANN_CRYPTO_ML_DSA_H */
