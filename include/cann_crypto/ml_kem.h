/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_ML_KEM_H
#define CANN_CRYPTO_ML_KEM_H

#include "cann_crypto/cann_crypto.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    CANN_CRYPTO_ML_KEM_512 = 512,
    CANN_CRYPTO_ML_KEM_768 = 768,
    CANN_CRYPTO_ML_KEM_1024 = 1024
} CannCryptoMlKemParam;

typedef struct {
    uint32_t publicKeyBytes;
    uint32_t secretKeyBytes;
    uint32_t ciphertextBytes;
    uint32_t sharedSecretBytes;
    uint32_t keyGenCoinsBytes;
    uint32_t encapsCoinsBytes;
} CannCryptoMlKemSizes;

/*
 * Device-resident equal-length batch ABI.
 * The caller owns every buffer. The library writes outputs in request order
 * and returns after the supplied ACL stream has been synchronized.
 *
 * KeyGen: coins[batch * 64] -> pk, sk
 * Encaps: pk, coins[batch * 32] -> ct, ss
 * Decaps: sk, ct -> ss
 */
int32_t CannCryptoMlKemGetSizes(CannCryptoMlKemParam param, CannCryptoMlKemSizes* sizes);

int32_t CannCryptoMlKemGetWorkspaceSize(CannCryptoMlKemParam param, uint32_t batch, uint64_t* workspaceBytes);

int32_t CannCryptoMlKemKeyGen(
    CannCryptoMlKemParam param, uint8_t* publicKeys, uint8_t* secretKeys, const uint8_t* coins, uint32_t batch,
    void* workspace, uint64_t workspaceBytes, void* stream);

int32_t CannCryptoMlKemEncaps(
    CannCryptoMlKemParam param, uint8_t* ciphertexts, uint8_t* sharedSecrets, const uint8_t* publicKeys,
    const uint8_t* coins, uint32_t batch, void* workspace, uint64_t workspaceBytes, void* stream);

int32_t CannCryptoMlKemDecaps(
    CannCryptoMlKemParam param, uint8_t* sharedSecrets, const uint8_t* secretKeys, const uint8_t* ciphertexts,
    uint32_t batch, void* workspace, uint64_t workspaceBytes, void* stream);

#ifdef __cplusplus
}
#endif

#endif /* CANN_CRYPTO_ML_KEM_H */
