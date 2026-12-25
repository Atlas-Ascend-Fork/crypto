/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_ML_DSA_PARAMS_H
#define CANN_CRYPTO_ML_DSA_PARAMS_H

#include "cann_crypto/ml_dsa.h"
#include "mldsa_ascend950_batch_math_constants.hpp"

#include <stdint.h>

/* FIPS 204 packed sizes and launch limits. */
#define CANN_CRYPTO_ML_DSA_SEED_BYTES 32
#define CANN_CRYPTO_ML_DSA_RANDOM_BYTES 32
#define CANN_CRYPTO_ML_DSA_MAX_BATCH 16384
#define CANN_CRYPTO_ML_DSA_FLOW_WORKSPACE_BYTES (128 * 1024)
#define CANN_CRYPTO_ML_DSA_KEYGEN_WORKSPACE_BYTES 89216
#define CANN_CRYPTO_ML_DSA_STATUS_BYTES 32

typedef struct {
    int32_t k;
    int32_t l;
    int32_t eta;
    int32_t tau;
    int32_t gamma1;
    int32_t gamma2;
    int32_t beta;
    int32_t omega;
    int32_t ctildeBytes;
    int32_t etaPackedBytes;
    int32_t zPackedBytes;
    int32_t w1PackedBytes;
} CannCryptoMlDsaShape;

static inline int CannCryptoMlDsaFillSizes(CannCryptoMlDsaParam param, CannCryptoMlDsaSizes* sizes)
{
    if (sizes == 0) {
        return 0;
    }
    sizes->seedBytes = CANN_CRYPTO_ML_DSA_SEED_BYTES;
    sizes->randomnessBytes = CANN_CRYPTO_ML_DSA_RANDOM_BYTES;
    if (param == CANN_CRYPTO_ML_DSA_44) {
        sizes->publicKeyBytes = 1312;
        sizes->secretKeyBytes = 2560;
        sizes->signatureBytes = 2420;
        return 1;
    }
    if (param == CANN_CRYPTO_ML_DSA_65) {
        sizes->publicKeyBytes = 1952;
        sizes->secretKeyBytes = 4032;
        sizes->signatureBytes = 3309;
        return 1;
    }
    if (param == CANN_CRYPTO_ML_DSA_87) {
        sizes->publicKeyBytes = 2592;
        sizes->secretKeyBytes = 4896;
        sizes->signatureBytes = 4627;
        return 1;
    }
    return 0;
}

static inline void CannCryptoMlDsaFillShape44(CannCryptoMlDsaShape* shape)
{
    shape->k = 4;
    shape->l = 4;
    shape->eta = 2;
    shape->tau = 39;
    shape->gamma1 = 1 << 17;
    shape->gamma2 = (kMlDsaModulus - 1) / 88;
    shape->beta = 78;
    shape->omega = 80;
    shape->ctildeBytes = 32;
    shape->etaPackedBytes = 96;
    shape->zPackedBytes = 576;
    shape->w1PackedBytes = 192;
}

static inline void CannCryptoMlDsaFillShape65(CannCryptoMlDsaShape* shape)
{
    shape->k = 6;
    shape->l = 5;
    shape->eta = 4;
    shape->tau = 49;
    shape->gamma1 = 1 << 19;
    shape->gamma2 = (kMlDsaModulus - 1) / 32;
    shape->beta = 196;
    shape->omega = 55;
    shape->ctildeBytes = 48;
    shape->etaPackedBytes = 128;
    shape->zPackedBytes = 640;
    shape->w1PackedBytes = 128;
}

static inline void CannCryptoMlDsaFillShape87(CannCryptoMlDsaShape* shape)
{
    shape->k = 8;
    shape->l = 7;
    shape->eta = 2;
    shape->tau = 60;
    shape->gamma1 = 1 << 19;
    shape->gamma2 = (kMlDsaModulus - 1) / 32;
    shape->beta = 120;
    shape->omega = 75;
    shape->ctildeBytes = 64;
    shape->etaPackedBytes = 96;
    shape->zPackedBytes = 640;
    shape->w1PackedBytes = 128;
}

static inline int CannCryptoMlDsaFillShape(CannCryptoMlDsaParam param, CannCryptoMlDsaShape* shape)
{
    if (shape == 0) {
        return 0;
    }
    if (param == CANN_CRYPTO_ML_DSA_44) {
        CannCryptoMlDsaFillShape44(shape);
        return 1;
    }
    if (param == CANN_CRYPTO_ML_DSA_65) {
        CannCryptoMlDsaFillShape65(shape);
        return 1;
    }
    if (param == CANN_CRYPTO_ML_DSA_87) {
        CannCryptoMlDsaFillShape87(shape);
        return 1;
    }
    return 0;
}

#endif /* CANN_CRYPTO_ML_DSA_PARAMS_H */
