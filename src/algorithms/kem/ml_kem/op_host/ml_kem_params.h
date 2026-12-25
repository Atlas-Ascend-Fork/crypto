/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_ML_KEM_PARAMS_H
#define CANN_CRYPTO_ML_KEM_PARAMS_H

#include "cann_crypto/ml_kem.h"
#include "mlkem_ascend950_batch_math_constants.hpp"

#include <stdint.h>

/* FIPS 203 parameter-set sizes and launch limits. */
#define CANN_CRYPTO_ML_KEM_SHARED_SECRET_BYTES 32
#define CANN_CRYPTO_ML_KEM_KEYGEN_COINS_BYTES 64
#define CANN_CRYPTO_ML_KEM_ENCAPS_COINS_BYTES 32
#define CANN_CRYPTO_ML_KEM_MAX_BATCH 65536
#define CANN_CRYPTO_ML_KEM_STATUS_BYTES 32
#define CANN_CRYPTO_ML_KEM_SLOT_BYTES 8192
#define CANN_CRYPTO_ML_KEM_SEED_BYTES 32

static inline int32_t CannCryptoMlKemRank(CannCryptoMlKemParam param)
{
    if (param == CANN_CRYPTO_ML_KEM_512) {
        return 2;
    }
    if (param == CANN_CRYPTO_ML_KEM_768) {
        return 3;
    }
    if (param == CANN_CRYPTO_ML_KEM_1024) {
        return 4;
    }
    return 0;
}

static inline int CannCryptoMlKemFillSizes(CannCryptoMlKemParam param, CannCryptoMlKemSizes* sizes)
{
    const int32_t k = CannCryptoMlKemRank(param);
    if (k == 0 || sizes == 0) {
        return 0;
    }
    /* FIPS 203: ek = 384*k+32, dk = 768*k+96, ct = 32*(du*k+dv). */
    sizes->publicKeyBytes = (uint32_t)(384 * k + 32);
    sizes->secretKeyBytes = (uint32_t)(768 * k + 96);
    if (param == CANN_CRYPTO_ML_KEM_512) {
        sizes->ciphertextBytes = 768;
    } else if (param == CANN_CRYPTO_ML_KEM_768) {
        sizes->ciphertextBytes = 1088;
    } else {
        sizes->ciphertextBytes = 1568;
    }
    sizes->sharedSecretBytes = CANN_CRYPTO_ML_KEM_SHARED_SECRET_BYTES;
    sizes->keyGenCoinsBytes = CANN_CRYPTO_ML_KEM_KEYGEN_COINS_BYTES;
    sizes->encapsCoinsBytes = CANN_CRYPTO_ML_KEM_ENCAPS_COINS_BYTES;
    return 1;
}

#endif /* CANN_CRYPTO_ML_KEM_PARAMS_H */
