/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_ML_KEM_DEVICE_H
#define CANN_CRYPTO_ML_KEM_DEVICE_H

#include "cann_crypto/ml_kem.h"
#include "ml_kem_launch.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Device executor used when the library is built with CANN. Buffers follow the public ABI. */
int32_t CannCryptoMlKemDeviceKeyGen(CannCryptoMlKemParam param, uint8_t *publicKeys, uint8_t *secretKeys,
                                    const uint8_t *coins, uint32_t batch, void *stream);
int32_t CannCryptoMlKemDeviceEncaps(CannCryptoMlKemParam param, uint8_t *ciphertexts, uint8_t *sharedSecrets,
                                    const uint8_t *publicKeys, const uint8_t *coins, uint32_t batch, void *stream);
int32_t CannCryptoMlKemDeviceDecaps(CannCryptoMlKemParam param, uint8_t *sharedSecrets, const uint8_t *secretKeys,
                                    const uint8_t *ciphertexts, uint32_t batch, void *stream);

#ifdef __cplusplus
}
#endif

#endif /* CANN_CRYPTO_ML_KEM_DEVICE_H */
