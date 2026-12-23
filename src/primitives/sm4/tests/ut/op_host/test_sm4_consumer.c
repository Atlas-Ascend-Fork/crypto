/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "cann_crypto/sm4.h"
#include <stddef.h>

_Static_assert(CANN_CRYPTO_SM4_ABI_VERSION == 1U, "SM4 public ABI");

int main(void)
{
    const CannCryptoSm4Batch zero = {0};
    if (CannCryptoSm4EncryptBatchDevice(&zero, NULL) != CANN_CRYPTO_SM4_SUCCESS ||
        CannCryptoSm4DecryptBatchDevice(&zero, NULL) != CANN_CRYPTO_SM4_SUCCESS) {
        return 1;
    }
    if (CannCryptoSm4EncryptBatchDevice(NULL, NULL) != CANN_CRYPTO_SM4_BAD_ARGUMENT ||
        CannCryptoSm4DecryptBatchDevice(NULL, NULL) != CANN_CRYPTO_SM4_BAD_ARGUMENT) {
        return 2;
    }
#if defined(SM4_EXPECT_HOST_ONLY)
    _Alignas(32) uint8_t input[32] = {0}, output[32] = {0};
    uint8_t key[16] = {0};
    int32_t status = -1;
    CannCryptoSm4Batch job = {CANN_CRYPTO_SM4_ECB, 1, 16, key, NULL, input, output, sizeof(output), &status};
    if (CannCryptoSm4EncryptBatchDevice(&job, output) != CANN_CRYPTO_SM4_NOT_SUPPORTED ||
        CannCryptoSm4DecryptBatchDevice(&job, output) != CANN_CRYPTO_SM4_NOT_SUPPORTED || status != -1) {
        return 3;
    }
#endif
    return 0;
}
