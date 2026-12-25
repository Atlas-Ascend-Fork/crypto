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

#include <stdio.h>

int main(void)
{
    CannCryptoMlKemSizes sizes;
    if (CannCryptoMlKemGetSizes(CANN_CRYPTO_ML_KEM_768, &sizes) != CANN_CRYPTO_SUCCESS) {
        fprintf(stderr, "GetSizes failed\n");
        return 1;
    }
    if (sizes.publicKeyBytes != 1184 || sizes.secretKeyBytes != 2400 || sizes.ciphertextBytes != 1088 ||
        sizes.sharedSecretBytes != 32) {
        fprintf(stderr, "unexpected ML-KEM-768 sizes\n");
        return 1;
    }
    return 0;
}
