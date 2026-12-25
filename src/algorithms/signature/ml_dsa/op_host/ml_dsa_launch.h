/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_ML_DSA_LAUNCH_H
#define CANN_CRYPTO_ML_DSA_LAUNCH_H

#include "cann_crypto/ml_dsa.h"
#include "mldsa_batch_tiling.hpp"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { CANN_CRYPTO_ML_DSA_OP_KEYGEN = 0, CANN_CRYPTO_ML_DSA_OP_SIGN = 1, CANN_CRYPTO_ML_DSA_OP_VERIFY = 2 };

typedef struct {
    const char* kernelName;
    int32_t blocks;
} CannCryptoMlDsaLaunchStep;

typedef struct {
    PqcMldsaFlowTiling flowTiling;
    PqcMldsaKeygenTiling keygenTiling;
    int32_t stepCount;
    CannCryptoMlDsaLaunchStep steps[8];
    uint64_t workspaceBytes;
} CannCryptoMlDsaLaunchPlan;

int32_t CannCryptoMlDsaBuildLaunchPlan(
    CannCryptoMlDsaParam param, int32_t operation, uint32_t batch, uint32_t messageBytes, uint32_t contextBytes,
    int32_t physicalAivs, CannCryptoMlDsaLaunchPlan* plan);

#ifdef CANN_CRYPTO_HOST_STUB
void CannCryptoMlDsaResetLaunchLog(void);
int32_t CannCryptoMlDsaLaunchLogCount(void);
const char* CannCryptoMlDsaLaunchLogName(int32_t index);
#endif

int32_t CannCryptoMlDsaExecutePlan(const CannCryptoMlDsaLaunchPlan* plan, void* stream);

#ifdef __cplusplus
}
#endif

#endif /* CANN_CRYPTO_ML_DSA_LAUNCH_H */
