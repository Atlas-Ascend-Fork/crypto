/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_ML_KEM_LAUNCH_H
#define CANN_CRYPTO_ML_KEM_LAUNCH_H

#include "cann_crypto/ml_kem.h"
#include "mlkem_flow_tiling.hpp"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { CANN_CRYPTO_ML_KEM_OP_KEYGEN = 0, CANN_CRYPTO_ML_KEM_OP_ENCAPS = 1, CANN_CRYPTO_ML_KEM_OP_DECAPS = 2 };

enum {
    CANN_CRYPTO_ML_KEM_FLAG_COMPACT = 1024,
    CANN_CRYPTO_ML_KEM_FLAG_MATRIX = 1048576,
    CANN_CRYPTO_ML_KEM_FLAG_REENCAPS = 1073741824
};

typedef struct {
    const char* kernelName;
    int32_t blocks;
} CannCryptoMlKemLaunchStep;

typedef struct {
    PqcMlkemFlowTiling tiling;
    int32_t stepCount;
    CannCryptoMlKemLaunchStep steps[8];
    uint64_t workspaceBytes;
} CannCryptoMlKemLaunchPlan;

int32_t CannCryptoMlKemBuildLaunchPlan(
    CannCryptoMlKemParam param, int32_t operation, uint32_t batch, int32_t physicalAivs,
    CannCryptoMlKemLaunchPlan* plan);

#ifdef CANN_CRYPTO_HOST_STUB
void CannCryptoMlKemResetLaunchLog(void);
int32_t CannCryptoMlKemLaunchLogCount(void);
const char* CannCryptoMlKemLaunchLogName(int32_t index);
#endif

int32_t CannCryptoMlKemExecutePlan(const CannCryptoMlKemLaunchPlan* plan, void* stream);

#ifdef __cplusplus
}
#endif

#endif /* CANN_CRYPTO_ML_KEM_LAUNCH_H */
