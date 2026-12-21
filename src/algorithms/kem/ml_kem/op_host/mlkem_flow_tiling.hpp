/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once
#include <stdint.h>
struct PqcMlkemFlowTiling {
    int32_t parameterSet;
    int32_t operation;
    int32_t batch;
    int32_t blocks;
};
static_assert(sizeof(PqcMlkemFlowTiling) == 16, "ML-KEM flow ABI changed");
#ifndef PQC_MLKEM_TILING_FN
#define PQC_MLKEM_TILING_FN inline constexpr
#endif
namespace pqc_mlkem_flow {
constexpr int kBufferBytes = 8192;
constexpr int kInputCoins = 0, kInputPk = 64, kInputSk = 1632, kInputCt = 4800;
constexpr int kOutputPk = 0, kOutputSk = 1568, kOutputCt = 4736, kOutputSs = 6304;
PQC_MLKEM_TILING_FN int PublicKeyBytes(int p) { return 384 * (p == 512 ? 2 : p == 768 ? 3 : 4) + 32; }
PQC_MLKEM_TILING_FN int SecretKeyBytes(int p) { return 768 * (p == 512 ? 2 : p == 768 ? 3 : 4) + 96; }
PQC_MLKEM_TILING_FN int CiphertextBytes(int p) { return p == 512 ? 768 : p == 768 ? 1088 : 1568; }
PQC_MLKEM_TILING_FN int MatrixStride(int p)
{
    const int k = p == 512 ? 2 : p == 768 ? 3 : 4;
    return k * k * 1024;
}
PQC_MLKEM_TILING_FN int InputStride(int p, int op)
{
    return op == 0 ? 64 : op == 1 ? 64 + PublicKeyBytes(p) : SecretKeyBytes(p) + CiphertextBytes(p);
}
PQC_MLKEM_TILING_FN int OutputStride(int p, int op)
{
    return op == 0 ? PublicKeyBytes(p) + SecretKeyBytes(p) : op == 1 ? CiphertextBytes(p) + 32 : 32;
}
} // namespace pqc_mlkem_flow
