/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/**
 * ML-KEM batch host/device tiling ABI (16 bytes; do not change field order or size).
 *
 * Fields:
 *   parameterSet — 512 / 768 / 1024
 *   operation    — low 8 bits select KeyGen/Encaps/Decaps; high bits are path/strategy flags
 *   batch        — request count B for this API call
 *   blocks       — ACL launch block count, typically min(B, physical AIV count)
 *
 * Namespace helpers: object byte lengths and input/output strides for host packing and kernel
 * addressing.
 */
#pragma once
#include <stdint.h>
#include "mlkem_ascend950_batch_math_constants.hpp"

// Host builds keep ordinary inline helpers. Device builds mark the same
// helpers __aicore__ so kernels and host code share one header.
// Kernel translation units define MLKEM_KERNEL_TU and need __aicore__ helpers.
// Host launch code and the .asc runtime call the same helpers, so those builds
// must keep them as ordinary inline functions.
#if defined(MLKEM_KERNEL_TU) && defined(__aicore__)
#define MLKEM_HOST_DEVICE __aicore__
#else
#define MLKEM_HOST_DEVICE
#endif

/* FIPS 203 packed polynomial and seed sizes. */
constexpr int kMlKemPublicKeyPolyBytes = 384; /* 12-bit packed polynomial. */
constexpr int kMlKemSecretKeyPolyBytes = 768; /* 12-bit s plus 12-bit t fragment accounting. */
constexpr int kMlKemSeedBytes = 32;
constexpr int kMlKemSlotBytes = 8192;
struct PqcMlkemFlowTiling {
    int32_t parameterSet;
    int32_t operation;
    int32_t batch;
    int32_t blocks;
};
static_assert(sizeof(PqcMlkemFlowTiling) == 16, "ML-KEM flow ABI changed");
namespace pqc_mlkem_flow {
constexpr int kBufferBytes = kMlKemSlotBytes;
constexpr int kInputCoins = 0, kInputPk = 64, kInputSk = 1632, kInputCt = 4800;
constexpr int kOutputPk = 0, kOutputSk = 1568, kOutputCt = 4736, kOutputSs = 6304;
MLKEM_HOST_DEVICE inline int PublicKeyBytes(int p) {
    return kMlKemPublicKeyPolyBytes * (p == 512 ? 2 : p == 768 ? 3 : 4) + kMlKemSeedBytes;
}
MLKEM_HOST_DEVICE inline int SecretKeyBytes(int p) {
    return kMlKemSecretKeyPolyBytes * (p == 512 ? 2 : p == 768 ? 3 : 4) + 3 * kMlKemSeedBytes;
}
MLKEM_HOST_DEVICE inline int CiphertextBytes(int p) {
    return p == 512 ? 768 : p == 768 ? 1088 : 1568;
}
MLKEM_HOST_DEVICE inline int MatrixStride(int p) {
    const int k = p == 512 ? 2 : p == 768 ? 3 : 4;
    return k * k * kPqcPolyBytes;
}
MLKEM_HOST_DEVICE inline int InputStride(int p, int op) {
    return op == 0 ? 64 : op == 1 ? 64 + PublicKeyBytes(p) : SecretKeyBytes(p) + CiphertextBytes(p);
}
MLKEM_HOST_DEVICE inline int OutputStride(int p, int op) {
    return op == 0 ? PublicKeyBytes(p) + SecretKeyBytes(p) : op == 1 ? CiphertextBytes(p) + 32 : 32;
}
} // namespace pqc_mlkem_flow
