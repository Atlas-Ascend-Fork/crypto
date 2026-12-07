/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once
#include "cann_crypto/sm4.h"

namespace cann_crypto::sm4 {
enum class Operation : uint32_t { Encrypt, Decrypt, Ctr, CbcEncrypt, CbcDecrypt, CfbEncrypt, CfbDecrypt, Ofb };
constexpr uint32_t SmallTileBytes = 256;
constexpr uint32_t LargeTileBytes = 1024;
constexpr uint32_t LargeTileThreshold = 256 * 1024;
constexpr uint32_t DmaBytes = 32;

struct Counter {
    uint32_t hi, midHi, midLo, lo;
};

// Host-validated metadata. All data pointers in the batch refer to GM.
struct Job {
    const CannCryptoSm4Batch& batch;
    uint32_t stride;
    Operation operation;
    void* stream;
};

int32_t RunDevice(const Job& job);
} // namespace cann_crypto::sm4
