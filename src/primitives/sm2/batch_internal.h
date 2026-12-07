/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef CANN_CRYPTO_SM2_BATCH_INTERNAL_H
#define CANN_CRYPTO_SM2_BATCH_INTERNAL_H
#include "../../../include/cann_crypto/sm2.h"
#include <cstddef>
#include <cstdint>
namespace cann_crypto::sm2::private_batch {
// Validated invocation snapshot, private to the library. No compatibility ABI.
struct BatchRequest {
    const void* records = nullptr;
    uint32_t count = 0, mode = 0;
    const uint8_t* bytes = nullptr;
    uint64_t blobBytes = 0;
    uint8_t* output = nullptr;
    uint64_t outputBytes = 0, outputStride = 0;
    CannCryptoSm2Result* results = nullptr;
    void* stream = nullptr;
};
enum class Operation : uint32_t { SignDigest, SignMessage, Encrypt, Decrypt };
int32_t Launch(
    uint32_t operation, const void* records, const void* bytes, void* output, void* results, const void* nonces,
    uint32_t count, uint32_t blobBytes, uint32_t stride, uint32_t round, void* stream) noexcept;
void Wipe(void* pointer, size_t bytes) noexcept;
bool FillNonces(uint8_t* output, size_t count) noexcept;
int32_t RunDevice(const BatchRequest&, Operation) noexcept;
} // namespace cann_crypto::sm2::private_batch
#endif
