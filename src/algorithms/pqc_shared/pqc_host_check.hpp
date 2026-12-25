/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_PQC_HOST_CHECK_HPP
#define CANN_CRYPTO_PQC_HOST_CHECK_HPP

#include "cann_crypto/cann_crypto.h"

#include <cstdint>
#include <cstddef>

inline bool CannCryptoBuffersOverlap(const void* a, uint64_t aBytes, const void* b, uint64_t bBytes)
{
    if (a == nullptr || b == nullptr || aBytes == 0 || bBytes == 0) {
        return false;
    }
    const auto a0 = reinterpret_cast<uintptr_t>(a);
    const auto b0 = reinterpret_cast<uintptr_t>(b);
    const auto a1 = a0 + aBytes;
    const auto b1 = b0 + bBytes;
    return a0 < b1 && b0 < a1;
}

inline uint64_t CannCryptoAlignUp(uint64_t value, uint64_t align)
{
    if (align == 0) {
        return value;
    }
    return (value + align - 1u) / align * align;
}

inline int32_t CannCryptoLaunchBlocks(uint32_t batch, int32_t physicalAivs)
{
    if (batch == 0 || physicalAivs <= 0) {
        return 0;
    }
    return static_cast<int32_t>(
        batch < static_cast<uint32_t>(physicalAivs) ? batch : static_cast<uint32_t>(physicalAivs));
}

#endif /* CANN_CRYPTO_PQC_HOST_CHECK_HPP */
