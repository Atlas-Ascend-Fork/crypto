/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_RNS_POLY_FHE_PLATFORM_H
#define CANN_CRYPTO_RNS_POLY_FHE_PLATFORM_H

#include <cstdint>
#include <cstdlib>
#include <stdexcept>

#include "tiling/platform/platform_ascendc.h"

#ifndef RNS_POLY_FHE_SOC_NAME
#define RNS_POLY_FHE_SOC_NAME "Ascend910B3"
#endif

namespace cann_crypto::rns_poly_fhe::platform {

inline uint32_t QueryDefaultVectorBlocks()
{
    auto* instance = platform_ascendc::PlatformAscendCManager::GetInstance(RNS_POLY_FHE_SOC_NAME);
    if (instance == nullptr) {
        throw std::runtime_error(RNS_POLY_FHE_SOC_NAME " platform query failed");
    }
    uint32_t cores = instance->GetCoreNumAiv();
    return cores == 0U ? 1U : cores;
}

inline uint32_t VectorBlocks()
{
    static const uint32_t blocks = [] {
        const char* value = std::getenv("CANN_RNS_POLY_FHE_VECTOR_BLOCKS");
        if (value == nullptr || *value == '\0') {
            return QueryDefaultVectorBlocks();
        }
        char* end = nullptr;
        unsigned long parsed = std::strtoul(value, &end, 10);
        if (end == value || *end != '\0' || parsed == 0UL || parsed > 65535UL || *value == '-') {
            throw std::invalid_argument("CANN_RNS_POLY_FHE_VECTOR_BLOCKS must be a positive block count in [1, 65535]");
        }
        return static_cast<uint32_t>(parsed);
    }();
    return blocks;
}

} // namespace cann_crypto::rns_poly_fhe::platform

#endif // CANN_CRYPTO_RNS_POLY_FHE_PLATFORM_H
