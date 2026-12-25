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
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include "tiling/platform/platform_ascendc.h"
#if __has_include("platform_config.h")
#include "platform_config.h"
#endif
#ifndef TURBOFHE_NPU_SOC_NAME
#define TURBOFHE_NPU_SOC_NAME "Ascend910B3"
#endif
namespace turbofhe_npu::platform {
inline auto* device()
{
    auto* result = platform_ascendc::PlatformAscendCManager::GetInstance(TURBOFHE_NPU_SOC_NAME);
    if (!result)
        throw std::runtime_error(TURBOFHE_NPU_SOC_NAME " platform query failed");
    return result;
}
inline uint32_t vector_blocks()
{
    // Freeze before recording graphs; a different override requires a new process.
    static const uint32_t blocks = [] {
        const char* value = std::getenv("TURBOFHE_NPU_VECTOR_BLOCKS");
        if (!value || !*value)
            return device()->GetCoreNumAiv();
        char* end = nullptr;
        unsigned long parsed = std::strtoul(value, &end, 10);
        if (*end || parsed == 0 || parsed > 65535 || *value == '-')
            throw std::invalid_argument("TURBOFHE_NPU_VECTOR_BLOCKS must be a positive block count");
        return uint32_t(parsed);
    }();
    return blocks;
}
} // namespace turbofhe_npu::platform
