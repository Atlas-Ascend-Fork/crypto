/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// Host-side platform query, used only by the independent A1 NPU build.
#ifndef CANN_CRYPTO_SM2_LAUNCH_RUNTIME_H
#define CANN_CRYPTO_SM2_LAUNCH_RUNTIME_H
#include "sm2_launch_policy.h"
#include "tiling/platform/platform_ascendc.h"
#include <cstdlib>

namespace cann_crypto::sm2::layout {
inline uint32_t AvailableAivCount()
{
    // Called after ACL initialization/device selection. No hard-coded SKU size.
    auto* platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    return platform == nullptr ? 0 : platform->GetCoreNumAiv();
}
inline uint32_t RuntimeBlockCount(size_t count)
{
    const auto request = ParseBlockRequest(std::getenv("SM2_A1_BLOCKS"));
    // Drivers reject malformed settings; other callers retain legacy scheduling.
    if (!request.valid)
        return BlockCount(count);
    return SelectBlockCount(count, AvailableAivCount(), request.blocks);
}
} // namespace cann_crypto::sm2::layout
#endif
