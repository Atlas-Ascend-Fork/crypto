/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "../op_kernel/sm4_core.h"
#include "acl/acl.h"
#include "tiling/platform/platform_ascendc.h"
#include <algorithm>

aclError CannCryptoSm4PayloadLaunch(uint32_t cores, uint32_t lanes, const cann_crypto::sm4::Job& job);

namespace cann_crypto::sm4 {
int32_t RunDevice(const Job& job)
{
    const auto& batch = job.batch;
    const bool hasPayload = batch.messageBytes != 0;
    const size_t statusBytes = size_t(batch.batchSize) * sizeof(int32_t);
    const int initial = hasPayload ? 0xFF : 0;
    if (aclrtMemsetAsync(batch.status, statusBytes, initial, statusBytes, job.stream) != ACL_SUCCESS) {
        return CANN_CRYPTO_SM4_RUNTIME_FAILURE;
    }

    if (hasPayload) {
        auto* platform = platform_ascendc::PlatformAscendCManager::GetInstance();
        const uint32_t cores = platform ? platform->GetCoreNumAiv() : 0;
        const auto groups = std::min(cores, batch.batchSize);
        if (groups == 0) {
            (void)aclrtSynchronizeStream(job.stream);
            return CANN_CRYPTO_SM4_RUNTIME_FAILURE;
        }
        const auto size = static_cast<uint32_t>(batch.messageBytes);
        const auto tiles = TileCount(size, ChooseTileBytes(size));
        const auto lanes = FeedbackIsSequential(job.operation) ? 1U : std::min(tiles, cores / groups);
        if (CannCryptoSm4PayloadLaunch(groups * lanes, lanes, job) != ACL_SUCCESS) {
            // The status initialization has already been queued on this stream.
            (void)aclrtSynchronizeStream(job.stream);
            return CANN_CRYPTO_SM4_RUNTIME_FAILURE;
        }
    }
    return aclrtSynchronizeStream(job.stream) == ACL_SUCCESS ? CANN_CRYPTO_SM4_SUCCESS :
                                                               CANN_CRYPTO_SM4_RUNTIME_FAILURE;
}
} // namespace cann_crypto::sm4
