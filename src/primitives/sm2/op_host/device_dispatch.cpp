/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <exception>
#include "../batch_internal.h"
#include "device_launch.h"
#include "sm2_launch_runtime.h"
#include <acl/acl.h>

namespace cann_crypto::sm2::private_batch {
int32_t Launch(
    uint32_t operation, const void* records, const void* bytes, void* output, void* results, const void* nonces,
    uint32_t count, uint32_t blobBytes, uint32_t stride, uint32_t round, void* stream) noexcept
{
    try {
        const auto blocks = layout::RuntimeBlockCount(count);
        const auto launch = operation < 2 ? CannCryptoSm2LaunchSign :
                                            (operation == 2 ? CannCryptoSm2LaunchEncrypt : CannCryptoSm2LaunchDecrypt);
        launch(
            blocks, records, bytes, output, results, nonces, count, blobBytes, stride, operation < 2 ? operation : 0,
            round, stream);
        return aclrtSynchronizeStream(static_cast<aclrtStream>(stream)) == ACL_SUCCESS ?
                   0 :
                   CANN_CRYPTO_SM2_RUNTIME_FAILURE;
    } catch (const std::exception&) {
        aclrtSynchronizeStream(static_cast<aclrtStream>(stream));
        return CANN_CRYPTO_SM2_RUNTIME_FAILURE;
    }
}
} // namespace cann_crypto::sm2::private_batch
