/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef CANN_CRYPTO_SM2_HYBRID_INTERNAL_H
#define CANN_CRYPTO_SM2_HYBRID_INTERNAL_H
#include "sm2_npu_internal.h"
#include "../../../../include/cann_crypto/sm2.h"
#include <vector>
#include "../../../primitives/sm2/batch_internal.h"
namespace cann_crypto::sm2 {
struct ProjectiveOutput {
    VerifyStatus status = VerifyStatus::ArithmeticError;
    Digest x{};
    Digest zSquared{};
};
// Public input prehash only. The NPU must validate the key before accepting it.
MessageStatus ComputeZaForDevice(const PublicKey&, const void*, size_t, Digest&) noexcept;
MessageStatus ComputeDigestForDevice(const MessageInput&, Digest&) noexcept;
// Batch inversion over nonzero canonical field denominators. Zero and invalid
// records never enter the product. No output is published until return.
std::vector<uint32_t> FinishProjectiveBatch(const DigestInput* input, const ProjectiveOutput* points, size_t count);
NpuResult VerifyDigestProjectiveBatchNpu(const DigestInput*, size_t, ProjectiveOutput*, void*) noexcept;
int32_t LaunchDeviceVerification(const private_batch::BatchRequest&) noexcept;
} // namespace cann_crypto::sm2
#endif
