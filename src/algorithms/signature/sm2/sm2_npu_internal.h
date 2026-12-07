/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef CANN_CRYPTO_SM2_NPU_INTERNAL_H
#define CANN_CRYPTO_SM2_NPU_INTERNAL_H
#include "sm2_internal.h"
namespace cann_crypto::sm2 {
// Internal synchronous batch API. Caller owns ACL initialization, current device,
// context and a non-null ACL stream; this library never resets them.
struct DigestInput {
    Digest digest{};
    PublicKeyBytes publicKey{};
    SignatureBytes signature{};
};
struct MessageInput {
    const void* message = nullptr;
    size_t messageLength = 0;
    const void* id = DEFAULT_ID.data();
    size_t idLength = DEFAULT_ID.size();
    PublicKeyBytes publicKey{};
    SignatureBytes signature{};
};
struct VerificationOutput {
    VerifyStatus status = VerifyStatus::ArithmeticError;
    Digest za{};     // Message mode only, zero when hashing did not succeed.
    Digest digest{}; // Message e, or the supplied digest in digest mode.
};
enum class NpuError : uint32_t { Success, InvalidArgument, InputTooLong, AllocationFailure, RuntimeFailure };
struct NpuResult {
    NpuError error;
    int32_t runtimeCode = 0;
};
// count=0 succeeds without dereferencing any pointer. Otherwise input, output,
// and stream must be non-null. Input and output arrays must not overlap.
// Batch runtime/size errors preserve every output. Individual malformed records
// return their VerifyStatus and do not prevent other records from being checked.
// Fixed-width byte encodings match sm2_internal.h. No DER or 04 prefix decoding.
// This baseline uses 32-bit GM indices: record storage and the combined ID/message
// blob must each fit UINT32_MAX bytes. Split larger batches before calling.
// Synchronous: inputs need remain valid only until return. Variable time;
// public verification only. Successful execution is not a performance claim.
NpuResult VerifyDigestBatchNpu(
    const DigestInput* input, size_t count, VerificationOutput* output, void* stream) noexcept;
NpuResult VerifyMessageBatchNpu(
    const MessageInput* input, size_t count, VerificationOutput* output, void* stream) noexcept;
} // namespace cann_crypto::sm2
#endif
