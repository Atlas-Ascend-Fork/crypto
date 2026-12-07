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
#include "cann_crypto/sm2.h"
#include "../core/byte_ranges.h"
#include "../primitives/sm2/batch_internal.h"
#include "../primitives/sm2/verify_status_map.h"
#include "../algorithms/signature/sm2/sm2_hybrid_internal.h"
#include <algorithm>
#include <new>
#include <vector>

namespace {
namespace sm2 = cann_crypto::sm2;
namespace b = sm2::private_batch;
using Range = cann_crypto::core::ByteRange;
using cann_crypto::core::MakeRange;
using cann_crypto::core::Overlaps;
enum class Call { VerifyDevice, VerifyCpuAssisted, Sign, Encrypt, Decrypt };
constexpr uint64_t LIMIT = UINT32_MAX;
static_assert(static_cast<uint32_t>(sm2::VerifyStatus::Verified) == 0);
static_assert(static_cast<uint32_t>(sm2::VerifyStatus::InvalidSignature) == 1);
static_assert(static_cast<uint32_t>(sm2::VerifyStatus::InvalidPublicKey) == 2);
static_assert(static_cast<uint32_t>(sm2::VerifyStatus::ArithmeticError) == 3);
static_assert(static_cast<uint32_t>(sm2::VerifyStatus::InvalidArgument) == 4);
static_assert(static_cast<uint32_t>(sm2::VerifyStatus::IdTooLong) == 5);
static_assert(static_cast<uint32_t>(sm2::VerifyStatus::InputTooLong) == 6);

template <class T>
bool Aligned(const T* p)
{
    return p && reinterpret_cast<uintptr_t>(p) % alignof(T) == 0;
}
bool CheckDescriptors(
    const CannCryptoSm2Blob* blob, const CannCryptoSm2Output* output, const CannCryptoSm2Results* results, void* stream,
    bool needsBlob, bool verify)
{
    return stream && Aligned(results) && (!blob || Aligned(blob)) && (!needsBlob || blob) &&
           (verify || Aligned(output));
}

bool CheckLayout(
    const void* inputs, const CannCryptoSm2Results& answer, const CannCryptoSm2Output& payload, uint32_t count,
    bool device, bool verify)
{
    const uintptr_t alignment = device ? 32 : alignof(CannCryptoSm2VerifyInput);
    if (reinterpret_cast<uintptr_t>(inputs) % alignment ||
        reinterpret_cast<uintptr_t>(answer.data) % (device ? 32 : alignof(CannCryptoSm2Result)))
        return false;
    if (!verify && (!payload.stride || payload.stride % 32 || reinterpret_cast<uintptr_t>(payload.data) % 32 ||
                    uint64_t(count) > payload.size / payload.stride))
        return false;
    return true;
}

bool CheckRanges(
    const b::BatchRequest& request, uint64_t recordBytes, const CannCryptoSm2Blob* blob,
    const CannCryptoSm2Output* output, const CannCryptoSm2Results* results, bool verify)
{
    Range inputRange{}, blobRange{}, resultRange{}, outputRange{};
    if (!MakeRange(request.records, uint64_t(request.count) * recordBytes, inputRange) ||
        !MakeRange(request.bytes, request.blobBytes, blobRange) ||
        !MakeRange(request.results, uint64_t(request.count) * sizeof(CannCryptoSm2Result), resultRange) ||
        !MakeRange(request.output, verify ? 0 : uint64_t(request.count) * request.outputStride, outputRange) ||
        Overlaps(resultRange, inputRange) || Overlaps(resultRange, blobRange) || Overlaps(outputRange, inputRange) ||
        Overlaps(outputRange, blobRange) || Overlaps(outputRange, resultRange))
        return false;
    Range descriptors[3]{};
    if (!MakeRange(blob, blob ? sizeof(*blob) : 0, descriptors[0]) ||
        !MakeRange(output, output ? sizeof(*output) : 0, descriptors[1]) ||
        !MakeRange(results, sizeof(*results), descriptors[2]))
        return false;
    for (const auto& descriptor : descriptors)
        if (Overlaps(resultRange, descriptor) || Overlaps(outputRange, descriptor))
            return false;
    return true;
}

uint64_t RecordBytes(Call call)
{
    switch (call) {
        case Call::Sign:
            return sizeof(CannCryptoSm2SignInput);
        case Call::Encrypt:
            return sizeof(CannCryptoSm2EncryptInput);
        case Call::Decrypt:
            return sizeof(CannCryptoSm2DecryptInput);
        default:
            return sizeof(CannCryptoSm2VerifyInput);
    }
}

int32_t Validate(
    const void* inputs, uint32_t count, uint32_t mode, const CannCryptoSm2Blob* blob, const CannCryptoSm2Output* output,
    const CannCryptoSm2Results* results, void* stream, Call call, b::BatchRequest& request)
{
    if (mode > CANN_CRYPTO_SM2_MESSAGE)
        return CANN_CRYPTO_SM2_BAD_ARGUMENT;
    if (!count)
        return CANN_CRYPTO_SM2_SUCCESS;
    const bool verify = call == Call::VerifyDevice || call == Call::VerifyCpuAssisted;
    const bool device = call != Call::VerifyCpuAssisted;
    const bool needsBlob = mode == CANN_CRYPTO_SM2_MESSAGE || call == Call::Encrypt || call == Call::Decrypt;
    const uint64_t recordBytes = RecordBytes(call);
    if (count > CANN_CRYPTO_SM2_MAX_BATCH_COUNT || uint64_t(count) * recordBytes > LIMIT)
        return CANN_CRYPTO_SM2_BATCH_TOO_LARGE;
    if (!CheckDescriptors(blob, output, results, stream, needsBlob, verify))
        return CANN_CRYPTO_SM2_BAD_ARGUMENT;
    // Snapshot HOST descriptors; never dereference device records at this boundary.
    const CannCryptoSm2Blob bytes = blob ? *blob : CannCryptoSm2Blob{};
    const CannCryptoSm2Output payload = output ? *output : CannCryptoSm2Output{};
    const CannCryptoSm2Results answer = *results;
    if (bytes.size > LIMIT || payload.size > LIMIT || payload.stride > LIMIT)
        return CANN_CRYPTO_SM2_BATCH_TOO_LARGE;
    if (answer.capacity < count)
        return CANN_CRYPTO_SM2_BAD_ARGUMENT;
    if (!CheckLayout(inputs, answer, payload, count, device, verify))
        return CANN_CRYPTO_SM2_BAD_ARGUMENT;
    const b::BatchRequest candidate{inputs,       count,        mode,           bytes.data,  bytes.size,
                                    payload.data, payload.size, payload.stride, answer.data, stream};
    if (!CheckRanges(candidate, recordBytes, blob, output, results, verify))
        return CANN_CRYPTO_SM2_BAD_ARGUMENT;
    request = candidate;
    return CANN_CRYPTO_SM2_SUCCESS;
}

#if defined(CANN_CRYPTO_SM2_HAS_NPU)
sm2::VerifyStatus RecordStatus(const CannCryptoSm2VerifyInput& input, uint32_t mode, uint64_t blobBytes)
{
    if (mode == CANN_CRYPTO_SM2_DIGEST)
        return sm2::VerifyStatus::Verified;
    const auto& message = input.input.message;
    for (const auto value : message.reserved)
        if (value)
            return sm2::VerifyStatus::InvalidArgument;
    if (message.id.length > sm2::MAX_ID_BYTES)
        return sm2::VerifyStatus::IdTooLong;
    if (message.id.offset > blobBytes || message.id.length > blobBytes - message.id.offset ||
        message.message.offset > blobBytes || message.message.length > blobBytes - message.message.offset)
        return sm2::VerifyStatus::InvalidArgument;
    return sm2::VerifyStatus::Verified;
}
bool FillDigestInput(
    const CannCryptoSm2VerifyInput& item, uint32_t mode, const b::BatchRequest& request, sm2::DigestInput& digestInput,
    sm2::VerifyStatus& rejected)
{
    std::copy_n(item.publicKey, 64, digestInput.publicKey.begin());
    std::copy_n(item.signature, 64, digestInput.signature.begin());
    rejected = RecordStatus(item, mode, request.blobBytes);
    if (rejected != sm2::VerifyStatus::Verified)
        return true;
    if (mode == CANN_CRYPTO_SM2_DIGEST) {
        std::copy_n(item.input.digest, 32, digestInput.digest.begin());
        return true;
    }
    const auto& slices = item.input.message;
    sm2::MessageInput message;
    message.publicKey = digestInput.publicKey;
    message.id = slices.id.length ? request.bytes + slices.id.offset : nullptr;
    message.idLength = slices.id.length;
    message.message = slices.message.length ? request.bytes + slices.message.offset : nullptr;
    message.messageLength = slices.message.length;
    return sm2::ComputeDigestForDevice(message, digestInput.digest) == sm2::MessageStatus::Success;
}

int32_t MapNpuError(sm2::NpuError error)
{
    switch (error) {
        case sm2::NpuError::Success:
            return CANN_CRYPTO_SM2_SUCCESS;
        case sm2::NpuError::InvalidArgument:
            return CANN_CRYPTO_SM2_BAD_ARGUMENT;
        case sm2::NpuError::InputTooLong:
            return CANN_CRYPTO_SM2_BATCH_TOO_LARGE;
        case sm2::NpuError::AllocationFailure:
            return CANN_CRYPTO_SM2_ALLOCATION_FAILURE;
        case sm2::NpuError::RuntimeFailure:
            return CANN_CRYPTO_SM2_RUNTIME_FAILURE;
    }
    return CANN_CRYPTO_SM2_RUNTIME_FAILURE;
}
#endif
int32_t Private(
    const void* inputs, uint32_t count, uint32_t mode, const CannCryptoSm2Blob* blob, const CannCryptoSm2Output* output,
    const CannCryptoSm2Results* results, void* stream, Call call)
{
    b::BatchRequest request;
    const auto checked = Validate(inputs, count, mode, blob, output, results, stream, call, request);
    if (checked != CANN_CRYPTO_SM2_SUCCESS || !count)
        return checked;
#if defined(CANN_CRYPTO_SM2_HAS_NPU)
    const auto operation = call == Call::Encrypt           ? b::Operation::Encrypt :
                           call == Call::Decrypt           ? b::Operation::Decrypt :
                           mode == CANN_CRYPTO_SM2_MESSAGE ? b::Operation::SignMessage :
                                                             b::Operation::SignDigest;
    return b::RunDevice(request, operation);
#else
    return CANN_CRYPTO_SM2_NOT_SUPPORTED;
#endif
}
} // namespace

extern "C" {
int32_t CannCryptoSm2VerifyDevice(
    const CannCryptoSm2VerifyInput* inputs, uint32_t count, uint32_t mode, const CannCryptoSm2Blob* blob,
    const CannCryptoSm2Results* results, void* stream)
{
    b::BatchRequest request;
    const auto checked = Validate(inputs, count, mode, blob, nullptr, results, stream, Call::VerifyDevice, request);
    if (checked != CANN_CRYPTO_SM2_SUCCESS || !count)
        return checked;
#if defined(CANN_CRYPTO_SM2_HAS_NPU)
    return sm2::LaunchDeviceVerification(request);
#else
    return CANN_CRYPTO_SM2_NOT_SUPPORTED;
#endif
}
int32_t CannCryptoSm2VerifyCpuAssisted(
    const CannCryptoSm2VerifyInput* inputs, uint32_t count, uint32_t mode, const CannCryptoSm2Blob* blob,
    const CannCryptoSm2Results* results, void* stream)
{
    b::BatchRequest request;
    const auto checked =
        Validate(inputs, count, mode, blob, nullptr, results, stream, Call::VerifyCpuAssisted, request);
    if (checked != CANN_CRYPTO_SM2_SUCCESS || !count)
        return checked;
#if !defined(CANN_CRYPTO_SM2_HAS_NPU)
    return CANN_CRYPTO_SM2_NOT_SUPPORTED;
#else
    try {
        std::vector<sm2::DigestInput> input(count);
        std::vector<sm2::VerifyStatus> rejected(count, sm2::VerifyStatus::Verified);
        for (size_t i = 0; i < count; ++i) {
            if (!FillDigestInput(inputs[i], mode, request, input[i], rejected[i]))
                return CANN_CRYPTO_SM2_RUNTIME_FAILURE;
        }
        std::vector<sm2::ProjectiveOutput> points(count);
        const auto status = sm2::VerifyDigestProjectiveBatchNpu(input.data(), count, points.data(), stream);
        if (status.error != sm2::NpuError::Success)
            return MapNpuError(status.error);
        for (size_t i = 0; i < count; ++i)
            if (rejected[i] != sm2::VerifyStatus::Verified)
                points[i].status = rejected[i];
        const auto finished = sm2::FinishProjectiveBatch(input.data(), points.data(), count);
        std::vector<CannCryptoSm2Result> staged(count);
        for (size_t i = 0; i < count; ++i)
            staged[i].status = sm2::abi::PublicVerifyStatus(finished[i]);
        std::copy(staged.begin(), staged.end(), request.results);
        return CANN_CRYPTO_SM2_SUCCESS;
    } catch (const std::bad_alloc&) {
        return CANN_CRYPTO_SM2_ALLOCATION_FAILURE;
    } catch (const std::exception&) {
        return CANN_CRYPTO_SM2_RUNTIME_FAILURE;
    }
#endif
}
int32_t CannCryptoSm2SignBatchDevice(
    const CannCryptoSm2SignInput* inputs, uint32_t count, uint32_t mode, const CannCryptoSm2Blob* blob,
    const CannCryptoSm2Output* output, const CannCryptoSm2Results* results, void* stream)
{
    return Private(inputs, count, mode, blob, output, results, stream, Call::Sign);
}
int32_t CannCryptoSm2EncryptBatchDevice(
    const CannCryptoSm2EncryptInput* inputs, uint32_t count, const CannCryptoSm2Blob* blob,
    const CannCryptoSm2Output* output, const CannCryptoSm2Results* results, void* stream)
{
    return Private(inputs, count, 0, blob, output, results, stream, Call::Encrypt);
}
int32_t CannCryptoSm2DecryptBatchDevice(
    const CannCryptoSm2DecryptInput* inputs, uint32_t count, const CannCryptoSm2Blob* blob,
    const CannCryptoSm2Output* output, const CannCryptoSm2Results* results, void* stream)
{
    return Private(inputs, count, 0, blob, output, results, stream, Call::Decrypt);
}
} // extern "C"
