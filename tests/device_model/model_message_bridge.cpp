/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "model_bridge.h"
#include "sm3_cpu_internal.h"
#include <vector>
#include <limits>
namespace cann_crypto::sm2 {
namespace {
struct Reader {
    const std::vector<uint8_t>& data;
    uint8_t GetValue(uint32_t i) const { return data[i]; }
};
MessageStatus Map(VerifyStatus s)
{
    switch (s) {
        case VerifyStatus::Verified:
            return MessageStatus::Success;
        case VerifyStatus::InvalidArgument:
            return MessageStatus::InvalidArgument;
        case VerifyStatus::IdTooLong:
            return MessageStatus::IdTooLong;
        case VerifyStatus::InputTooLong:
            return MessageStatus::InputTooLong;
        case VerifyStatus::InvalidPublicKey:
            return MessageStatus::InvalidPublicKey;
        default:
            return MessageStatus::ArithmeticError;
    }
}
VerifyStatus Calculate(
    const PublicKey& key, const void* id, size_t idLength, const void* message, size_t length, Digest& za,
    Digest& digest, const Signature* signature = nullptr)
{
    if (idLength > MAX_ID_BYTES)
        return VerifyStatus::IdTooLong;
    if (id == nullptr && idLength)
        return VerifyStatus::InvalidArgument;
    if (length > sm3::MAX_MESSAGE_BYTES - 32 || length > UINT32_MAX - idLength)
        return VerifyStatus::InputTooLong;
    if (message == nullptr && length)
        return VerifyStatus::InvalidArgument;
    std::vector<uint8_t> bytes;
    if (idLength) {
        auto p = static_cast<const uint8_t*>(id);
        bytes.insert(bytes.end(), p, p + idLength);
    }
    if (length) {
        auto p = static_cast<const uint8_t*>(message);
        bytes.insert(bytes.end(), p, p + length);
    }
    math::uint256::device::Uint256 z{}, e{};
    auto status =
        signature == nullptr ?
            device::ComputeMessageDigest(
                model_bridge::ToDevice(key), Reader{bytes}, 0, static_cast<uint32_t>(idLength),
                static_cast<uint32_t>(idLength), static_cast<uint32_t>(length), z, e) :
            device::VerifyMessage(
                model_bridge::ToDevice(key),
                {model_bridge::ToDevice(signature->r), model_bridge::ToDevice(signature->s)}, Reader{bytes}, 0,
                static_cast<uint32_t>(idLength), static_cast<uint32_t>(idLength), static_cast<uint32_t>(length), z, e);
    if (status == VerifyStatus::Verified) {
        za = math::uint256::ToBigEndian(model_bridge::FromDevice(z));
        digest = math::uint256::ToBigEndian(model_bridge::FromDevice(e));
    }
    return status;
}
} // namespace
MessageStatus ComputeZA(const PublicKey& key, const void* id, size_t idLength, Digest& output) noexcept
{
    Digest za{}, digest{};
    const auto status = Calculate(key, id, idLength, nullptr, 0, za, digest);
    if (status == VerifyStatus::Verified)
        output = za;
    return Map(status);
}
MessageStatus ComputeMessageDigest(
    const PublicKey& key, const void* id, size_t idLength, const void* message, size_t length, Digest& output) noexcept
{
    Digest za{}, digest{};
    const auto status = Calculate(key, id, idLength, message, length, za, digest);
    if (status == VerifyStatus::Verified)
        output = digest;
    return Map(status);
}
VerifyStatus VerifyMessage(
    const void* message, size_t length, const void* id, size_t idLength, const PublicKey& key,
    const Signature& signature) noexcept
{
    Digest za{}, digest{};
    return Calculate(key, id, idLength, message, length, za, digest, &signature);
}
VerifyStatus VerifyMessage(
    const void* message, size_t length, const void* id, size_t idLength, const PublicKeyBytes& key,
    const SignatureBytes& signature) noexcept
{
    return VerifyMessage(message, length, id, idLength, DecodePublicKey(key), DecodeSignature(signature));
}
VerifyStatus VerifyMessage(
    const void* message, size_t length, const PublicKey& key, const Signature& signature) noexcept
{
    return VerifyMessage(message, length, DEFAULT_ID.data(), DEFAULT_ID.size(), key, signature);
}
} // namespace cann_crypto::sm2
