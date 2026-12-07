/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "sm2_hybrid_internal.h"
#include "sm3_cpu_internal.h"

namespace cann_crypto::sm2 {
namespace {
MessageStatus CheckId(const void* id, size_t length) noexcept
{
    if (length > MAX_ID_BYTES) {
        return MessageStatus::IdTooLong;
    }
    return id == nullptr && length != 0 ? MessageStatus::InvalidArgument : MessageStatus::Success;
}
bool HashInteger(sm3::Context& context, const math::uint256::Uint256& value) noexcept
{
    const auto bytes = math::uint256::ToBigEndian(value);
    return context.Update(bytes.data(), bytes.size()) == sm3::Status::Success;
}
} // namespace

MessageStatus ComputeZA(const PublicKey& publicKey, const void* id, size_t idLength, Digest& output) noexcept
{
    const auto idStatus = CheckId(id, idLength);
    if (idStatus != MessageStatus::Success) {
        return idStatus;
    }
    if (!IsValidPublicKey(publicKey)) {
        return MessageStatus::InvalidPublicKey;
    }
    return ComputeZaForDevice(publicKey, id, idLength, output);
}

MessageStatus ComputeZaForDevice(const PublicKey& publicKey, const void* id, size_t idLength, Digest& output) noexcept
{
    const auto bits = static_cast<uint16_t>(idLength * 8);
    const std::array<uint8_t, 2> entl{static_cast<uint8_t>(bits >> 8), static_cast<uint8_t>(bits)};
    sm3::Context context;
    Digest result{};
    if (context.Update(entl.data(), entl.size()) != sm3::Status::Success ||
        context.Update(id, idLength) != sm3::Status::Success || !HashInteger(context, CURVE_A) ||
        !HashInteger(context, CURVE_B) || !HashInteger(context, GENERATOR_X) || !HashInteger(context, GENERATOR_Y) ||
        !HashInteger(context, publicKey.x) || !HashInteger(context, publicKey.y) ||
        context.Final(result) != sm3::Status::Success) {
        return MessageStatus::ArithmeticError;
    }
    output = result;
    return MessageStatus::Success;
}

MessageStatus ComputeMessageDigest(
    const PublicKey& publicKey, const void* id, size_t idLength, const void* message, size_t messageLength,
    Digest& output) noexcept
{
    const auto idStatus = CheckId(id, idLength);
    if (idStatus != MessageStatus::Success) {
        return idStatus;
    }
    if (messageLength > sm3::MAX_MESSAGE_BYTES - sm3::DIGEST_BYTES) {
        return MessageStatus::InputTooLong;
    }
    if (message == nullptr && messageLength != 0) {
        return MessageStatus::InvalidArgument;
    }
    Digest za{}, result{};
    const auto status = ComputeZA(publicKey, id, idLength, za);
    if (status != MessageStatus::Success) {
        return status;
    }
    sm3::Context context;
    if (context.Update(za.data(), za.size()) != sm3::Status::Success ||
        context.Update(message, messageLength) != sm3::Status::Success ||
        context.Final(result) != sm3::Status::Success) {
        return MessageStatus::ArithmeticError;
    }
    output = result;
    return MessageStatus::Success;
}

VerifyStatus VerifyMessage(
    const void* message, size_t messageLength, const void* id, size_t idLength, const PublicKeyBytes& publicKey,
    const SignatureBytes& signature) noexcept
{
    return VerifyMessage(message, messageLength, id, idLength, DecodePublicKey(publicKey), DecodeSignature(signature));
}
VerifyStatus VerifyMessage(
    const void* message, size_t messageLength, const PublicKey& publicKey, const Signature& signature) noexcept
{
    return VerifyMessage(message, messageLength, DEFAULT_ID.data(), DEFAULT_ID.size(), publicKey, signature);
}
} // namespace cann_crypto::sm2

namespace cann_crypto::sm2 {
MessageStatus ComputeDigestForDevice(const MessageInput& input, Digest& output) noexcept
{
    if (input.idLength > MAX_ID_BYTES)
        return MessageStatus::IdTooLong;
    if ((!input.id && input.idLength) || (!input.message && input.messageLength))
        return MessageStatus::InvalidArgument;
    Digest za{};
    const auto status = ComputeZaForDevice(DecodePublicKey(input.publicKey), input.id, input.idLength, za);
    if (status != MessageStatus::Success)
        return status;
    sm3::Context hash;
    Digest digest{};
    if (hash.Update(za.data(), za.size()) != sm3::Status::Success ||
        hash.Update(input.message, input.messageLength) != sm3::Status::Success ||
        hash.Final(digest) != sm3::Status::Success)
        return MessageStatus::ArithmeticError;
    output = digest;
    return MessageStatus::Success;
}
} // namespace cann_crypto::sm2
