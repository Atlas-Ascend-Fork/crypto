/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "sm2_internal.h"
#define CANN_CRYPTO_DEVICE_MODEL 1
#include "../op_kernel/sm2_window_internal.h"
#include "sm2_g_table.h"
#include <algorithm>

namespace cann_crypto::sm2 {
namespace {
namespace u = math::uint256;
namespace e = math::ec256;

template <size_t Offset>
u::Uint256 DecodeHalf(const std::array<uint8_t, 64>& bytes) noexcept
{
    Digest half{};
    std::copy_n(bytes.begin() + Offset, half.size(), half.begin());
    return u::FromBigEndian(half);
}

namespace md = math::ec256::device;
math::uint256::device::Uint256 ToWindow(const u::Uint256& x)
{
    math::uint256::device::Uint256 y{};
    for (size_t i = 0; i < 8; ++i)
        y[i] = x[i];
    return y;
}
u::Uint256 FromWindow(const math::uint256::device::Uint256& x)
{
    u::Uint256 y{};
    for (size_t i = 0; i < 8; ++i)
        y[i] = x[i];
    return y;
}
md::Curve WindowCurve() { return {ToWindow(CURVE.p), ToWindow(CURVE.a), ToWindow(CURVE.b)}; }
bool PrepareWindow(const PublicKey& key, mature::PublicPointTable& table)
{
    return mature::PreparePublicPoint(WindowCurve(), {ToWindow(key.x), ToWindow(key.y), {{1}}}, table);
}
VerifyStatus CheckKey(const PublicKey& publicKey) noexcept
{
    if (publicKey.infinity || !e::IsOnCurve(CURVE, publicKey)) {
        return VerifyStatus::InvalidPublicKey;
    }
    mature::PublicPointTable table;
    if (!PrepareWindow(publicKey, table))
        return VerifyStatus::ArithmeticError;
    const auto multiple = mature::VariableMultiply(WindowCurve(), table, ToWindow(GROUP_ORDER));
    return math::uint256::device::IsZero(multiple.z) ? VerifyStatus::Verified : VerifyStatus::InvalidPublicKey;
}
// Private to this translation unit. Only enter after this call has validated the key.
VerifyStatus VerifyDigestAfterKeyValidation(
    const Digest& digest, const PublicKey& publicKey, const Signature& signature) noexcept
{
    if (u::IsZero(signature.r) || u::IsZero(signature.s) || u::Compare(signature.r, GROUP_ORDER) >= 0 ||
        u::Compare(signature.s, GROUP_ORDER) >= 0) {
        return VerifyStatus::InvalidSignature;
    }
    u::Uint256 t{};
    if (u::AddMod(signature.r, signature.s, GROUP_ORDER, t) != u::Status::Success) {
        return VerifyStatus::ArithmeticError;
    }
    if (u::IsZero(t)) {
        return VerifyStatus::InvalidSignature;
    }
    mature::PublicPointTable table;
    if (!PrepareWindow(publicKey, table))
        return VerifyStatus::ArithmeticError;
    const auto sg = mature::FixedMultiply(WindowCurve(), ToWindow(signature.s), mature::HostGReader{});
    const auto tp = mature::VariableMultiply(WindowCurve(), table, ToWindow(t));
    const auto point = md::AddUnchecked(WindowCurve(), sg, tp);
    const e::JacobianPoint sum{FromWindow(point.x), FromWindow(point.y), FromWindow(point.z)};
    if (u::IsZero(sum.z)) {
        return VerifyStatus::InvalidSignature;
    }
    e::AffinePoint affine{};
    u::Uint256 r{};
    if (e::ToAffine(CURVE, sum, affine) != e::Status::Success ||
        u::AddMod(u::FromBigEndian(digest), affine.x, GROUP_ORDER, r) != u::Status::Success) {
        return VerifyStatus::ArithmeticError;
    }
    return r == signature.r ? VerifyStatus::Verified : VerifyStatus::InvalidSignature;
}

VerifyStatus MapStatus(MessageStatus status) noexcept
{
    switch (status) {
        case MessageStatus::Success:
            return VerifyStatus::Verified;
        case MessageStatus::InvalidArgument:
            return VerifyStatus::InvalidArgument;
        case MessageStatus::IdTooLong:
            return VerifyStatus::IdTooLong;
        case MessageStatus::InputTooLong:
            return VerifyStatus::InputTooLong;
        case MessageStatus::InvalidPublicKey:
            return VerifyStatus::InvalidPublicKey;
        case MessageStatus::ArithmeticError:
            return VerifyStatus::ArithmeticError;
    }
    return VerifyStatus::ArithmeticError;
}
} // namespace

PublicKey DecodePublicKey(const PublicKeyBytes& bytes) noexcept
{
    return {DecodeHalf<0>(bytes), DecodeHalf<32>(bytes), false};
}
Signature DecodeSignature(const SignatureBytes& bytes) noexcept
{
    return {DecodeHalf<0>(bytes), DecodeHalf<32>(bytes)};
}
bool IsValidPublicKey(const PublicKey& publicKey) noexcept { return CheckKey(publicKey) == VerifyStatus::Verified; }

VerifyStatus VerifyDigest(const Digest& digest, const PublicKey& publicKey, const Signature& signature) noexcept
{
    const auto status = CheckKey(publicKey);
    return status == VerifyStatus::Verified ? VerifyDigestAfterKeyValidation(digest, publicKey, signature) : status;
}
VerifyStatus VerifyDigest(
    const Digest& digest, const PublicKeyBytes& publicKey, const SignatureBytes& signature) noexcept
{
    return VerifyDigest(digest, DecodePublicKey(publicKey), DecodeSignature(signature));
}
VerifyStatus VerifyMessage(
    const void* message, size_t messageLength, const void* id, size_t idLength, const PublicKey& publicKey,
    const Signature& signature) noexcept
{
    Digest digest{};
    const auto status = ComputeMessageDigest(publicKey, id, idLength, message, messageLength, digest);
    return status == MessageStatus::Success ? VerifyDigestAfterKeyValidation(digest, publicKey, signature) :
                                              MapStatus(status);
}
} // namespace cann_crypto::sm2
