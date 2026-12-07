/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef CANN_CRYPTO_SM2_DEVICE_INTERNAL_H
#define CANN_CRYPTO_SM2_DEVICE_INTERNAL_H
#include "../../../../math/ec256/sm2_curve_words.h"
#include "../../../../math/ec256/op_kernel/ec256_device_internal.h"
#include "../sm2_status.h"
#include "sm2_types.h"
#include "sm2_message_hash.h"
#include "sm2_window_internal.h"
#ifdef CANN_CRYPTO_DEVICE_MODEL
#include "../op_host/sm2_g_table.h"
#endif
#include "../../../../primitives/sm3/op_kernel/sm3_device_internal.h"
namespace cann_crypto::sm2::device {
namespace u = math::uint256::device;
namespace e = math::ec256::device;
using PublicKey = e::AffinePoint;

CANN_CRYPTO_DEVICE_INLINE u::Uint256 FIELD_PRIME() { return {{CANN_SM2_P_WORDS}}; }
CANN_CRYPTO_DEVICE_INLINE u::Uint256 GROUP_ORDER() { return {{CANN_SM2_N_WORDS}}; }
CANN_CRYPTO_DEVICE_INLINE u::Uint256 CURVE_A() { return {{CANN_SM2_A_WORDS}}; }
CANN_CRYPTO_DEVICE_INLINE u::Uint256 CURVE_B() { return {{CANN_SM2_B_WORDS}}; }
CANN_CRYPTO_DEVICE_INLINE u::Uint256 GENERATOR_X() { return {{CANN_SM2_GX_WORDS}}; }
CANN_CRYPTO_DEVICE_INLINE u::Uint256 GENERATOR_Y() { return {{CANN_SM2_GY_WORDS}}; }
CANN_CRYPTO_DEVICE_INLINE e::Curve CURVE() { return {FIELD_PRIME(), CURVE_A(), CURVE_B()}; }
CANN_CRYPTO_DEVICE_INLINE PublicKey GENERATOR() { return {GENERATOR_X(), GENERATOR_Y(), false}; }
CANN_CRYPTO_DEVICE_INLINE VerifyStatus
CheckKeyWithTable(const PublicKey& publicKey, mature::PublicPointTable& table) noexcept
{
    if (publicKey.infinity || !e::IsOnCurve(CURVE(), publicKey))
        return VerifyStatus::InvalidPublicKey;
    e::JacobianPoint lifted{};
    if (e::ToJacobian(CURVE(), publicKey, lifted) != e::Status::Success ||
        !mature::PreparePublicPoint(CURVE(), lifted, table))
        return VerifyStatus::ArithmeticError;
    const auto multiple = mature::VariableMultiply(CURVE(), table, GROUP_ORDER());
    return u::IsZero(multiple.z) ? VerifyStatus::Verified : VerifyStatus::InvalidPublicKey;
}
CANN_CRYPTO_DEVICE_INLINE VerifyStatus CheckKey(const PublicKey& key) noexcept
{
    mature::PublicPointTable table;
    return CheckKeyWithTable(key, table);
}
CANN_CRYPTO_DEVICE_INLINE bool IsValidPublicKey(const PublicKey& publicKey) noexcept
{
    return CheckKey(publicKey) == VerifyStatus::Verified;
}

namespace {
// This helper is not an external host/device API.
template <typename GReader>
CANN_CRYPTO_DEVICE_INLINE VerifyStatus VerifyDigestAfterKeyValidation(
    const u::Uint256& digest, const PublicKey& publicKey, const Signature& signature,
    const mature::PublicPointTable& table, const GReader& generatorTable) noexcept
{
    if (u::IsZero(signature.r) || u::IsZero(signature.s) || u::Compare(signature.r, GROUP_ORDER()) >= 0 ||
        u::Compare(signature.s, GROUP_ORDER()) >= 0) {
        return VerifyStatus::InvalidSignature;
    }
    u::Uint256 t{};
    if (u::AddMod(signature.r, signature.s, GROUP_ORDER(), t) != u::Status::Success) {
        return VerifyStatus::ArithmeticError;
    }
    if (u::IsZero(t)) {
        return VerifyStatus::InvalidSignature;
    }
    const auto sg = mature::FixedMultiply(CURVE(), signature.s, generatorTable);
    const auto tp = mature::VariableMultiply(CURVE(), table, t);
    const auto sum = e::AddUnchecked(CURVE(), sg, tp);
    if (u::IsZero(sum.z)) {
        return VerifyStatus::InvalidSignature;
    }
    e::AffinePoint affine{};
    u::Uint256 r{};
    if (e::ToAffine(CURVE(), sum, affine) != e::Status::Success ||
        u::AddMod(digest, affine.x, GROUP_ORDER(), r) != u::Status::Success) {
        return VerifyStatus::ArithmeticError;
    }
    return r == signature.r ? VerifyStatus::Verified : VerifyStatus::InvalidSignature;
}
} // namespace
template <typename GReader>
CANN_CRYPTO_DEVICE_INLINE VerifyStatus VerifyDigest(
    const u::Uint256& digest, const PublicKey& key, const Signature& signature, const GReader& generatorTable) noexcept
{
    mature::PublicPointTable table;
    const auto status = CheckKeyWithTable(key, table);
    return status == VerifyStatus::Verified ?
               VerifyDigestAfterKeyValidation(digest, key, signature, table, generatorTable) :
               status;
}
#ifdef CANN_CRYPTO_DEVICE_MODEL
CANN_CRYPTO_DEVICE_INLINE VerifyStatus
VerifyDigest(const u::Uint256& digest, const PublicKey& key, const Signature& signature) noexcept
{
    return VerifyDigest(digest, key, signature, mature::HostGReader{});
}
#endif
// Readers expose GetValue(offset). Callers validate storage bounds before launch.
template <typename Reader>
CANN_CRYPTO_DEVICE_INLINE VerifyStatus ComputeMessageDigest(
    const PublicKey& key, const Reader& bytes, uint32_t idOffset, uint32_t idLength, uint32_t messageOffset,
    uint32_t messageLength, u::Uint256& za, u::Uint256& digest, mature::PublicPointTable* prepared = nullptr)
{
    if (idLength > 8191)
        return VerifyStatus::IdTooLong;
    const auto status = prepared ? CheckKeyWithTable(key, *prepared) : CheckKey(key);
    if (status != VerifyStatus::Verified)
        return status;
    HashMessageAfterKeyValidation(key.x, key.y, bytes, idOffset, idLength, messageOffset, messageLength, za, digest);
    return VerifyStatus::Verified;
}

// ComputeMessageDigest succeeds only after CheckKey has validated this immutable key.
// Keep hashing/output behavior and the parameter/key/signature error order unchanged.
template <typename Reader, typename GReader>
CANN_CRYPTO_DEVICE_INLINE VerifyStatus VerifyMessage(
    const PublicKey& key, const Signature& signature, const Reader& bytes, uint32_t idOffset, uint32_t idLength,
    uint32_t messageOffset, uint32_t messageLength, u::Uint256& za, u::Uint256& digest, const GReader& generatorTable)
{
    mature::PublicPointTable table;
    const auto status =
        ComputeMessageDigest(key, bytes, idOffset, idLength, messageOffset, messageLength, za, digest, &table);
    return status == VerifyStatus::Verified ?
               VerifyDigestAfterKeyValidation(digest, key, signature, table, generatorTable) :
               status;
}

#ifdef CANN_CRYPTO_DEVICE_MODEL
template <typename Reader>
CANN_CRYPTO_DEVICE_INLINE VerifyStatus VerifyMessage(
    const PublicKey& key, const Signature& signature, const Reader& bytes, uint32_t idOffset, uint32_t idLength,
    uint32_t messageOffset, uint32_t messageLength, u::Uint256& za, u::Uint256& digest)
{
    return VerifyMessage(
        key, signature, bytes, idOffset, idLength, messageOffset, messageLength, za, digest, mature::HostGReader{});
}
#endif
} // namespace cann_crypto::sm2::device
#endif
