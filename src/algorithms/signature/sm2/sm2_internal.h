/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef CANN_CRYPTO_SM2_INTERNAL_H
#define CANN_CRYPTO_SM2_INTERNAL_H

#include "sm2_curve.h"
#include "sm2_status.h"
#include <array>
#include <cstddef>
#include <cstdint>

namespace cann_crypto::sm2 {
using Digest = math::uint256::Bytes32;
using PublicKey = math::ec256::AffinePoint;
using PublicKeyBytes = std::array<uint8_t, 64>; // Big-endian x || y, no 04 prefix.
using SignatureBytes = std::array<uint8_t, 64>; // Big-endian r || s, not DER.
struct Signature {
    math::uint256::Uint256 r{};
    math::uint256::Uint256 s{};
};
inline constexpr size_t MAX_ID_BYTES = 8191; // 16-bit ENTL in bits; byte-aligned ID only.
inline constexpr std::array<uint8_t, 16> DEFAULT_ID{'1', '2', '3', '4', '5', '6', '7', '8',
                                                    '1', '2', '3', '4', '5', '6', '7', '8'};

// Fixed-width decoding only; validity is checked by VerifyDigest/IsValidPublicKey.
PublicKey DecodePublicKey(const PublicKeyBytes& bytes) noexcept;
Signature DecodeSignature(const SignatureBytes& bytes) noexcept;
// Finite, canonical, on curveSM2, and [n]P = infinity. No caching.
bool IsValidPublicKey(const PublicKey& publicKey) noexcept;

// Internal CPU interface; digest is the 32-byte big-endian e, normally SM3(ZA || M).
// Does not hash the message or calculate ZA. All inputs are read-only.
// Public-key validation precedes signature validation if both inputs are invalid.
// Signature requires 1 <= r,s < n, t=(r+s)%n != 0, finite [s]G+[t]P,
// and (e+x1)%n == r. Digest may be >= n; it is not truncated or rejected.
VerifyStatus VerifyDigest(const Digest& digest, const PublicKey& publicKey, const Signature& signature) noexcept;
VerifyStatus VerifyDigest(
    const Digest& digest, const PublicKeyBytes& publicKey, const SignatureBytes& signature) noexcept;

// Byte-aligned ID; null is accepted only for length 0. Empty ID is NOT DEFAULT_ID.
// Errors preserve output. Parameter errors precede public-key validation.
MessageStatus ComputeZA(const PublicKey& publicKey, const void* id, size_t idLength, Digest& output) noexcept;
MessageStatus ComputeMessageDigest(
    const PublicKey& publicKey, const void* id, size_t idLength, const void* message, size_t messageLength,
    Digest& output) noexcept;
VerifyStatus VerifyMessage(
    const void* message, size_t messageLength, const void* id, size_t idLength, const PublicKey& publicKey,
    const Signature& signature) noexcept;
VerifyStatus VerifyMessage(
    const void* message, size_t messageLength, const void* id, size_t idLength, const PublicKeyBytes& publicKey,
    const SignatureBytes& signature) noexcept;
// Convenience overload explicitly uses DEFAULT_ID.
VerifyStatus VerifyMessage(
    const void* message, size_t messageLength, const PublicKey& publicKey, const Signature& signature) noexcept;
} // namespace cann_crypto::sm2
#endif
