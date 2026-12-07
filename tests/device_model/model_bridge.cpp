/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// Test-only host ABI adapters. Arithmetic executes the exact device scalar code.
#include "model_bridge.h"
namespace cann_crypto::math::uint256 {
using model_bridge::FromDevice;
using model_bridge::ToDevice;
Uint256 FromBigEndian(const Bytes32& bytes) noexcept
{
    Uint256 out{};
    for (size_t i = 0; i < 32; ++i)
        out[i / 4] |= uint32_t(bytes[31 - i]) << (8 * (i % 4));
    return out;
}
template <size_t N>
std::array<uint8_t, N * 4> Encode(const std::array<uint32_t, N>& a)
{
    std::array<uint8_t, N * 4> out{};
    for (size_t i = 0; i < N * 4; ++i)
        out[N * 4 - 1 - i] = uint8_t(a[i / 4] >> (8 * (i % 4)));
    return out;
}
Bytes32 ToBigEndian(const Uint256& a) noexcept { return Encode(a); }
Bytes64 ToBigEndian(const Uint512& a) noexcept { return Encode(a); }
bool IsZero(const Uint256& a) noexcept { return device::IsZero(ToDevice(a)); }
int Compare(const Uint256& a, const Uint256& b) noexcept { return device::Compare(ToDevice(a), ToDevice(b)); }
uint32_t Add(const Uint256& a, const Uint256& b, Uint256& out) noexcept
{
    device::Uint256 result{};
    auto status = device::Add(ToDevice(a), ToDevice(b), result);
    out = FromDevice(result);
    return status;
}
uint32_t Subtract(const Uint256& a, const Uint256& b, Uint256& out) noexcept
{
    device::Uint256 result{};
    auto status = device::Subtract(ToDevice(a), ToDevice(b), result);
    out = FromDevice(result);
    return status;
}
Uint512 Multiply(const Uint256& a, const Uint256& b) noexcept
{
    return FromDevice(device::Multiply(ToDevice(a), ToDevice(b)));
}
Status Reduce(const Uint256& a, const Uint256& m, Uint256& out) noexcept
{
    auto result = ToDevice(out);
    auto status = device::Reduce(ToDevice(a), ToDevice(m), result);
    out = FromDevice(result);
    return static_cast<Status>(status);
}
Status Reduce(const Uint512& a, const Uint256& m, Uint256& out) noexcept
{
    auto result = ToDevice(out);
    auto status = device::Reduce(ToDevice(a), ToDevice(m), result);
    out = FromDevice(result);
    return static_cast<Status>(status);
}
Status AddMod(const Uint256& a, const Uint256& b, const Uint256& m, Uint256& out) noexcept
{
    auto result = ToDevice(out);
    auto status = device::AddMod(ToDevice(a), ToDevice(b), ToDevice(m), result);
    out = FromDevice(result);
    return static_cast<Status>(status);
}
Status SubtractMod(const Uint256& a, const Uint256& b, const Uint256& m, Uint256& out) noexcept
{
    auto result = ToDevice(out);
    auto status = device::SubtractMod(ToDevice(a), ToDevice(b), ToDevice(m), result);
    out = FromDevice(result);
    return static_cast<Status>(status);
}
Status MultiplyMod(const Uint256& a, const Uint256& b, const Uint256& m, Uint256& out) noexcept
{
    auto result = ToDevice(out);
    auto status = device::MultiplyMod(ToDevice(a), ToDevice(b), ToDevice(m), result);
    out = FromDevice(result);
    return static_cast<Status>(status);
}
Status SquareMod(const Uint256& a, const Uint256& m, Uint256& out) noexcept
{
    auto result = ToDevice(out);
    auto status = device::SquareMod(ToDevice(a), ToDevice(m), result);
    out = FromDevice(result);
    return static_cast<Status>(status);
}
Status InverseMod(const Uint256& a, const Uint256& m, Uint256& out) noexcept
{
    auto result = ToDevice(out);
    auto status = device::InverseMod(ToDevice(a), ToDevice(m), result);
    out = FromDevice(result);
    return static_cast<Status>(status);
}
} // namespace cann_crypto::math::uint256
namespace cann_crypto::math::ec256 {
using model_bridge::FromDevice;
using model_bridge::ToDevice;
bool IsValidCurve(const Curve& c) noexcept { return device::IsValidCurve(ToDevice(c)); }
bool IsOnCurve(const Curve& c, const AffinePoint& p) noexcept { return device::IsOnCurve(ToDevice(c), ToDevice(p)); }
Status Negate(const Curve& c, const AffinePoint& p, AffinePoint& out) noexcept
{
    auto result = ToDevice(out);
    auto status = device::Negate(ToDevice(c), ToDevice(p), result);
    out = FromDevice(result);
    return static_cast<Status>(status);
}
Status Double(const Curve& c, const AffinePoint& p, AffinePoint& out) noexcept
{
    auto result = ToDevice(out);
    auto status = device::Double(ToDevice(c), ToDevice(p), result);
    out = FromDevice(result);
    return static_cast<Status>(status);
}
Status Add(const Curve& c, const AffinePoint& a, const AffinePoint& b, AffinePoint& out) noexcept
{
    auto result = ToDevice(out);
    auto status = device::Add(ToDevice(c), ToDevice(a), ToDevice(b), result);
    out = FromDevice(result);
    return static_cast<Status>(status);
}
Status ScalarMultiply(const Curve& c, const AffinePoint& p, const Uint256& scalar, AffinePoint& out) noexcept
{
    auto result = ToDevice(out);
    auto status = device::ScalarMultiply(ToDevice(c), ToDevice(p), ToDevice(scalar), result);
    out = FromDevice(result);
    return static_cast<Status>(status);
}
bool IsOnCurve(const Curve& c, const JacobianPoint& p) noexcept { return device::IsOnCurve(ToDevice(c), ToDevice(p)); }
Status Negate(const Curve& c, const JacobianPoint& p, JacobianPoint& out) noexcept
{
    auto result = ToDevice(out);
    auto status = device::Negate(ToDevice(c), ToDevice(p), result);
    out = FromDevice(result);
    return static_cast<Status>(status);
}
Status Double(const Curve& c, const JacobianPoint& p, JacobianPoint& out) noexcept
{
    auto result = ToDevice(out);
    auto status = device::Double(ToDevice(c), ToDevice(p), result);
    out = FromDevice(result);
    return static_cast<Status>(status);
}
Status Add(const Curve& c, const JacobianPoint& a, const JacobianPoint& b, JacobianPoint& out) noexcept
{
    auto result = ToDevice(out);
    auto status = device::Add(ToDevice(c), ToDevice(a), ToDevice(b), result);
    out = FromDevice(result);
    return static_cast<Status>(status);
}
Status ScalarMultiply(const Curve& c, const JacobianPoint& p, const Uint256& scalar, JacobianPoint& out) noexcept
{
    auto result = ToDevice(out);
    auto status = device::ScalarMultiply(ToDevice(c), ToDevice(p), ToDevice(scalar), result);
    out = FromDevice(result);
    return static_cast<Status>(status);
}
Status ToJacobian(const Curve& c, const AffinePoint& p, JacobianPoint& out) noexcept
{
    auto result = ToDevice(out);
    auto status = device::ToJacobian(ToDevice(c), ToDevice(p), result);
    out = FromDevice(result);
    return static_cast<Status>(status);
}
Status ToAffine(const Curve& c, const JacobianPoint& p, AffinePoint& out) noexcept
{
    auto result = ToDevice(out);
    auto status = device::ToAffine(ToDevice(c), ToDevice(p), result);
    out = FromDevice(result);
    return static_cast<Status>(status);
}
} // namespace cann_crypto::math::ec256
namespace cann_crypto::sm2 {
PublicKey DecodePublicKey(const PublicKeyBytes& bytes) noexcept
{
    Digest x{}, y{};
    for (size_t i = 0; i < 32; ++i) {
        x[i] = bytes[i];
        y[i] = bytes[32 + i];
    }
    return {math::uint256::FromBigEndian(x), math::uint256::FromBigEndian(y), false};
}
Signature DecodeSignature(const SignatureBytes& bytes) noexcept
{
    const auto p = DecodePublicKey(bytes);
    return {p.x, p.y};
}
bool IsValidPublicKey(const PublicKey& p) noexcept { return device::IsValidPublicKey(model_bridge::ToDevice(p)); }
VerifyStatus VerifyDigest(const Digest& digest, const PublicKey& p, const Signature& s) noexcept
{
    return device::VerifyDigest(
        model_bridge::ToDevice(math::uint256::FromBigEndian(digest)), model_bridge::ToDevice(p),
        {model_bridge::ToDevice(s.r), model_bridge::ToDevice(s.s)});
}
VerifyStatus VerifyDigest(const Digest& digest, const PublicKeyBytes& p, const SignatureBytes& s) noexcept
{
    return VerifyDigest(digest, DecodePublicKey(p), DecodeSignature(s));
}
} // namespace cann_crypto::sm2
