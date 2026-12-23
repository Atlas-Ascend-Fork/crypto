/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "../../assets/test_helpers.h"
#include "sm3_cpu_internal.h"
#include <iostream>
#include <vector>

namespace {
namespace s = cann_crypto::sm2;
namespace h = cann_crypto::sm3;
using s::MessageStatus;
using s::VerifyStatus;
size_t checks = 0;
void Check(bool result, const char* label)
{
    ++checks;
    if (!result) {
        throw std::runtime_error(label);
    }
}
void KnownMessage()
{
    const auto& v = VERIFY_VECTORS[0];
    const auto key = sm2_test::Public(v);
    const auto sig = sm2_test::Signature(v);
    constexpr char message[] = "message digest";
    const auto expectedZA = sm2_test::Hex("b2e14c5c79c6df5b85f4fe7ed8db7a262b9da7e07ccb0ea9f4747b8ccda8a4f3");
    s::Digest za{}, digest{};
    Check(
        s::ComputeZA(key, s::DEFAULT_ID.data(), s::DEFAULT_ID.size(), za) == MessageStatus::Success && za == expectedZA,
        "known ZA");
    Check(
        s::ComputeMessageDigest(
            key, s::DEFAULT_ID.data(), s::DEFAULT_ID.size(), message, sizeof(message) - 1, digest) ==
                MessageStatus::Success &&
            digest == sm2_test::Hex(v.e),
        "known message e");
    Check(s::VerifyMessage(message, sizeof(message) - 1, key, sig) == VerifyStatus::Verified, "default ID KAT");
    Check(
        s::VerifyMessage(
            message, sizeof(message) - 1, s::DEFAULT_ID.data(), s::DEFAULT_ID.size(), sm2_test::Pack(key.x, key.y),
            sm2_test::Pack(sig.r, sig.s)) == VerifyStatus::Verified,
        "explicit ID raw KAT");
    Check(
        s::VerifyMessage(message, sizeof(message) - 1, nullptr, 0, key, sig) == VerifyStatus::InvalidSignature,
        "empty ID differs from default");
    auto id = s::DEFAULT_ID;
    id[0] ^= 1;
    Check(
        s::VerifyMessage(message, sizeof(message) - 1, id.data(), id.size(), key, sig) ==
            VerifyStatus::InvalidSignature,
        "changed ID");
    std::string changed = message;
    changed[0] ^= 1;
    Check(
        s::VerifyMessage(changed.data(), changed.size(), key, sig) == VerifyStatus::InvalidSignature,
        "changed message");
    Check(
        s::VerifyMessage(message, sizeof(message) - 1, key, s::Signature{}) == VerifyStatus::InvalidSignature,
        "invalid signature");
    Check(
        s::VerifyMessage(message, sizeof(message) - 1, s::PublicKey{}, sig) == VerifyStatus::InvalidPublicKey,
        "invalid message key");
}
void ValidParameterEdges(const s::PublicKey& key, uint8_t& byte, s::Digest& output)
{
    s::Digest emptyZA{}, pointerZA{};
    Check(s::ComputeZA(key, nullptr, 0, emptyZA) == MessageStatus::Success, "empty ID accepted");
    Check(
        s::ComputeZA(key, &byte, 0, pointerZA) == MessageStatus::Success && pointerZA == emptyZA,
        "zero-length pointer ignored");
    std::vector<uint8_t> longest(s::MAX_ID_BYTES, 255);
    Check(s::ComputeZA(key, longest.data(), longest.size(), output) == MessageStatus::Success, "8191-byte ID");
    s::Digest digest{};
    Check(s::ComputeMessageDigest(key, nullptr, 0, nullptr, 0, digest) == MessageStatus::Success, "empty message");
    s::Digest expected{};
    Check(
        h::Hash(emptyZA.data(), emptyZA.size(), expected) == h::Status::Success && expected == digest,
        "empty message composition");
    auto alias = s::DEFAULT_ID;
    const auto idCopy = alias;
    std::array<uint8_t, 3> binary{0, 128, 255};
    const auto messageCopy = binary;
    Check(
        s::ComputeMessageDigest(key, alias.data(), alias.size(), binary.data(), binary.size(), digest) ==
                MessageStatus::Success &&
            alias == idCopy && binary == messageCopy,
        "binary inputs unchanged");
}
void Parameters()
{
    const auto key = sm2_test::Public(VERIFY_VECTORS[0]);
    const auto sig = sm2_test::Signature(VERIFY_VECTORS[0]);
    const s::Digest marker = sm2_test::Hex(VERIFY_VECTORS[0].e);
    s::Digest output = marker;
    uint8_t byte = 0;
    Check(s::ComputeZA(key, nullptr, 1, output) == MessageStatus::InvalidArgument && output == marker, "null ID");
    Check(
        s::ComputeZA(key, &byte, 8192, output) == MessageStatus::IdTooLong && output == marker,
        "ID overflow before read");
    Check(
        s::ComputeZA(s::PublicKey{}, nullptr, 0, output) == MessageStatus::InvalidPublicKey && output == marker,
        "bad key preserves ZA");
    Check(
        s::ComputeMessageDigest(key, nullptr, 0, nullptr, 1, output) == MessageStatus::InvalidArgument &&
            output == marker,
        "null message");
    if (sizeof(size_t) >= sizeof(uint64_t)) {
        const auto tooLong = static_cast<size_t>(h::MAX_MESSAGE_BYTES - h::DIGEST_BYTES + 1);
        Check(
            s::ComputeMessageDigest(key, nullptr, 0, &byte, tooLong, output) == MessageStatus::InputTooLong &&
                output == marker,
            "combined length overflow before read");
        Check(
            s::VerifyMessage(&byte, tooLong, nullptr, 0, key, sig) == VerifyStatus::InputTooLong,
            "verify combined overflow");
    }
    Check(s::VerifyMessage(nullptr, 1, nullptr, 0, key, sig) == VerifyStatus::InvalidArgument, "verify null message");
    Check(s::VerifyMessage(nullptr, 0, nullptr, 1, key, sig) == VerifyStatus::InvalidArgument, "verify null ID");
    Check(s::VerifyMessage(nullptr, 0, &byte, 8192, key, sig) == VerifyStatus::IdTooLong, "verify long ID");
    Check(
        s::ComputeMessageDigest(s::PublicKey{}, nullptr, 0, nullptr, 1, output) == MessageStatus::InvalidArgument &&
            output == marker,
        "parameter precedence");
    Check(
        s::ComputeMessageDigest(s::PublicKey{}, nullptr, 0, nullptr, 0, output) == MessageStatus::InvalidPublicKey &&
            output == marker,
        "bad key preserves e");
    ValidParameterEdges(key, byte, output);
}
} // namespace
int main()
{
    try {
        KnownMessage();
        Parameters();
        std::cout << "SM2 message CPU checks=" << checks << " failures=0\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL check=" << checks << ": " << error.what() << '\n';
        return 1;
    }
}
