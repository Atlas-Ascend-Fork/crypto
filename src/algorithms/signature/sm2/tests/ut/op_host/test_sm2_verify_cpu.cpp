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
#include <iostream>

namespace {
namespace s = cann_crypto::sm2;
namespace u = cann_crypto::math::uint256;
using s::VerifyStatus;
size_t checks = 0;
void Check(bool result, const char* label)
{
    ++checks;
    if (!result) {
        throw std::runtime_error(label);
    }
}
void KnownAnswers()
{
    for (const auto& vector : VERIFY_VECTORS) {
        const auto digest = sm2_test::Hex(vector.e);
        const auto key = sm2_test::Public(vector);
        const auto signature = sm2_test::Signature(vector);
        const auto keyBytes = sm2_test::Pack(key.x, key.y);
        const auto signatureBytes = sm2_test::Pack(signature.r, signature.s);
        Check(s::IsValidPublicKey(key), vector.label);
        Check(s::VerifyDigest(digest, key, signature) == VerifyStatus::Verified, vector.label);
        Check(s::VerifyDigest(digest, keyBytes, signatureBytes) == VerifyStatus::Verified, "raw fixed-width KAT");
        const auto decodedKey = s::DecodePublicKey(keyBytes);
        const auto decodedSignature = s::DecodeSignature(signatureBytes);
        Check(!decodedKey.infinity && decodedKey.x == key.x && decodedKey.y == key.y, "public byte order");
        Check(decodedSignature.r == signature.r && decodedSignature.s == signature.s, "signature byte order");
    }
}
void CheckPublicKeyAndEncoding(const s::Digest& digest, const s::PublicKey& key, const s::Signature& signature)
{
    for (const auto& bad :
         {s::PublicKey{}, s::PublicKey{key.x, key.y, true}, s::PublicKey{s::FIELD_PRIME, key.y, false},
          s::PublicKey{key.x, s::FIELD_PRIME, false}, s::PublicKey{{}, {}, false}, s::PublicKey{key.x, {}, false}}) {
        Check(!s::IsValidPublicKey(bad), "bad public key");
        Check(s::VerifyDigest(digest, bad, signature) == VerifyStatus::InvalidPublicKey, "bad key verification");
        Check(s::VerifyDigest(digest, bad, s::Signature{}) == VerifyStatus::InvalidPublicKey, "invalid precedence");
    }
    auto keyBytes = sm2_test::Pack(key.x, key.y);
    auto signatureBytes = sm2_test::Pack(signature.r, signature.s);
    const auto keyCopy = keyBytes, signatureCopy = signatureBytes;
    const auto digestCopy = digest;
    Check(s::VerifyDigest(digest, keyBytes, signatureBytes) == VerifyStatus::Verified, "repeat verify");
    Check(digest == digestCopy && keyBytes == keyCopy && signatureBytes == signatureCopy, "inputs unchanged");
    std::reverse(signatureBytes.begin(), signatureBytes.begin() + 32);
    Check(
        s::VerifyDigest(digest, keyBytes, signatureBytes) == VerifyStatus::InvalidSignature,
        "signature wrong byte order");
    signatureBytes = signatureCopy;
    std::reverse(keyBytes.begin(), keyBytes.begin() + 32);
    Check(s::VerifyDigest(digest, keyBytes, signatureBytes) == VerifyStatus::InvalidPublicKey, "key wrong byte order");
}
void InvalidCases()
{
    const auto& v = VERIFY_VECTORS[0];
    const auto digest = sm2_test::Hex(v.e);
    const auto key = sm2_test::Public(v);
    const auto signature = sm2_test::Signature(v);
    auto changedDigest = digest;
    changedDigest[0] ^= 1;
    Check(s::VerifyDigest(changedDigest, key, signature) == VerifyStatus::InvalidSignature, "changed e");
    auto changed = signature;
    u::Add(changed.r, u::Uint256{1}, changed.r);
    Check(s::VerifyDigest(digest, key, changed) == VerifyStatus::InvalidSignature, "changed r");
    changed = signature;
    u::Add(changed.s, u::Uint256{1}, changed.s);
    Check(s::VerifyDigest(digest, key, changed) == VerifyStatus::InvalidSignature, "changed s");
    Check(s::VerifyDigest(digest, s::GENERATOR, signature) == VerifyStatus::InvalidSignature, "wrong valid public key");
    u::Uint256 maximum{};
    maximum.fill(UINT32_MAX);
    for (const auto& bad : {u::Uint256{}, s::GROUP_ORDER, maximum}) {
        changed = signature;
        changed.r = bad;
        Check(s::VerifyDigest(digest, key, changed) == VerifyStatus::InvalidSignature, "r range");
        changed = signature;
        changed.s = bad;
        Check(s::VerifyDigest(digest, key, changed) == VerifyStatus::InvalidSignature, "s range");
    }
    u::Uint256 last{}, beforeLast{};
    u::Subtract(s::GROUP_ORDER, u::Uint256{1}, last);
    u::Subtract(s::GROUP_ORDER, u::Uint256{2}, beforeLast);
    Check(
        s::VerifyDigest(digest, key, s::Signature{u::Uint256{1}, last}) == VerifyStatus::InvalidSignature,
        "t equals zero");
    // For P=G, r=n-2 and s=1: [s]G + [r+s]P = [n]G = infinity.
    Check(
        s::VerifyDigest(digest, s::GENERATOR, s::Signature{beforeLast, u::Uint256{1}}) ==
            VerifyStatus::InvalidSignature,
        "intermediate infinity");
    CheckPublicKeyAndEncoding(digest, key, signature);
}
} // namespace
int main()
{
    try {
        KnownAnswers();
        InvalidCases();
        std::cout << "SM2 digest verify CPU checks=" << checks << " KATs=5 failures=0\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL check=" << checks << ": " << error.what() << '\n';
        return 1;
    }
}
