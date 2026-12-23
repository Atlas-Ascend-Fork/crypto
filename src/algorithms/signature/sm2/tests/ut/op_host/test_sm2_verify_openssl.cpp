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
#include <openssl/bn.h>
#include <openssl/core_names.h>
#include <openssl/ecdsa.h>
#include <openssl/err.h>
#include <openssl/evp.h>
#include <openssl/params.h>
#include <iostream>
#include <memory>
#include <random>
#include <vector>

namespace {
namespace s = cann_crypto::sm2;
namespace u = cann_crypto::math::uint256;
using Key = std::unique_ptr<EVP_PKEY, decltype(&EVP_PKEY_free)>;
using Context = std::unique_ptr<EVP_PKEY_CTX, decltype(&EVP_PKEY_CTX_free)>;
using Bn = std::unique_ptr<BIGNUM, decltype(&BN_free)>;
using DerSignature = std::unique_ptr<ECDSA_SIG, decltype(&ECDSA_SIG_free)>;
size_t cases = 0;
size_t validCases = 0;
void Require(bool condition, const char* label)
{
    if (!condition) {
        throw std::runtime_error(label);
    }
}
Key GenerateKey()
{
    Context context(EVP_PKEY_CTX_new_from_name(nullptr, "SM2", nullptr), EVP_PKEY_CTX_free);
    Require(context && EVP_PKEY_keygen_init(context.get()) == 1, "SM2 keygen init");
    EVP_PKEY* raw = nullptr;
    Require(EVP_PKEY_generate(context.get(), &raw) == 1, "SM2 keygen");
    return Key(raw, EVP_PKEY_free);
}
Key ImportKey(const s::PublicKey& publicKey)
{
    const auto raw = sm2_test::Pack(publicKey.x, publicKey.y);
    std::array<uint8_t, 65> encoded{};
    encoded[0] = 4;
    std::copy(raw.begin(), raw.end(), encoded.begin() + 1);
    char group[] = "SM2";
    OSSL_PARAM parameters[]{
        OSSL_PARAM_construct_utf8_string(OSSL_PKEY_PARAM_GROUP_NAME, group, 0),
        OSSL_PARAM_construct_octet_string(OSSL_PKEY_PARAM_PUB_KEY, encoded.data(), encoded.size()),
        OSSL_PARAM_construct_end()};
    Context context(EVP_PKEY_CTX_new_from_name(nullptr, "SM2", nullptr), EVP_PKEY_CTX_free);
    Require(context && EVP_PKEY_fromdata_init(context.get()) == 1, "SM2 fromdata init");
    EVP_PKEY* result = nullptr;
    Require(EVP_PKEY_fromdata(context.get(), &result, EVP_PKEY_PUBLIC_KEY, parameters) == 1, "SM2 public import");
    return Key(result, EVP_PKEY_free);
}
s::PublicKey ExportKey(EVP_PKEY* key)
{
    std::array<uint8_t, 65> bytes{};
    size_t length = 0;
    Require(
        EVP_PKEY_get_octet_string_param(key, OSSL_PKEY_PARAM_PUB_KEY, bytes.data(), bytes.size(), &length) == 1 &&
            length == bytes.size() && bytes[0] == 4,
        "SM2 public export");
    s::PublicKeyBytes raw{};
    std::copy(bytes.begin() + 1, bytes.end(), raw.begin());
    return s::DecodePublicKey(raw);
}
Bn Decode(const u::Uint256& value)
{
    const auto bytes = u::ToBigEndian(value);
    Bn result(BN_bin2bn(bytes.data(), 32, nullptr), BN_free);
    Require(result != nullptr, "BN_bin2bn");
    return result;
}
u::Uint256 Encode(const BIGNUM* number)
{
    s::Digest bytes{};
    Require(BN_bn2binpad(number, bytes.data(), 32) == 32, "BN_bn2binpad");
    return u::FromBigEndian(bytes);
}
std::vector<uint8_t> EncodeDer(const s::Signature& signature)
{
    DerSignature result(ECDSA_SIG_new(), ECDSA_SIG_free);
    auto r = Decode(signature.r);
    auto scalar = Decode(signature.s);
    Require(result && ECDSA_SIG_set0(result.get(), r.get(), scalar.get()) == 1, "DER signature values");
    r.release();
    scalar.release();
    const int length = i2d_ECDSA_SIG(result.get(), nullptr);
    Require(length > 0, "DER signature size");
    std::vector<uint8_t> bytes(static_cast<size_t>(length));
    auto* cursor = bytes.data();
    Require(i2d_ECDSA_SIG(result.get(), &cursor) == length, "DER signature encode");
    return bytes;
}
s::Signature DecodeDer(const std::vector<uint8_t>& bytes)
{
    const auto* cursor = bytes.data();
    DerSignature signature(d2i_ECDSA_SIG(nullptr, &cursor, static_cast<long>(bytes.size())), ECDSA_SIG_free);
    Require(signature && cursor == bytes.data() + bytes.size(), "DER signature parse");
    const BIGNUM* r = nullptr;
    const BIGNUM* scalar = nullptr;
    ECDSA_SIG_get0(signature.get(), &r, &scalar);
    return {Encode(r), Encode(scalar)};
}
s::Signature Sign(EVP_PKEY* key, const s::Digest& digest)
{
    Context context(EVP_PKEY_CTX_new_from_pkey(nullptr, key, nullptr), EVP_PKEY_CTX_free);
    Require(
        context && EVP_PKEY_sign_init(context.get()) == 1 &&
            EVP_PKEY_CTX_set_signature_md(context.get(), EVP_sm3()) == 1,
        "SM2 digest sign init");
    size_t length = 0;
    Require(EVP_PKEY_sign(context.get(), nullptr, &length, digest.data(), digest.size()) == 1, "sign size");
    std::vector<uint8_t> bytes(length);
    Require(EVP_PKEY_sign(context.get(), bytes.data(), &length, digest.data(), digest.size()) == 1, "sign digest");
    bytes.resize(length);
    return DecodeDer(bytes);
}
bool OracleVerify(EVP_PKEY* key, const s::Digest& digest, const s::Signature& signature)
{
    const auto bytes = EncodeDer(signature);
    Context context(EVP_PKEY_CTX_new_from_pkey(nullptr, key, nullptr), EVP_PKEY_CTX_free);
    Require(
        context && EVP_PKEY_verify_init(context.get()) == 1 &&
            EVP_PKEY_CTX_set_signature_md(context.get(), EVP_sm3()) == 1,
        "SM2 digest verify init");
    const int result = EVP_PKEY_verify(context.get(), bytes.data(), bytes.size(), digest.data(), digest.size());
    Require(result >= 0, "OpenSSL verification operational error");
    ERR_clear_error();
    return result == 1;
}
void Compare(
    EVP_PKEY* key, const s::PublicKey& publicKey, const s::Digest& digest, const s::Signature& signature, bool expected)
{
    const bool oracle = OracleVerify(key, digest, signature);
    Require(oracle == expected, "unexpected OpenSSL result");
    const auto actual = s::VerifyDigest(digest, publicKey, signature);
    Require(
        actual == (oracle ? s::VerifyStatus::Verified : s::VerifyStatus::InvalidSignature),
        "SM2 result differs from OpenSSL");
    ++cases;
    if (oracle) {
        ++validCases;
    }
}
void GeneratedSignatureCases(std::mt19937& generator)
{
    const auto wrongKey = GenerateKey();
    const auto wrongPublic = ExportKey(wrongKey.get());
    for (size_t i = 0; i < 8; ++i) {
        const auto key = GenerateKey();
        const auto publicKey = ExportKey(key.get());
        s::Digest digest{};
        for (auto& byte : digest) {
            byte = static_cast<uint8_t>(generator());
        }
        if (i == 0) {
            digest.fill(0);
        }
        if (i == 1) {
            digest.fill(255);
        }
        const auto signature = Sign(key.get(), digest);
        Compare(key.get(), publicKey, digest, signature, true);
        auto mutatedDigest = digest;
        mutatedDigest[i] ^= 1;
        Compare(key.get(), publicKey, mutatedDigest, signature, false);
        auto mutated = signature;
        u::Add(mutated.s, u::Uint256{1}, mutated.s);
        Compare(key.get(), publicKey, digest, mutated, false);
        Compare(wrongKey.get(), wrongPublic, digest, signature, false);
        mutated = signature;
        if (i % 2 == 0) {
            mutated.r = {};
        } else {
            mutated.s = s::GROUP_ORDER;
        }
        Compare(key.get(), publicKey, digest, mutated, false);
    }
}
} // namespace
int main()
{
    try {
        constexpr uint32_t seed = 0x534d3204U;
        std::mt19937 generator(seed);
        for (const auto& vector : VERIFY_VECTORS) {
            const auto publicKey = sm2_test::Public(vector);
            const auto key = ImportKey(publicKey);
            Compare(key.get(), publicKey, sm2_test::Hex(vector.e), sm2_test::Signature(vector), true);
        }
        GeneratedSignatureCases(generator);
        const auto generatorKey = ImportKey(s::GENERATOR);
        u::Uint256 last{}, beforeLast{};
        u::Subtract(s::GROUP_ORDER, u::Uint256{1}, last);
        u::Subtract(s::GROUP_ORDER, u::Uint256{2}, beforeLast);
        Compare(generatorKey.get(), s::GENERATOR, s::Digest{}, {u::Uint256{1}, last}, false);
        Compare(generatorKey.get(), s::GENERATOR, s::Digest{}, {beforeLast, u::Uint256{1}}, false);
        std::cout << "SM2 OpenSSL digest verification cases=" << cases << " valid=" << validCases
                  << " invalid=" << cases - validCases << " digest seed=" << seed << '\n';
        std::cout << "Keys and signing nonces generated by OpenSSL RAND; fixed KATs reproducible.\n";
        std::cout << OpenSSL_version(OPENSSL_VERSION) << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL case=" << cases << ": " << error.what() << '\n';
        ERR_print_errors_fp(stderr);
        return 1;
    }
}
