/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "../../../../../../tests/ut/common/sm2_openssl_oracle.h"
#include "test_helpers.h"
#include <openssl/bn.h>
#include <openssl/core_names.h>
#include <openssl/ec.h>
#include <openssl/ecdsa.h>
#include <openssl/err.h>
#include <openssl/evp.h>
#include <openssl/obj_mac.h>
#include <openssl/params.h>
#include <iostream>
#include <memory>
#include <random>
#include <vector>

namespace {
namespace s = cann_crypto::sm2;
using Key = std::unique_ptr<EVP_PKEY, decltype(&EVP_PKEY_free)>;
using Context = std::unique_ptr<EVP_PKEY_CTX, decltype(&EVP_PKEY_CTX_free)>;
using Md = std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)>;
using Bn = std::unique_ptr<BIGNUM, decltype(&BN_free)>;
using Sig = std::unique_ptr<ECDSA_SIG, decltype(&ECDSA_SIG_free)>;
using Bytes = std::vector<uint8_t>;
size_t hashCases = 0, verificationCases = 0;
void Require(bool result, const char* label)
{
    if (!result) {
        throw std::runtime_error(label);
    }
}
const uint8_t* Data(const Bytes& bytes)
{
    static const uint8_t empty = 0;
    return bytes.empty() ? &empty : bytes.data();
}
Key GenerateKey()
{
    Context context(EVP_PKEY_CTX_new_from_name(nullptr, "SM2", nullptr), EVP_PKEY_CTX_free);
    Require(context && EVP_PKEY_keygen_init(context.get()) == 1, "keygen init");
    EVP_PKEY* result = nullptr;
    Require(EVP_PKEY_generate(context.get(), &result) == 1, "keygen");
    return Key(result, EVP_PKEY_free);
}
s::PublicKeyBytes ExportKey(EVP_PKEY* key)
{
    std::array<uint8_t, 65> encoded{};
    size_t length = 0;
    Require(
        EVP_PKEY_get_octet_string_param(key, OSSL_PKEY_PARAM_PUB_KEY, encoded.data(), encoded.size(), &length) == 1 &&
            length == encoded.size() && encoded[0] == 4,
        "public export");
    s::PublicKeyBytes raw{};
    std::copy(encoded.begin() + 1, encoded.end(), raw.begin());
    return raw;
}
Key ImportKey(const s::PublicKeyBytes& bytes)
{
    std::array<uint8_t, 65> encoded{};
    encoded[0] = 4;
    std::copy(bytes.begin(), bytes.end(), encoded.begin() + 1);
    char group[] = "SM2";
    OSSL_PARAM parameters[]{
        OSSL_PARAM_construct_utf8_string(OSSL_PKEY_PARAM_GROUP_NAME, group, 0),
        OSSL_PARAM_construct_octet_string(OSSL_PKEY_PARAM_PUB_KEY, encoded.data(), encoded.size()),
        OSSL_PARAM_construct_end()};
    Context context(EVP_PKEY_CTX_new_from_name(nullptr, "SM2", nullptr), EVP_PKEY_CTX_free);
    Require(context && EVP_PKEY_fromdata_init(context.get()) == 1, "public import init");
    EVP_PKEY* raw = nullptr;
    Require(EVP_PKEY_fromdata(context.get(), &raw, EVP_PKEY_PUBLIC_KEY, parameters) == 1, "public import");
    return Key(raw, EVP_PKEY_free);
}
s::Digest Hash(const Bytes& bytes)
{
    s::Digest digest{};
    unsigned int length = 0;
    Require(
        EVP_Digest(Data(bytes), bytes.size(), digest.data(), &length, EVP_sm3(), nullptr) == 1 && length == 32,
        "EVP SM3 hash");
    return digest;
}
s::Digest OracleZA(EVP_PKEY* key, const Bytes& id) { return private_oracle::ZA(private_oracle::ExportPublic(key), id); }

void HashCase(EVP_PKEY* key, const Bytes& id, const Bytes& message)
{
    const auto za = OracleZA(key, id);
    Bytes joined(za.begin(), za.end());
    joined.insert(joined.end(), message.begin(), message.end());
    const auto digest = Hash(joined);
    const auto publicKey = s::DecodePublicKey(ExportKey(key));
    s::Digest actualZA{}, actualDigest{};
    Require(
        s::ComputeZA(publicKey, Data(id), id.size(), actualZA) == s::MessageStatus::Success && actualZA == za,
        "ZA differs from independent OpenSSL serialization");
    Require(
        s::ComputeMessageDigest(publicKey, Data(id), id.size(), Data(message), message.size(), actualDigest) ==
                s::MessageStatus::Success &&
            actualDigest == digest,
        "message e differs from OpenSSL");
    ++hashCases;
}
Bytes Sign(EVP_PKEY* key, const Bytes& id, const Bytes& message)
{
    Context context(EVP_PKEY_CTX_new_from_pkey(nullptr, key, nullptr), EVP_PKEY_CTX_free);
    Md md(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    Require(
        context && md && EVP_PKEY_CTX_set1_id(context.get(), Data(id), static_cast<int>(id.size())) == 1,
        "explicit signing ID");
    EVP_MD_CTX_set_pkey_ctx(md.get(), context.get());
    Require(EVP_DigestSignInit(md.get(), nullptr, EVP_sm3(), nullptr, key) == 1, "DigestSign init");
    const size_t split = message.size() / 2;
    Require(
        EVP_DigestSignUpdate(md.get(), Data(message), split) == 1 &&
            EVP_DigestSignUpdate(md.get(), Data(message) + split, message.size() - split) == 1,
        "DigestSign chunks");
    size_t length = 0;
    Require(EVP_DigestSignFinal(md.get(), nullptr, &length) == 1, "DigestSign size");
    Bytes result(length);
    Require(EVP_DigestSignFinal(md.get(), result.data(), &length) == 1, "DigestSign final");
    result.resize(length);
    return result;
}
bool Verify(EVP_PKEY* key, const Bytes& id, const Bytes& message, const Bytes& signature)
{
    Context context(EVP_PKEY_CTX_new_from_pkey(nullptr, key, nullptr), EVP_PKEY_CTX_free);
    Md md(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    Require(
        context && md && EVP_PKEY_CTX_set1_id(context.get(), Data(id), static_cast<int>(id.size())) == 1,
        "explicit verification ID");
    EVP_MD_CTX_set_pkey_ctx(md.get(), context.get());
    Require(EVP_DigestVerifyInit(md.get(), nullptr, EVP_sm3(), nullptr, key) == 1, "DigestVerify init");
    Require(EVP_DigestVerifyUpdate(md.get(), Data(message), message.size()) == 1, "DigestVerify message");
    const int result = EVP_DigestVerifyFinal(md.get(), signature.data(), signature.size());
    Require(result >= 0, "DigestVerify operational error");
    ERR_clear_error();
    return result == 1;
}
s::Signature Decode(const Bytes& der)
{
    const auto* cursor = der.data();
    Sig signature(d2i_ECDSA_SIG(nullptr, &cursor, static_cast<long>(der.size())), ECDSA_SIG_free);
    Require(signature && cursor == der.data() + der.size(), "DER decode");
    const BIGNUM* r = nullptr;
    const BIGNUM* scalar = nullptr;
    ECDSA_SIG_get0(signature.get(), &r, &scalar);
    s::Digest rBytes{}, sBytes{};
    Require(BN_bn2binpad(r, rBytes.data(), 32) == 32 && BN_bn2binpad(scalar, sBytes.data(), 32) == 32, "DER values");
    return {sm2_test::u::FromBigEndian(rBytes), sm2_test::u::FromBigEndian(sBytes)};
}
Bytes Encode(const s::Signature& signature)
{
    const auto rBytes = sm2_test::u::ToBigEndian(signature.r), sBytes = sm2_test::u::ToBigEndian(signature.s);
    Bn r(BN_bin2bn(rBytes.data(), 32, nullptr), BN_free), scalar(BN_bin2bn(sBytes.data(), 32, nullptr), BN_free);
    Sig container(ECDSA_SIG_new(), ECDSA_SIG_free);
    Require(
        r && scalar && container && ECDSA_SIG_set0(container.get(), r.get(), scalar.get()) == 1, "DER encode values");
    r.release();
    scalar.release();
    const int length = i2d_ECDSA_SIG(container.get(), nullptr);
    Require(length > 0, "DER length");
    Bytes bytes(static_cast<size_t>(length));
    auto* cursor = bytes.data();
    Require(i2d_ECDSA_SIG(container.get(), &cursor) == length, "DER encode");
    return bytes;
}
void Compare(EVP_PKEY* key, const Bytes& id, const Bytes& message, const Bytes& signature, bool expected)
{
    const bool oracle = Verify(key, id, message, signature);
    Require(oracle == expected, "unexpected OpenSSL message result");
    const auto raw = Decode(signature);
    const auto result = s::VerifyMessage(
        Data(message), message.size(), Data(id), id.size(), ExportKey(key), sm2_test::Pack(raw.r, raw.s));
    Require(
        result == (oracle ? s::VerifyStatus::Verified : s::VerifyStatus::InvalidSignature),
        "message verification differs from OpenSSL");
    ++verificationCases;
}
Bytes Pattern(size_t length, std::mt19937& generator)
{
    Bytes result(length);
    for (auto& byte : result) {
        byte = static_cast<uint8_t>(generator());
    }
    return result;
}
void NativeVerificationCases(EVP_PKEY* key, EVP_PKEY* wrongKey, std::mt19937& generator)
{
    const std::vector<size_t> nativeIds{0, 1, 16, 17, 31, 255, 1024, 8190};
    const std::vector<size_t> nativeMessages{0, 1, 31, 32, 33, 63, 64, 4096};
    for (size_t i = 0; i < nativeIds.size(); ++i) {
        const auto id = Pattern(nativeIds[i], generator);
        const auto message = Pattern(nativeMessages[i], generator);
        const auto signature = Sign(key, id, message);
        Compare(key, id, message, signature, true);
        auto changedMessage = message;
        if (changedMessage.empty()) {
            changedMessage.push_back(1);
        } else {
            changedMessage[0] ^= 1;
        }
        Compare(key, id, changedMessage, signature, false);
        auto changedId = id;
        if (changedId.empty()) {
            changedId.push_back(0);
        } else {
            changedId[0] ^= 1;
        }
        Compare(key, changedId, message, signature, false);
        auto changedSig = Decode(signature);
        sm2_test::u::Add(changedSig.s, sm2_test::u::Uint256{1}, changedSig.s);
        Compare(key, id, message, Encode(changedSig), false);
        Compare(wrongKey, id, message, signature, false);
    }
}
} // namespace
int main()
{
    try {
        constexpr uint32_t seed = 0x534d3205U;
        std::mt19937 generator(seed);
        const auto key = GenerateKey();
        const auto wrongKey = GenerateKey();
        const auto standard =
            ImportKey(sm2_test::Pack(sm2_test::Public(VERIFY_VECTORS[0]).x, sm2_test::Public(VERIFY_VECTORS[0]).y));
        const Bytes defaultId(s::DEFAULT_ID.begin(), s::DEFAULT_ID.end());
        const std::string known = "message digest";
        Compare(
            standard.get(), defaultId, Bytes(known.begin(), known.end()),
            Encode(sm2_test::Signature(VERIFY_VECTORS[0])), true);
        HashCase(standard.get(), defaultId, Bytes(known.begin(), known.end()));
        const std::vector<size_t> idLengths{0, 1, 16, 17, 31, 255, 8191};
        const std::vector<size_t> messageLengths{0, 1, 23, 24, 25, 31, 32, 33, 55, 56, 63, 64, 65, 127, 128, 129, 4096};
        for (size_t i = 0; i < messageLengths.size(); ++i) {
            HashCase(
                key.get(), Pattern(idLengths[i % idLengths.size()], generator), Pattern(messageLengths[i], generator));
        }
        NativeVerificationCases(key.get(), wrongKey.get(), generator);
        std::cout << "SM2 message OpenSSL hash cases=" << hashCases << " verification cases=" << verificationCases
                  << " pattern seed=" << seed << '\n';
        std::cout << "Every OpenSSL sign/verify operation sets ID explicitly, including empty ID.\n";
        std::cout << OpenSSL_version(OPENSSL_VERSION) << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL hash=" << hashCases << " verify=" << verificationCases << ": " << error.what() << '\n';
        ERR_print_errors_fp(stderr);
        return 1;
    }
}
