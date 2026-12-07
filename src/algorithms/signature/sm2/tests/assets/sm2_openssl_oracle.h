/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef CANN_SM2_PRIVATE_ORACLE_H
#define CANN_SM2_PRIVATE_ORACLE_H
#include <openssl/bn.h>
#include <openssl/ec.h>
#include <openssl/ecdsa.h>
#include <openssl/evp.h>
#include <openssl/obj_mac.h>
#include <openssl/opensslv.h>
#if OPENSSL_VERSION_NUMBER >= 0x30000000L
#include <openssl/core_names.h>
#include <openssl/param_build.h>
#endif
#include <array>
#include <vector>
#include <memory>
#include <stdexcept>
#include <algorithm>
namespace private_oracle {
using Bytes = std::vector<uint8_t>;
using B32 = std::array<uint8_t, 32>;
using B64 = std::array<uint8_t, 64>;
using Bn = std::unique_ptr<BIGNUM, decltype(&BN_clear_free)>;
using Key = std::unique_ptr<EVP_PKEY, decltype(&EVP_PKEY_free)>;
using Ctx = std::unique_ptr<EVP_PKEY_CTX, decltype(&EVP_PKEY_CTX_free)>;
using Group = std::unique_ptr<EC_GROUP, decltype(&EC_GROUP_free)>;
using Point = std::unique_ptr<EC_POINT, decltype(&EC_POINT_free)>;
using BnCtx = std::unique_ptr<BN_CTX, decltype(&BN_CTX_free)>;
inline void Check(bool ok, const char* label)
{
    if (!ok)
        throw std::runtime_error(label);
}
inline Bn Number()
{
    Bn b(BN_new(), BN_clear_free);
    Check(bool(b), "BN allocation");
    return b;
}
inline Bn Decode(const uint8_t* p, size_t n = 32)
{
    Bn b(BN_bin2bn(p, static_cast<int>(n), nullptr), BN_clear_free);
    Check(bool(b), "BN decode");
    return b;
}
inline B32 Scalar(unsigned value)
{
    B32 b{};
    for (int i = 31; i >= 0; --i) {
        b[i] = value & 255U;
        value >>= 8;
    }
    return b;
}
inline B32 Encode(const BIGNUM* b)
{
    B32 out{};
    Check(BN_bn2binpad(b, out.data(), 32) == 32, "BN encode");
    return out;
}
inline B32 Hash(const Bytes& input)
{
    B32 out{};
    unsigned n = 0;
    Check(EVP_Digest(input.data(), input.size(), out.data(), &n, EVP_sm3(), nullptr) == 1 && n == 32, "EVP SM3");
    return out;
}
inline void Append(Bytes& out, const uint8_t* p, size_t n) { out.insert(out.end(), p, p + n); }
inline B64 Public(const B32& scalar)
{
    Group g(EC_GROUP_new_by_curve_name(NID_sm2), EC_GROUP_free);
    BnCtx ctx(BN_CTX_new(), BN_CTX_free);
    auto d = Decode(scalar.data());
    Point p(EC_POINT_new(g.get()), EC_POINT_free);
    Check(
        g && ctx && p && EC_POINT_mul(g.get(), p.get(), d.get(), nullptr, nullptr, ctx.get()) == 1, "public multiply");
    std::array<uint8_t, 65> bytes{};
    Check(
        EC_POINT_point2oct(g.get(), p.get(), POINT_CONVERSION_UNCOMPRESSED, bytes.data(), 65, ctx.get()) == 65,
        "public serialize");
    B64 out{};
    std::copy_n(bytes.begin() + 1, 64, out.begin());
    return out;
}
inline Key Import(const B32& scalar, const B64& pub)
{
    std::array<uint8_t, 65> encoded{};
    encoded[0] = 4;
    std::copy(pub.begin(), pub.end(), encoded.begin() + 1);
    auto d = Decode(scalar.data());
    EVP_PKEY* raw = nullptr;
#if OPENSSL_VERSION_NUMBER >= 0x30000000L
    Ctx ctx(EVP_PKEY_CTX_new_from_name(nullptr, "SM2", nullptr), EVP_PKEY_CTX_free);
    std::unique_ptr<OSSL_PARAM_BLD, decltype(&OSSL_PARAM_BLD_free)> builder(OSSL_PARAM_BLD_new(), OSSL_PARAM_BLD_free);
    Check(
        ctx && builder && OSSL_PARAM_BLD_push_utf8_string(builder.get(), OSSL_PKEY_PARAM_GROUP_NAME, "SM2", 0) == 1 &&
            OSSL_PARAM_BLD_push_BN(builder.get(), OSSL_PKEY_PARAM_PRIV_KEY, d.get()) == 1 &&
            OSSL_PARAM_BLD_push_octet_string(builder.get(), OSSL_PKEY_PARAM_PUB_KEY, encoded.data(), encoded.size()) ==
                1,
        "key parameters");
    std::unique_ptr<OSSL_PARAM, decltype(&OSSL_PARAM_free)> params(
        OSSL_PARAM_BLD_to_param(builder.get()), OSSL_PARAM_free);
    Check(
        params && EVP_PKEY_fromdata_init(ctx.get()) == 1 &&
            EVP_PKEY_fromdata(ctx.get(), &raw, EVP_PKEY_KEYPAIR, params.get()) == 1,
        "key import");
#else
    EC_KEY* legacy = EC_KEY_new_by_curve_name(NID_sm2);
    Check(legacy != nullptr, "legacy key");
    const EC_GROUP* group = EC_KEY_get0_group(legacy);
    Point p(EC_POINT_new(group), EC_POINT_free);
    Check(
        p && EC_POINT_oct2point(group, p.get(), encoded.data(), 65, nullptr) == 1 &&
            EC_KEY_set_private_key(legacy, d.get()) == 1 && EC_KEY_set_public_key(legacy, p.get()) == 1,
        "legacy import");
    raw = EVP_PKEY_new();
    Check(
        raw && EVP_PKEY_assign_EC_KEY(raw, legacy) == 1 && EVP_PKEY_set_alias_type(raw, EVP_PKEY_SM2) == 1,
        "legacy assign");
#endif
    return Key(raw, EVP_PKEY_free);
}
inline Bytes DerSignature(const B64& raw)
{
    std::unique_ptr<ECDSA_SIG, decltype(&ECDSA_SIG_free)> sig(ECDSA_SIG_new(), ECDSA_SIG_free);
    auto r = Decode(raw.data()), s = Decode(raw.data() + 32);
    Check(sig && ECDSA_SIG_set0(sig.get(), r.get(), s.get()) == 1, "DER values");
    r.release();
    s.release();
    const int n = i2d_ECDSA_SIG(sig.get(), nullptr);
    Check(n > 0, "DER size");
    Bytes bytes(n);
    uint8_t* p = bytes.data();
    Check(i2d_ECDSA_SIG(sig.get(), &p) == n, "DER encode");
    return bytes;
}
inline bool VerifyDigest(EVP_PKEY* key, const B32& digest, const B64& signature)
{
    Ctx ctx(EVP_PKEY_CTX_new(key, nullptr), EVP_PKEY_CTX_free);
    auto der = DerSignature(signature);
    Check(
        ctx && EVP_PKEY_verify_init(ctx.get()) == 1 && EVP_PKEY_CTX_set_signature_md(ctx.get(), EVP_sm3()) == 1,
        "verify init");
    return EVP_PKEY_verify(ctx.get(), der.data(), der.size(), digest.data(), digest.size()) == 1;
}
inline B64 ExportPublic(EVP_PKEY* key)
{
    std::array<uint8_t, 65> bytes{};
#if OPENSSL_VERSION_NUMBER >= 0x30000000L
    size_t length = 0;
    Check(
        EVP_PKEY_get_octet_string_param(key, OSSL_PKEY_PARAM_PUB_KEY, bytes.data(), bytes.size(), &length) == 1 &&
            length == 65 && bytes[0] == 4,
        "public export");
#else
    // OpenSSL 1.1's typed getter rejects an SM2 alias even though its base
    // type and borrowed storage are EC. Do not change the live key's alias.
    Check(EVP_PKEY_base_id(key) == EVP_PKEY_EC, "public EC base type");
    const auto* ec = static_cast<const EC_KEY*>(EVP_PKEY_get0(key));
    Check(ec != nullptr, "public EC key");
    Check(
        EC_POINT_point2oct(
            EC_KEY_get0_group(ec), EC_KEY_get0_public_key(ec), POINT_CONVERSION_UNCOMPRESSED, bytes.data(),
            bytes.size(), nullptr) == 65 &&
            bytes[0] == 4,
        "public export");
#endif
    B64 result{};
    std::copy_n(bytes.begin() + 1, 64, result.begin());
    return result;
}
inline B32 ZA(const B64& pub, const Bytes& id)
{
    Group group(EC_GROUP_new_by_curve_name(NID_sm2), EC_GROUP_free);
    BnCtx ctx(BN_CTX_new(), BN_CTX_free);
    auto a = Number(), b = Number(), gx = Number(), gy = Number();
    Check(
        group && ctx && EC_GROUP_get_curve(group.get(), nullptr, a.get(), b.get(), ctx.get()) == 1 &&
            EC_POINT_get_affine_coordinates(
                group.get(), EC_GROUP_get0_generator(group.get()), gx.get(), gy.get(), ctx.get()) == 1,
        "ZA parameters");
    Bytes bytes{static_cast<uint8_t>((id.size() * 8) >> 8), static_cast<uint8_t>(id.size() * 8)};
    bytes.insert(bytes.end(), id.begin(), id.end());
    for (auto n : {a.get(), b.get(), gx.get(), gy.get()}) {
        const auto encoded = Encode(n);
        Append(bytes, encoded.data(), 32);
    }
    Append(bytes, pub.data(), 64);
    return Hash(bytes);
}
inline bool VerifyMessage(EVP_PKEY* key, const Bytes& id, const Bytes& msg, const B64& signature)
{
    // OpenSSL's high-level SM2 implementation rejects 8191-byte IDs.
    // Keep the standard 16-bit ENTL boundary: independently serialize ZA,
    // use OpenSSL SM3, then OpenSSL's raw SM2 digest verifier for this case.
    if (id.size() == 8191) {
        const auto za = ZA(ExportPublic(key), id);
        Bytes joined(za.begin(), za.end());
        joined.insert(joined.end(), msg.begin(), msg.end());
        return VerifyDigest(key, Hash(joined), signature);
    }
    Ctx ctx(EVP_PKEY_CTX_new(key, nullptr), EVP_PKEY_CTX_free);
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> md(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    const uint8_t empty = 0;
    Check(
        ctx && md && EVP_PKEY_CTX_set1_id(ctx.get(), id.empty() ? &empty : id.data(), static_cast<int>(id.size())) == 1,
        "ID");
    EVP_MD_CTX_set_pkey_ctx(md.get(), ctx.get());
    Check(EVP_DigestVerifyInit(md.get(), nullptr, EVP_sm3(), nullptr, key) == 1, "message init");
    const auto der = DerSignature(signature);
    return EVP_DigestVerify(md.get(), der.data(), der.size(), msg.data(), msg.size()) == 1;
}
inline Bytes Crypt(EVP_PKEY* key, const Bytes& input, bool encrypt)
{
    Ctx ctx(EVP_PKEY_CTX_new(key, nullptr), EVP_PKEY_CTX_free);
    size_t n = 0;
    Check(ctx && (encrypt ? EVP_PKEY_encrypt_init(ctx.get()) : EVP_PKEY_decrypt_init(ctx.get())) == 1, "cipher init");
    Check(
        (encrypt ? EVP_PKEY_encrypt(ctx.get(), nullptr, &n, input.data(), input.size()) :
                   EVP_PKEY_decrypt(ctx.get(), nullptr, &n, input.data(), input.size())) == 1,
        "cipher size");
    Bytes out(n);
    Check(
        (encrypt ? EVP_PKEY_encrypt(ctx.get(), out.data(), &n, input.data(), input.size()) :
                   EVP_PKEY_decrypt(ctx.get(), out.data(), &n, input.data(), input.size())) == 1,
        "cipher operation");
    out.resize(n);
    return out;
}
} // namespace private_oracle
#endif
