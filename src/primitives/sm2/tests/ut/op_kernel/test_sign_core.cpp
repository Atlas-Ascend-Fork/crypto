/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#define CANN_CRYPTO_DEVICE_MODEL 1
#include "../../../op_kernel/private_core.h"
#include "sm2_openssl_oracle.h"
#include <iostream>
#include <random>
namespace q = cann_crypto::math::sm2_secret;
namespace core = cann_crypto::sm2::private_batch;
using namespace private_oracle;
struct Read {
    const uint8_t* data;
    uint8_t GetValue(uint32_t i) const { return data[i]; }
};
q::Number Convert(const B32& bytes) { return q::Read(Read{bytes.data()}, 0); }
B32 EncodeNumber(const q::Number& x)
{
    B32 out{};
    for (unsigned j = 0; j < 32; ++j)
        out[j] = q::Byte(x, j);
    return out;
}
namespace {
void CompareSignature(const B32& db, const B32& kb, const B32& eb, const EC_GROUP* group, const BIGNUM* n, BN_CTX* ctx)
{
    auto d = Decode(db.data()), k = Decode(kb.data()), e = Decode(eb.data()), x = Number(), y = Number(), rr = Number(),
         ss = Number(), temp = Number(), inverse = Number();
    Point point(EC_POINT_new(group), EC_POINT_free);
    Check(
        EC_POINT_mul(group, point.get(), k.get(), nullptr, nullptr, ctx) == 1 &&
            EC_POINT_get_affine_coordinates(group, point.get(), x.get(), y.get(), ctx) == 1,
        "reference nonce point");
    Check(
        BN_mod_add(rr.get(), e.get(), x.get(), n, ctx) == 1 && BN_mod_mul(temp.get(), rr.get(), d.get(), n, ctx) == 1 &&
            BN_mod_sub(ss.get(), k.get(), temp.get(), n, ctx) == 1,
        "reference sign numerator");
    BN_copy(temp.get(), d.get());
    BN_add_word(temp.get(), 1);
    Check(
        BN_mod_inverse(inverse.get(), temp.get(), n, ctx) && BN_mod_mul(ss.get(), ss.get(), inverse.get(), n, ctx) == 1,
        "reference sign inverse");
    core::Signature signature{};
    const auto status = core::SignAttempt(Convert(db), Convert(eb), Convert(kb), signature);
    Check(
        status == 0 && EncodeNumber(signature.r) == Encode(rr.get()) && EncodeNumber(signature.s) == Encode(ss.get()),
        "independent deterministic signature");
}

size_t CheckDeterministicSignatures(const EC_GROUP* group, const BIGNUM* n, BN_CTX* ctx)
{
    std::mt19937_64 generator(0x534d325349474eULL);
    size_t cases = 0;
    for (unsigned i = 0; i < 96; ++i) {
        B32 db{}, kb{}, eb{};
        for (unsigned j = 0; j < 32; ++j) {
            db[j] = generator();
            kb[j] = generator();
            eb[j] = generator();
        }
        db[0] &= 0x7F;
        kb[0] &= 0x7F;
        db[31] |= 1;
        kb[31] |= 1;
        if (i == 0) {
            db = Scalar(1);
            kb = Scalar(2);
            eb = {};
        }
        if (i == 1)
            eb = EncodeNumber(q::Value(q::Order()));
        if (i == 2)
            eb.fill(0xFF);
        CompareSignature(db, kb, eb, group, n, ctx);
        ++cases;
    }
    return cases;
}
} // namespace

int main()
{
    try {
        Group group(EC_GROUP_new_by_curve_name(NID_sm2), EC_GROUP_free);
        BnCtx ctx(BN_CTX_new(), BN_CTX_free);
        auto n = Decode(EncodeNumber(q::Value(q::Order())).data());
        const size_t cases = CheckDeterministicSignatures(group.get(), n.get(), ctx.get());
        // Force each standard retry reason with d=1,k=2 and an independently derived x.
        const auto p = q::Prime();
        const auto point = q::Affine(q::MultiplyPoint(q::Generator(p), q::Number{{2}}, p), p);
        auto x = Decode(EncodeNumber(point.x).data());
        auto e = Number();
        auto k = Decode(Scalar(2).data());
        for (unsigned reason = 0; reason < 3; ++reason) {
            BN_zero(e.get());
            if (reason == 1)
                BN_mod_sub(e.get(), n.get(), k.get(), n.get(), ctx.get());
            if (reason == 2)
                BN_copy(e.get(), k.get());
            BN_mod_sub(e.get(), e.get(), x.get(), n.get(), ctx.get());
            core::Signature signature{};
            Check(
                core::SignAttempt(q::One(), Convert(Encode(e.get())), q::Number{{2}}, signature) == core::RETRY,
                "standard retry reason");
        }
        core::Signature invalid{};
        Check(core::SignAttempt(q::Number{}, q::Number{}, q::One(), invalid) == 1, "zero private key");
        uint32_t borrow;
        const auto last = q::Difference(q::Value(q::Order()), q::One(), borrow);
        Check(core::SignAttempt(last, q::Number{}, q::One(), invalid) == 1, "n-1 signing key");
        std::cout << "SIGN_CORE " << cases
                  << " independent deterministic SM2 signatures; three forced retry branches PASS\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
