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
#include "../../../op_kernel/sm2_secret_point.h"
#include <openssl/bn.h>
#include <openssl/ec.h>
#include <openssl/obj_mac.h>
#include <array>
#include <memory>
#include <random>
#include <iostream>
#include <stdexcept>
namespace q = cann_crypto::math::sm2_secret;
using BN = std::unique_ptr<BIGNUM, decltype(&BN_free)>;
void Check(bool ok, const char* text)
{
    if (!ok)
        throw std::runtime_error(text);
}
BN Bn(const q::Number& x)
{
    std::array<uint8_t, 32> bytes{};
    for (unsigned i = 0; i < 32; ++i)
        bytes[i] = q::Byte(x, i);
    return BN(BN_bin2bn(bytes.data(), 32, nullptr), BN_free);
}
q::Number Value(const BIGNUM* x)
{
    std::array<uint8_t, 32> bytes{};
    Check(BN_bn2binpad(x, bytes.data(), 32) == 32, "BN encode");
    q::Number out{};
    for (unsigned i = 0; i < 32; ++i)
        out[(31 - i) / 4] |= uint32_t(bytes[i]) << (8 * ((31 - i) % 4));
    return out;
}
namespace {
void CheckArithmetic(q::Modulus m, std::mt19937_64& generator, BN_CTX* ctx, BIGNUM* expected, size_t& arithmetic)
{
    auto modulus = Bn(q::Value(m));
    for (unsigned i = 0; i < 4096; ++i) {
        q::Number rawA{}, rawB{};
        for (unsigned j = 0; j < 8; ++j) {
            rawA[j] = uint32_t(generator());
            rawB[j] = uint32_t(generator());
        }
        if (i == 0) {
            rawA = {};
            rawB = {};
        }
        if (i == 1) {
            uint32_t borrow;
            rawA = q::Difference(q::Value(m), q::One(), borrow);
            rawB = rawA;
        }
        auto a = Bn(rawA), b = Bn(rawB);
        BN_nnmod(a.get(), a.get(), modulus.get(), ctx);
        BN_nnmod(b.get(), b.get(), modulus.get(), ctx);
        const auto ma = q::Encode(rawA, m), mb = q::Encode(rawB, m);
        Check(q::EqualBit(q::Decode(ma, m), Value(a.get())) == 1, "Montgomery round trip");
        BN_mod_mul(expected, a.get(), b.get(), modulus.get(), ctx);
        Check(q::EqualBit(q::Decode(q::Multiply(ma, mb, m), m), Value(expected)) == 1, "Montgomery multiply");
        BN_mod_add(expected, a.get(), b.get(), modulus.get(), ctx);
        Check(q::EqualBit(q::Decode(q::Add(ma, mb, m), m), Value(expected)) == 1, "canonical add");
        BN_mod_sub(expected, a.get(), b.get(), modulus.get(), ctx);
        Check(q::EqualBit(q::Decode(q::Subtract(ma, mb, m), m), Value(expected)) == 1, "canonical subtract");
        if (i < 32 && !BN_is_zero(a.get())) {
            BN inverse(BN_mod_inverse(nullptr, a.get(), modulus.get(), ctx), BN_free);
            Check(
                inverse && q::EqualBit(q::Decode(q::Inverse(ma, m), m), Value(inverse.get())) == 1,
                "fixed exponent inverse");
        }
        ++arithmetic;
    }
}

void CheckScalars(q::Modulus p, std::mt19937_64& generator, BN_CTX* ctx)
{
    std::unique_ptr<EC_GROUP, decltype(&EC_GROUP_free)> group(EC_GROUP_new_by_curve_name(NID_sm2), EC_GROUP_free);
    std::unique_ptr<EC_POINT, decltype(&EC_POINT_free)> point(EC_POINT_new(group.get()), EC_POINT_free);
    BN x(BN_new(), BN_free), y(BN_new(), BN_free);
    for (unsigned i = 0; i < 24; ++i) {
        q::Number scalar{};
        for (auto& w : scalar.limbs)
            w = uint32_t(generator());
        if (i < 3)
            scalar = q::Number{{i}};
        if (i == 3)
            scalar = q::Value(q::Order());
        if (i == 4) {
            uint32_t borrow;
            scalar = q::Difference(q::Value(q::Order()), q::One(), borrow);
        }
        auto k = Bn(scalar);
        const auto result = q::MultiplyPoint(q::Generator(p), scalar, p);
        Check(EC_POINT_mul(group.get(), point.get(), k.get(), nullptr, nullptr, ctx) == 1, "EC multiply");
        Check(q::ZeroBit(result.z) == uint32_t(EC_POINT_is_at_infinity(group.get(), point.get())), "point infinity");
        if (!q::ZeroBit(result.z)) {
            const auto affine = q::Affine(result, p);
            Check(EC_POINT_get_affine_coordinates(group.get(), point.get(), x.get(), y.get(), ctx) == 1, "EC affine");
            Check(
                q::EqualBit(affine.x, Value(x.get())) && q::EqualBit(affine.y, Value(y.get())),
                "fixed-schedule point differential");
        }
    }
}

void CheckExceptionalAdditions(q::Modulus p)
{
    const auto g = q::Generator(p), infinity = q::Infinity(p);
    Check(q::ZeroBit(q::AddPoint(g, q::Point{g.x, q::Subtract(q::Number{}, g.y, p), g.z}, p).z), "opposite points");
    Check(q::EqualBit(q::Affine(q::AddPoint(g, infinity, p), p).x, q::GeneratorX()), "right infinity");
    Check(q::EqualBit(q::Affine(q::AddPoint(infinity, g, p), p).x, q::GeneratorX()), "left infinity");
    const auto twice = q::Affine(q::Double(g, p), p), equal = q::Affine(q::AddPoint(g, g, p), p);
    Check(q::EqualBit(twice.x, equal.x) && q::EqualBit(twice.y, equal.y), "equal points");
}
} // namespace

int main()
{
    try {
        std::mt19937_64 generator(0x534d325345435245ULL);
        std::unique_ptr<BN_CTX, decltype(&BN_CTX_free)> ctx(BN_CTX_new(), BN_CTX_free);
        BN expected(BN_new(), BN_free);
        size_t arithmetic = 0;
        for (auto m : {q::Prime(), q::Order()}) {
            CheckArithmetic(m, generator, ctx.get(), expected.get(), arithmetic);
        }
        const auto p = q::Prime();
        CheckScalars(p, generator, ctx.get());
        CheckExceptionalAdditions(p);
        std::cout << "SECRET_MATH " << arithmetic
                  << " independent BN cases, 24 EC scalar cases, exceptional additions PASS\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
