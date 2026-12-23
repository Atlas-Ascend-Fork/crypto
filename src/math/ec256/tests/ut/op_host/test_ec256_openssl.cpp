/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "ec256_internal.h"
#include "algorithms/signature/sm2/sm2_curve.h"
#include <openssl/bn.h>
#include <openssl/crypto.h>
#include <openssl/ec.h>
#include <openssl/obj_mac.h>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
namespace e = cann_crypto::math::ec256;
namespace u = cann_crypto::math::uint256;
namespace sm2 = cann_crypto::sm2;
using e::AffinePoint;
using e::JacobianPoint;
using e::Status;
using u::Uint256;
using Bn = std::unique_ptr<BIGNUM, decltype(&BN_free)>;
using Point = std::unique_ptr<EC_POINT, decltype(&EC_POINT_free)>;
size_t comparisons = 0;
size_t scalarCases = 0;
void Require(bool condition, const char* label)
{
    if (!condition) {
        throw std::runtime_error(label);
    }
}
struct Oracle {
    std::unique_ptr<EC_GROUP, decltype(&EC_GROUP_free)> group{EC_GROUP_new_by_curve_name(NID_sm2), EC_GROUP_free};
    std::unique_ptr<BN_CTX, decltype(&BN_CTX_free)> ctx{BN_CTX_new(), BN_CTX_free};
    Oracle() { Require(group && ctx, "OpenSSL SM2 unavailable or allocation failure"); }
    Point NewPoint() const
    {
        Point result(EC_POINT_new(group.get()), EC_POINT_free);
        Require(result != nullptr, "EC_POINT_new");
        return result;
    }
};
Bn NewBn()
{
    Bn result(BN_new(), BN_free);
    Require(result != nullptr, "BN_new");
    return result;
}
Bn Decode(const Uint256& value)
{
    const auto bytes = u::ToBigEndian(value);
    Bn result(BN_bin2bn(bytes.data(), 32, nullptr), BN_free);
    Require(result != nullptr, "BN_bin2bn");
    return result;
}
Uint256 Encode(const BIGNUM* value)
{
    u::Bytes32 bytes{};
    Require(BN_bn2binpad(value, bytes.data(), 32) == 32, "BN_bn2binpad");
    return u::FromBigEndian(bytes);
}
AffinePoint FromOracle(const Oracle& oracle, const EC_POINT* point)
{
    const int infinity = EC_POINT_is_at_infinity(oracle.group.get(), point);
    Require(infinity >= 0, "EC_POINT_is_at_infinity");
    if (infinity == 1) {
        return {};
    }
    auto x = NewBn();
    auto y = NewBn();
    Require(
        EC_POINT_get_affine_coordinates(oracle.group.get(), point, x.get(), y.get(), oracle.ctx.get()) == 1,
        "EC_POINT_get_affine_coordinates");
    return {Encode(x.get()), Encode(y.get()), false};
}
void Compare(const Oracle& oracle, const AffinePoint& actual, const EC_POINT* expected)
{
    const auto point = FromOracle(oracle, expected);
    Require(
        actual.infinity == point.infinity && actual.x == point.x && actual.y == point.y, "affine differs from OpenSSL");
    Require(e::IsOnCurve(sm2::CURVE, actual), "affine result not on curve");
    ++comparisons;
}
void Compare(const Oracle& oracle, const JacobianPoint& actual, const EC_POINT* expected)
{
    Require(e::IsOnCurve(sm2::CURVE, actual), "Jacobian result not on curve");
    AffinePoint converted{};
    Require(e::ToAffine(sm2::CURVE, actual, converted) == Status::Success, "ToAffine");
    Compare(oracle, converted, expected);
}
JacobianPoint Scale(const AffinePoint& point, const Uint256& z)
{
    if (point.infinity) {
        return {};
    }
    Uint256 z2{}, z3{}, x{}, y{};
    Require(u::SquareMod(z, sm2::FIELD_PRIME, z2) == u::Status::Success, "scale square");
    Require(u::MultiplyMod(z, z2, sm2::FIELD_PRIME, z3) == u::Status::Success, "scale cube");
    Require(u::MultiplyMod(point.x, z2, sm2::FIELD_PRIME, x) == u::Status::Success, "scale x");
    Require(u::MultiplyMod(point.y, z3, sm2::FIELD_PRIME, y) == u::Status::Success, "scale y");
    return {x, y, z};
}
Uint256 Random(std::mt19937& generator)
{
    Uint256 result{};
    for (auto& limb : result) {
        limb = static_cast<uint32_t>(generator());
    }
    return result;
}
Point OracleMultiply(const Oracle& oracle, const EC_POINT* point, const Uint256& scalar)
{
    auto result = oracle.NewPoint();
    auto k = Decode(scalar);
    Require(
        EC_POINT_mul(oracle.group.get(), result.get(), nullptr, point, k.get(), oracle.ctx.get()) == 1, "EC_POINT_mul");
    return result;
}
void ScalarCase(const Oracle& oracle, const EC_POINT* point, const Uint256& scalar, const Uint256& z)
{
    const auto input = FromOracle(oracle, point);
    const auto expected = OracleMultiply(oracle, point, scalar);
    AffinePoint actual{};
    Require(e::ScalarMultiply(sm2::CURVE, input, scalar, actual) == Status::Success, "affine scalar multiply");
    Compare(oracle, actual, expected.get());
    JacobianPoint jacobian{};
    Require(
        e::ScalarMultiply(sm2::CURVE, Scale(input, z), scalar, jacobian) == Status::Success,
        "Jacobian scalar multiply");
    Compare(oracle, jacobian, expected.get());
    ++scalarCases;
}
void PointCase(const Oracle& oracle, const EC_POINT* p, const EC_POINT* q, const Uint256& z1, const Uint256& z2)
{
    const auto a = FromOracle(oracle, p);
    const auto b = FromOracle(oracle, q);
    const auto ja = Scale(a, z1);
    const auto jb = Scale(b, z2);
    Compare(oracle, ja, p);
    Compare(oracle, jb, q);
    auto expected = oracle.NewPoint();
    AffinePoint result{};
    JacobianPoint jacobian{};
    Require(EC_POINT_add(oracle.group.get(), expected.get(), p, q, oracle.ctx.get()) == 1, "EC_POINT_add");
    Require(e::Add(sm2::CURVE, a, b, result) == Status::Success, "affine add");
    Compare(oracle, result, expected.get());
    Require(e::Add(sm2::CURVE, ja, jb, jacobian) == Status::Success, "Jacobian add");
    Compare(oracle, jacobian, expected.get());
    Require(EC_POINT_dbl(oracle.group.get(), expected.get(), p, oracle.ctx.get()) == 1, "EC_POINT_dbl");
    Require(e::Double(sm2::CURVE, a, result) == Status::Success, "affine double");
    Compare(oracle, result, expected.get());
    Require(e::Double(sm2::CURVE, ja, jacobian) == Status::Success, "Jacobian double");
    Compare(oracle, jacobian, expected.get());
    Require(
        EC_POINT_copy(expected.get(), p) == 1 &&
            EC_POINT_invert(oracle.group.get(), expected.get(), oracle.ctx.get()) == 1,
        "EC_POINT_invert");
    Require(e::Negate(sm2::CURVE, a, result) == Status::Success, "affine negate");
    Compare(oracle, result, expected.get());
    Require(e::Negate(sm2::CURVE, ja, jacobian) == Status::Success, "Jacobian negate");
    Compare(oracle, jacobian, expected.get());
}
void Parameters(const Oracle& oracle)
{
    auto p = NewBn();
    auto a = NewBn();
    auto b = NewBn();
    auto n = NewBn();
    Require(EC_GROUP_get_curve(oracle.group.get(), p.get(), a.get(), b.get(), oracle.ctx.get()) == 1, "get curve");
    Require(EC_GROUP_get_order(oracle.group.get(), n.get(), oracle.ctx.get()) == 1, "get order");
    Require(
        Encode(p.get()) == sm2::FIELD_PRIME && Encode(a.get()) == sm2::CURVE_A && Encode(b.get()) == sm2::CURVE_B &&
            Encode(n.get()) == sm2::GROUP_ORDER,
        "SM2 parameters");
    Compare(oracle, sm2::GENERATOR, EC_GROUP_get0_generator(oracle.group.get()));
}
void EdgeCases(const Oracle& oracle, const EC_POINT* generator)
{
    auto infinity = oracle.NewPoint();
    Require(EC_POINT_set_to_infinity(oracle.group.get(), infinity.get()) == 1, "set infinity");
    auto negative = oracle.NewPoint();
    Require(
        EC_POINT_copy(negative.get(), generator) == 1 &&
            EC_POINT_invert(oracle.group.get(), negative.get(), oracle.ctx.get()) == 1,
        "negative generator");
    PointCase(oracle, generator, generator, Uint256{2}, Uint256{7});
    PointCase(oracle, generator, negative.get(), Uint256{2}, Uint256{7});
    PointCase(oracle, infinity.get(), generator, Uint256{2}, Uint256{7});
    PointCase(oracle, generator, infinity.get(), Uint256{2}, Uint256{7});
    PointCase(oracle, infinity.get(), infinity.get(), Uint256{2}, Uint256{7});
    Uint256 below{}, above{}, maximum{};
    u::Subtract(sm2::GROUP_ORDER, Uint256{1}, below);
    u::Add(sm2::GROUP_ORDER, Uint256{1}, above);
    maximum.fill(UINT32_MAX);
    const std::vector<Uint256> edges{Uint256{},        Uint256{1}, Uint256{2},       Uint256{3}, below,
                                     sm2::GROUP_ORDER, above,      sm2::FIELD_PRIME, maximum};
    for (const auto& scalar : edges) {
        ScalarCase(oracle, generator, scalar, Uint256{7});
    }
    for (size_t bit :
         {size_t{31}, size_t{32}, size_t{63}, size_t{64}, size_t{127}, size_t{128}, size_t{191}, size_t{192},
          size_t{255}}) {
        Uint256 scalar{};
        scalar[bit / 32] = uint32_t{1} << (bit % 32);
        ScalarCase(oracle, generator, scalar, Uint256{2});
    }
    ScalarCase(oracle, infinity.get(), maximum, Uint256{2});
}
void RandomizedCases(const Oracle& oracle, const EC_POINT* generator, std::mt19937& rng)
{
    for (size_t i = 0; i < 12; ++i) {
        const auto k1 = Random(rng);
        const auto k2 = Random(rng);
        const auto p = OracleMultiply(oracle, generator, k1);
        const auto q = OracleMultiply(oracle, generator, k2);
        // Non-unit, nonzero scales: check formulas on distinct projective representatives.
        Uint256 z1{}, z2{};
        Require(u::Reduce(Random(rng), sm2::FIELD_PRIME, z1) == u::Status::Success, "scale reduce 1");
        Require(u::Reduce(Random(rng), sm2::FIELD_PRIME, z2) == u::Status::Success, "scale reduce 2");
        if (u::IsZero(z1)) {
            z1 = Uint256{1};
        }
        if (u::IsZero(z2)) {
            z2 = Uint256{1};
        }
        PointCase(oracle, p.get(), q.get(), z1, z2);
        ScalarCase(oracle, p.get(), Random(rng), z1);
    }
}
} // namespace
int main()
{
    try {
        constexpr uint32_t seed = 0x534d3203U;
        std::mt19937 rng(seed);
        Oracle oracle;
        Parameters(oracle);
        const auto* generator = EC_GROUP_get0_generator(oracle.group.get());
        EdgeCases(oracle, generator);
        RandomizedCases(oracle, generator, rng);
        std::cout << "ec256 OpenSSL point comparisons=" << comparisons << " scalar cases=" << scalarCases
                  << " seed=" << seed << '\n'
                  << OpenSSL_version(OPENSSL_VERSION) << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL comparison=" << comparisons << " scalar cases=" << scalarCases << ": " << error.what()
                  << '\n';
        return 1;
    }
}
