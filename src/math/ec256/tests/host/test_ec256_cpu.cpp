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
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace e = cann_crypto::math::ec256;
namespace u = cann_crypto::math::uint256;
namespace sm2 = cann_crypto::sm2;
using e::AffinePoint;
using e::JacobianPoint;
using e::Status;
using u::Uint256;
size_t checks = 0;
void Check(bool condition, const char* label)
{
    ++checks;
    if (!condition) {
        throw std::runtime_error(label);
    }
}
bool Equal(const AffinePoint& a, const AffinePoint& b) { return a.infinity == b.infinity && a.x == b.x && a.y == b.y; }
bool Equal(const JacobianPoint& a, const JacobianPoint& b) { return a.x == b.x && a.y == b.y && a.z == b.z; }
std::string Hex(const Uint256& value)
{
    constexpr char digits[] = "0123456789abcdef";
    std::string result;
    for (auto byte : u::ToBigEndian(value)) {
        result += digits[byte >> 4];
        result += digits[byte & 15];
    }
    return result;
}
JacobianPoint Scale(const AffinePoint& point, const Uint256& z)
{
    Uint256 z2{}, z3{}, x{}, y{};
    Check(u::SquareMod(z, sm2::FIELD_PRIME, z2) == u::Status::Success, "scale square");
    Check(u::MultiplyMod(z, z2, sm2::FIELD_PRIME, z3) == u::Status::Success, "scale cube");
    Check(u::MultiplyMod(point.x, z2, sm2::FIELD_PRIME, x) == u::Status::Success, "scale x");
    Check(u::MultiplyMod(point.y, z3, sm2::FIELD_PRIME, y) == u::Status::Success, "scale y");
    return {x, y, z};
}
void JacobianChecks(const AffinePoint& two, const AffinePoint& three, AffinePoint& result)
{
    const auto& c = sm2::CURVE;
    const auto& g = sm2::GENERATOR;
    const AffinePoint infinity{};
    const JacobianPoint jInfinity{};
    JacobianPoint lifted{};
    Check(e::ToJacobian(c, infinity, lifted) == Status::Success && Equal(lifted, jInfinity), "lift infinity");
    Check(e::ToAffine(c, jInfinity, result) == Status::Success && Equal(result, infinity), "normalize infinity");
    Check(e::ToJacobian(c, g, lifted) == Status::Success && lifted.z == Uint256{1}, "lift G");
    Uint256 minusOne{};
    u::Subtract(sm2::FIELD_PRIME, Uint256{1}, minusOne);
    for (const auto& z : {Uint256{2}, Uint256{7}, minusOne}) {
        auto scaled = Scale(g, z);
        Check(e::IsOnCurve(c, scaled), "scaled Jacobian on curve");
        Check(e::ToAffine(c, scaled, result) == Status::Success && Equal(result, g), "scaled normalize");
        JacobianPoint output{};
        Check(e::Add(c, scaled, lifted, output) == Status::Success, "same point different Z");
        Check(e::ToAffine(c, output, result) == Status::Success && Equal(result, two), "different Z double result");
        Check(
            e::Add(c, jInfinity, scaled, output) == Status::Success && Equal(output, scaled), "Jacobian left infinity");
        Check(
            e::Add(c, scaled, jInfinity, output) == Status::Success && Equal(output, scaled),
            "Jacobian right infinity");
        Check(e::Negate(c, scaled, output) == Status::Success, "Jacobian negation");
        Check(
            e::Add(c, scaled, output, output) == Status::Success && Equal(output, jInfinity),
            "scaled opposite right alias");
        Check(e::Double(c, scaled, scaled) == Status::Success, "Jacobian double alias");
        Check(e::ToAffine(c, scaled, result) == Status::Success && Equal(result, two), "Jacobian double answer");
        scaled = Scale(g, z);
        Check(e::ScalarMultiply(c, scaled, Uint256{3}, scaled) == Status::Success, "Jacobian scalar alias");
        Check(e::ToAffine(c, scaled, result) == Status::Success && Equal(result, three), "Jacobian scalar answer");
        scaled = Scale(g, z);
        Check(e::Add(c, scaled, scaled, scaled) == Status::Success, "Jacobian all alias");
        Check(e::ToAffine(c, scaled, result) == Status::Success && Equal(result, two), "Jacobian all alias answer");
    }
}
void Sm2Checks()
{
    const auto& c = sm2::CURVE;
    const auto& g = sm2::GENERATOR;
    const AffinePoint infinity{};
    const JacobianPoint jInfinity{};
    Check(e::IsValidCurve(c) && e::IsOnCurve(c, g), "curve and generator");
    Check(e::IsOnCurve(c, infinity) && e::IsOnCurve(c, jInfinity), "canonical infinities");
    AffinePoint two{}, three{}, result{}, negative{};
    Check(e::Double(c, g, two) == Status::Success, "double G");
    // Independent Python big-integer affine group-law answers, also checked against OpenSSL.
    Check(Hex(two.x) == "56cefd60d7c87c000d58ef57fa73ba4d9c0dfa08c08a7331495c2e1da3f2bd52", "2G x");
    Check(Hex(two.y) == "31b7e7e6cc8189f668535ce0f8eaf1bd6de84c182f6c8e716f780d3a970a23c3", "2G y");
    Check(e::Add(c, g, two, three) == Status::Success, "G + 2G");
    Check(Hex(three.x) == "a97f7cd4b3c993b4be2daa8cdb41e24ca13f6bd945302244e26918f1d0509ebf", "3G x");
    Check(Hex(three.y) == "530b5dd88c688ef5ccc5cec08a72150f7c400ee5cd045292aaacdd037458f6e6", "3G y");
    Check(e::Add(c, g, g, result) == Status::Success && Equal(result, two), "equal point addition");
    Check(e::Negate(c, g, negative) == Status::Success, "negate G");
    Check(e::Add(c, g, negative, result) == Status::Success && Equal(result, infinity), "opposite points");
    Check(e::Add(c, infinity, g, result) == Status::Success && Equal(result, g), "infinity plus G");
    Check(e::Add(c, g, infinity, result) == Status::Success && Equal(result, g), "G plus infinity");
    Check(e::Double(c, infinity, result) == Status::Success && Equal(result, infinity), "double infinity");
    Check(e::Negate(c, infinity, result) == Status::Success && Equal(result, infinity), "negate infinity");
    Check(e::ScalarMultiply(c, g, Uint256{}, result) == Status::Success && Equal(result, infinity), "zero scalar");
    Check(e::ScalarMultiply(c, g, Uint256{1}, result) == Status::Success && Equal(result, g), "one scalar");
    Check(e::ScalarMultiply(c, g, Uint256{3}, result) == Status::Success && Equal(result, three), "three scalar");
    Check(e::ScalarMultiply(c, g, sm2::GROUP_ORDER, result) == Status::Success && Equal(result, infinity), "nG");
    Uint256 below{}, above{};
    u::Subtract(sm2::GROUP_ORDER, Uint256{1}, below);
    u::Add(sm2::GROUP_ORDER, Uint256{1}, above);
    Check(e::ScalarMultiply(c, g, below, result) == Status::Success && Equal(result, negative), "(n-1)G");
    Check(e::ScalarMultiply(c, g, above, result) == Status::Success && Equal(result, g), "(n+1)G");
    AffinePoint alias = g;
    Check(e::Add(c, alias, alias, alias) == Status::Success && Equal(alias, two), "affine all alias");
    alias = two;
    Check(e::Add(c, g, alias, alias) == Status::Success && Equal(alias, three), "affine right alias");
    alias = g;
    Check(e::Double(c, alias, alias) == Status::Success && Equal(alias, two), "affine double alias");
    alias = g;
    Check(e::Negate(c, alias, alias) == Status::Success && Equal(alias, negative), "affine negate alias");
    alias = g;
    Check(e::ScalarMultiply(c, alias, Uint256{3}, alias) == Status::Success && Equal(alias, three), "scalar alias");
    Check(
        e::ScalarMultiply(c, infinity, above, result) == Status::Success && Equal(result, infinity), "scalar infinity");
    JacobianChecks(two, three, result);
}
void Errors()
{
    const auto& c = sm2::CURVE;
    const auto& g = sm2::GENERATOR;
    AffinePoint output = g;
    JacobianPoint jOutput{g.x, g.y, Uint256{1}};
    const auto marker = jOutput;
    for (const auto& bad :
         {AffinePoint{}, AffinePoint{c.p, g.y, false}, AffinePoint{g.x, Uint256{}, false},
          AffinePoint{g.x, g.y, true}}) {
        if (Equal(bad, AffinePoint{})) {
            continue;
        }
        Check(!e::IsOnCurve(c, bad), "invalid affine rejected");
        Check(e::Double(c, bad, output) == Status::InvalidPoint && Equal(output, g), "bad double preserves output");
        Check(e::Negate(c, bad, output) == Status::InvalidPoint && Equal(output, g), "bad negate preserves output");
        Check(e::Add(c, g, bad, output) == Status::InvalidPoint && Equal(output, g), "bad second add input");
        Check(e::Add(c, bad, g, output) == Status::InvalidPoint && Equal(output, g), "bad first add input");
        Check(
            e::ScalarMultiply(c, bad, Uint256{}, output) == Status::InvalidPoint && Equal(output, g),
            "zero scalar bad point");
        Check(e::ToJacobian(c, bad, jOutput) == Status::InvalidPoint && Equal(jOutput, marker), "bad lift");
    }
    for (const auto& bad :
         {JacobianPoint{Uint256{}, Uint256{}, Uint256{}}, JacobianPoint{g.x, g.y, c.p},
          JacobianPoint{g.x, Uint256{}, Uint256{1}}}) {
        Check(!e::IsOnCurve(c, bad), "invalid Jacobian rejected");
        Check(e::ToAffine(c, bad, output) == Status::InvalidPoint && Equal(output, g), "bad normalize");
        Check(e::Double(c, bad, jOutput) == Status::InvalidPoint && Equal(jOutput, marker), "bad Jacobian double");
        Check(e::Negate(c, bad, jOutput) == Status::InvalidPoint && Equal(jOutput, marker), "bad Jacobian negate");
        Check(e::Add(c, marker, bad, jOutput) == Status::InvalidPoint && Equal(jOutput, marker), "bad Jacobian add");
        Check(
            e::ScalarMultiply(c, bad, Uint256{}, jOutput) == Status::InvalidPoint && Equal(jOutput, marker),
            "bad Jacobian scalar");
    }
    for (const auto& bad :
         {e::Curve{}, e::Curve{Uint256{3}, Uint256{1}, Uint256{1}}, e::Curve{Uint256{16}, Uint256{2}, Uint256{2}},
          e::Curve{Uint256{17}, Uint256{17}, Uint256{2}}, e::Curve{Uint256{17}, Uint256{2}, Uint256{17}},
          e::Curve{Uint256{17}, Uint256{}, Uint256{}}}) {
        Check(!e::IsValidCurve(bad), "invalid curve");
        Check(e::Add(bad, g, g, output) == Status::InvalidCurve && Equal(output, g), "bad curve preserves output");
        Check(e::ToAffine(bad, marker, output) == Status::InvalidCurve && Equal(output, g), "bad curve normalize");
    }
}

// Independent tiny-prime affine oracle: ordinary integers and brute-force inverse.
int Mod(int value) { return (value % 17 + 17) % 17; }
AffinePoint TinyAdd(const e::Curve& curve, const AffinePoint& a, const AffinePoint& b)
{
    if (a.infinity) {
        return b;
    }
    if (b.infinity) {
        return a;
    }
    const int x1 = static_cast<int>(a.x[0]), y1 = static_cast<int>(a.y[0]);
    const int x2 = static_cast<int>(b.x[0]), y2 = static_cast<int>(b.y[0]);
    if (x1 == x2 && Mod(y1 + y2) == 0) {
        return {};
    }
    const int numerator = x1 == x2 ? 3 * x1 * x1 + static_cast<int>(curve.a[0]) : y2 - y1;
    const int denominator = Mod(x1 == x2 ? 2 * y1 : x2 - x1);
    int inverse = 1;
    while (Mod(denominator * inverse) != 1) {
        ++inverse;
    }
    const int slope = Mod(numerator * inverse);
    const int x = Mod(slope * slope - x1 - x2);
    const int y = Mod(slope * (x1 - x) - y1);
    return {Uint256{static_cast<uint32_t>(x)}, Uint256{static_cast<uint32_t>(y)}, false};
}
void TinyCurves()
{
    for (const auto& c :
         {e::Curve{Uint256{17}, Uint256{2}, Uint256{2}}, e::Curve{Uint256{17}, Uint256{}, Uint256{7}}}) {
        std::vector<AffinePoint> points{AffinePoint{}};
        for (uint32_t x = 0; x < 17; ++x) {
            for (uint32_t y = 0; y < 17; ++y) {
                if ((y * y) % 17 == (x * x * x + c.a[0] * x + c.b[0]) % 17) {
                    points.push_back({Uint256{x}, Uint256{y}, false});
                }
            }
        }
        for (const auto& a : points) {
            Check(e::IsOnCurve(c, a), "tiny point on curve");
            AffinePoint actual{};
            Check(
                e::Double(c, a, actual) == Status::Success && Equal(actual, TinyAdd(c, a, a)), "tiny double incl Y=0");
            for (const auto& b : points) {
                Check(
                    e::Add(c, a, b, actual) == Status::Success && Equal(actual, TinyAdd(c, a, b)),
                    "exhaustive tiny addition");
            }
            AffinePoint expected{};
            for (uint32_t k = 0; k < 8; ++k) {
                Check(
                    e::ScalarMultiply(c, a, Uint256{k}, actual) == Status::Success && Equal(actual, expected),
                    "tiny scalar");
                expected = TinyAdd(c, expected, a);
            }
        }
    }
}
} // namespace
int main()
{
    try {
        Sm2Checks();
        Errors();
        TinyCurves();
        std::cout << "ec256 CPU checks=" << checks << " failures=0\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL check=" << checks << ": " << error.what() << '\n';
        return 1;
    }
}
