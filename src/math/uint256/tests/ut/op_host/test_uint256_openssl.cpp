/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "uint256_internal.h"
#include "algorithms/signature/sm2/sm2_parameters.h"
#include <openssl/bn.h>
#include <openssl/crypto.h>
#include <openssl/ec.h>
#include <openssl/obj_mac.h>
#include <array>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using namespace cann_crypto::math::uint256;
using cann_crypto::sm2::FIELD_PRIME;
using cann_crypto::sm2::GROUP_ORDER;
using Bn = std::unique_ptr<BIGNUM, decltype(&BN_free)>;
size_t cases = 0;
size_t inverseCases = 0;

void Require(bool condition, const char* label)
{
    if (!condition) {
        throw std::runtime_error(label);
    }
}

Bn NewBn()
{
    Bn value(BN_new(), BN_free);
    Require(value != nullptr, "BN_new");
    return value;
}

template <size_t N>
Bn Decode(const std::array<uint8_t, N>& bytes)
{
    Bn value(BN_bin2bn(bytes.data(), static_cast<int>(N), nullptr), BN_free);
    Require(value != nullptr, "BN_bin2bn");
    return value;
}

template <size_t N>
void Equal(const std::array<uint8_t, N>& bytes, const BIGNUM* expected, const char* label)
{
    std::array<uint8_t, N> encoded{};
    Require(!BN_is_negative(expected), "unexpected negative oracle");
    Require(BN_bn2binpad(expected, encoded.data(), static_cast<int>(N)) == static_cast<int>(N), "BN_bn2binpad");
    Require(bytes == encoded, label);
}

Uint256 Random(std::mt19937& generator)
{
    Uint256 result{};
    for (auto& limb : result) {
        limb = static_cast<uint32_t>(generator());
    }
    return result;
}

void CheckInverse(
    const Uint256& a, const Uint256& modulus, const BIGNUM* ba, const BIGNUM* bm, BIGNUM* result, BN_CTX* context)
{
    ++inverseCases;
    const Uint256 marker{99};
    auto actual = marker;
    const Status status = InverseMod(a, modulus, actual);
    if (!BN_is_odd(bm) || BN_is_one(bm)) {
        Require(status == Status::InvalidModulus && actual == marker, "inverse invalid modulus");
    } else {
        Require(BN_gcd(result, ba, bm, context) == 1, "BN_gcd");
        if (!BN_is_one(result)) {
            Require(status == Status::NotInvertible && actual == marker, "inverse no solution");
        } else {
            Require(BN_mod_inverse(result, ba, bm, context) != nullptr, "BN_mod_inverse");
            Require(status == Status::Success, "inverse status");
            Equal(ToBigEndian(actual), result, "inverse value");
            Uint256 identity{};
            Require(
                MultiplyMod(a, actual, modulus, identity) == Status::Success && identity == Uint256{1},
                "inverse identity");
        }
    }
}

void CheckCase(
    const Uint256& a, const Uint256& b, const Uint256& modulus, const Uint512& wide, bool inverse, BN_CTX* context)
{
    auto ba = Decode(ToBigEndian(a));
    auto bb = Decode(ToBigEndian(b));
    auto bm = Decode(ToBigEndian(modulus));
    auto bw = Decode(ToBigEndian(wide));
    auto result = NewBn();
    auto radix = NewBn();
    Require(BN_set_bit(radix.get(), 256) == 1, "radix");
    const int compare = BN_cmp(ba.get(), bb.get());
    Require(Compare(a, b) == (compare < 0 ? -1 : compare > 0 ? 1 : 0), "compare");
    Uint256 actual{};
    Require(BN_add(result.get(), ba.get(), bb.get()) == 1, "BN_add");
    Require(Add(a, b, actual) == static_cast<uint32_t>(BN_is_bit_set(result.get(), 256)), "add carry");
    Require(BN_nnmod(result.get(), result.get(), radix.get(), context) == 1, "add truncation");
    Equal(ToBigEndian(actual), result.get(), "add low bits");
    Require(BN_sub(result.get(), ba.get(), bb.get()) == 1, "BN_sub");
    Require(Subtract(a, b, actual) == static_cast<uint32_t>(BN_is_negative(result.get())), "subtract borrow");
    Require(BN_nnmod(result.get(), result.get(), radix.get(), context) == 1, "subtract truncation");
    Equal(ToBigEndian(actual), result.get(), "subtract low bits");
    Require(BN_mul(result.get(), ba.get(), bb.get(), context) == 1, "BN_mul");
    Equal(ToBigEndian(Multiply(a, b)), result.get(), "512-bit product");

    Require(BN_nnmod(result.get(), ba.get(), bm.get(), context) == 1, "BN_nnmod");
    Require(Reduce(a, modulus, actual) == Status::Success, "reduce status");
    Equal(ToBigEndian(actual), result.get(), "256-bit reduce");
    Require(BN_nnmod(result.get(), bw.get(), bm.get(), context) == 1, "wide BN_nnmod");
    Require(Reduce(wide, modulus, actual) == Status::Success, "wide reduce status");
    Equal(ToBigEndian(actual), result.get(), "512-bit reduce");
    Require(BN_mod_add(result.get(), ba.get(), bb.get(), bm.get(), context) == 1, "BN_mod_add");
    Require(AddMod(a, b, modulus, actual) == Status::Success, "add mod status");
    Equal(ToBigEndian(actual), result.get(), "add mod");
    Require(BN_mod_sub(result.get(), ba.get(), bb.get(), bm.get(), context) == 1, "BN_mod_sub");
    Require(SubtractMod(a, b, modulus, actual) == Status::Success, "subtract mod status");
    Equal(ToBigEndian(actual), result.get(), "subtract mod");
    Require(BN_mod_mul(result.get(), ba.get(), bb.get(), bm.get(), context) == 1, "BN_mod_mul");
    Require(MultiplyMod(a, b, modulus, actual) == Status::Success, "multiply mod status");
    Equal(ToBigEndian(actual), result.get(), "multiply mod");
    Require(BN_mod_sqr(result.get(), ba.get(), bm.get(), context) == 1, "BN_mod_sqr");
    Require(SquareMod(a, modulus, actual) == Status::Success, "square mod status");
    Equal(ToBigEndian(actual), result.get(), "square mod");
    if (inverse) {
        CheckInverse(a, modulus, ba.get(), bm.get(), result.get(), context);
    }
    ++cases;
}

void CheckParameters(BN_CTX* context)
{
    std::unique_ptr<EC_GROUP, decltype(&EC_GROUP_free)> group(EC_GROUP_new_by_curve_name(NID_sm2), EC_GROUP_free);
    Require(group != nullptr, "OpenSSL SM2 curve unavailable");
    auto p = NewBn();
    auto n = NewBn();
    Require(EC_GROUP_get_curve(group.get(), p.get(), nullptr, nullptr, context) == 1, "SM2 field parameter");
    Require(EC_GROUP_get_order(group.get(), n.get(), context) == 1, "SM2 order parameter");
    Equal(ToBigEndian(FIELD_PRIME), p.get(), "SM2 p differs from OpenSSL curve");
    Equal(ToBigEndian(GROUP_ORDER), n.get(), "SM2 n differs from OpenSSL curve");
}

void CheckSm2Modulus(
    const Uint256& modulus, const Uint256& maximum, const Uint512& wideMaximum, std::mt19937& generator,
    BN_CTX* context)
{
    Uint256 below{}, above{};
    Subtract(modulus, Uint256{1}, below);
    Add(modulus, Uint256{1}, above);
    const std::vector<Uint256> edges{Uint256{}, Uint256{1}, Uint256{2}, below, modulus, above, maximum};
    for (const auto& a : edges) {
        for (const auto& b : edges) {
            CheckCase(a, b, modulus, wideMaximum, true, context);
        }
    }
    for (size_t bit = 0; bit < 256; ++bit) {
        Uint256 power{};
        power[bit / 32] = uint32_t{1} << (bit % 32);
        CheckCase(power, maximum, modulus, Multiply(power, maximum), bit % 8 == 0, context);
    }
    for (size_t i = 0; i < 1024; ++i) {
        const auto a = Random(generator);
        const auto b = Random(generator);
        Uint512 wide{};
        for (auto& limb : wide) {
            limb = static_cast<uint32_t>(generator());
        }
        CheckCase(a, b, modulus, wide, i % 8 == 0, context);
    }
}

void CheckGenericModuli(const Uint256& maximum, const Uint512& wideMaximum, std::mt19937& generator, BN_CTX* context)
{
    // Generic modulus coverage: tiny, even, composite, power of two and full width.
    for (const auto& modulus : {Uint256{1}, Uint256{2}, Uint256{3}, Uint256{15}, Uint256{65536}, maximum}) {
        CheckCase(maximum, Uint256{2}, modulus, wideMaximum, true, context);
        CheckCase(Uint256{3}, maximum, modulus, wideMaximum, true, context);
    }
    for (size_t i = 0; i < 256; ++i) {
        const auto a = Random(generator);
        const auto b = Random(generator);
        auto modulus = Random(generator);
        // Exercise different widths, parity and leading zeros, not just near-2^256 moduli.
        for (size_t limb = 1 + i % 8; limb < modulus.size(); ++limb) {
            modulus[limb] = 0;
        }
        if (IsZero(modulus)) {
            modulus[0] = 1;
        }
        CheckCase(a, b, modulus, wideMaximum, true, context);
    }
}
} // namespace

int main()
{
    try {
        constexpr uint32_t seed = 0x534d3202U;
        std::mt19937 generator(seed);
        std::unique_ptr<BN_CTX, decltype(&BN_CTX_free)> context(BN_CTX_new(), BN_CTX_free);
        Require(context != nullptr, "BN_CTX_new");
        CheckParameters(context.get());
        Uint256 maximum{};
        maximum.fill(UINT32_MAX);
        Uint512 wideMaximum{};
        wideMaximum.fill(UINT32_MAX);
        for (const auto& modulus : {FIELD_PRIME, GROUP_ORDER}) {
            CheckSm2Modulus(modulus, maximum, wideMaximum, generator, context.get());
        }
        CheckGenericModuli(maximum, wideMaximum, generator, context.get());
        std::cout << "uint256 OpenSSL differential cases=" << cases << " inverse cases=" << inverseCases
                  << " seed=" << seed << '\n'
                  << OpenSSL_version(OPENSSL_VERSION) << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL case=" << cases << ": " << error.what() << '\n';
        return 1;
    }
}
