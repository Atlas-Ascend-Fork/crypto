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
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>

namespace {
using namespace cann_crypto::math::uint256;
using cann_crypto::sm2::FIELD_PRIME;
using cann_crypto::sm2::GROUP_ORDER;
size_t checks = 0;
void Check(bool condition, const char* label)
{
    ++checks;
    if (!condition) {
        throw std::runtime_error(label);
    }
}

std::string Hex(const Uint256& value)
{
    constexpr char digits[] = "0123456789abcdef";
    std::string result;
    for (auto byte : ToBigEndian(value)) {
        result += digits[byte >> 4];
        result += digits[byte & 15];
    }
    return result;
}

void RawArithmetic()
{
    const Uint256 zero{}, one{1};
    Uint256 maximum{};
    maximum.fill(UINT32_MAX);
    Uint256 output{};
    Check(Add(maximum, one, output) == 1 && output == zero, "full carry chain");
    Check(Subtract(zero, one, output) == 1 && output == maximum, "full borrow chain");
    Check(Compare(one, maximum) == -1 && Compare(maximum, one) == 1 && Compare(one, one) == 0, "compare");
    Check(IsZero(zero) && !IsZero(one), "zero detection");
    Uint256 alias = maximum;
    Check(Add(alias, one, alias) == 1 && alias == zero, "add left alias");
    alias = one;
    Check(Add(maximum, alias, alias) == 1 && alias == zero, "add right alias");
    alias = one;
    Check(Subtract(zero, alias, alias) == 1 && alias == maximum, "subtract right alias");
    alias = zero;
    Check(Subtract(alias, one, alias) == 1 && alias == maximum, "subtract left alias");
    alias = maximum;
    Check(Subtract(alias, alias, alias) == 0 && alias == zero, "subtract all alias");
    alias = maximum;
    Uint256 doubled = maximum;
    doubled[0] -= 1;
    Check(Add(alias, alias, alias) == 1 && alias == doubled, "add all alias");
    const auto product = Multiply(maximum, maximum);
    Uint512 expected{};
    expected[0] = 1;
    expected[8] = UINT32_MAX - 1;
    for (size_t i = 9; i < expected.size(); ++i) {
        expected[i] = UINT32_MAX;
    }
    Check(product == expected, "max squared exact 512-bit result");
    Check(Multiply(maximum, zero) == Uint512{}, "multiply zero");
    const auto encodedProduct = ToBigEndian(product);
    Check(encodedProduct[0] == 255 && encodedProduct[31] == 254 && encodedProduct[63] == 1, "wide big endian encoding");
    Bytes32 bytes{};
    for (size_t i = 0; i < bytes.size(); ++i) {
        bytes[i] = static_cast<uint8_t>(i);
    }
    const auto decoded = FromBigEndian(bytes);
    Check(decoded[0] == 0x1c1d1e1fU && decoded[7] == 0x00010203U, "explicit byte order");
    Check(ToBigEndian(decoded) == bytes, "serialization round trip");
    // Every limb boundary gets both a carry and a borrow.
    for (size_t bit = 1; bit < 256; ++bit) {
        Uint256 power{};
        power[bit / 32] = uint32_t{1} << (bit % 32);
        Uint256 below{}, restored{};
        Check(Subtract(power, one, below) == 0, "power minus one");
        Check(Add(below, one, restored) == 0 && restored == power, "power carry round trip");
        Check(Compare(below, power) < 0, "limb comparison");
    }
}

using BinaryMod = Status (*)(const Uint256&, const Uint256&, const Uint256&, Uint256&) noexcept;

void ModulusChecks(const Uint256& modulus)
{
    const Uint256 zero{}, one{1};
    Uint256 last{}, output{};
    Subtract(modulus, one, last);
    Check(Reduce(modulus, modulus, output) == Status::Success && output == zero, "modulus reduces to zero");
    Check(AddMod(last, one, modulus, output) == Status::Success && output == zero, "modular wrap");
    Uint256 lastMinusOne{};
    Subtract(last, one, lastMinusOne);
    Check(AddMod(last, last, modulus, output) == Status::Success && output == lastMinusOne, "257-bit sum");
    Check(SubtractMod(zero, one, modulus, output) == Status::Success && output == last, "modular borrow");
    Check(MultiplyMod(last, last, modulus, output) == Status::Success && output == one, "minus one squared");
    Check(InverseMod(last, modulus, output) == Status::Success && output == last, "inverse minus one");
    Check(InverseMod(one, modulus, output) == Status::Success && output == one, "inverse one");
    const Uint256 marker{123};
    output = marker;
    Check(InverseMod(zero, modulus, output) == Status::NotInvertible && output == marker, "inverse zero");
    Check(InverseMod(modulus, modulus, output) == Status::NotInvertible && output == marker, "inverse multiple");
    for (BinaryMod operation : {AddMod, SubtractMod, MultiplyMod}) {
        Uint256 expected{};
        Check(operation(last, Uint256{7}, modulus, expected) == Status::Success, "alias baseline");
        Uint256 a = last;
        Check(operation(a, Uint256{7}, modulus, a) == Status::Success && a == expected, "left alias");
        Uint256 b{7};
        Check(operation(last, b, modulus, b) == Status::Success && b == expected, "right alias");
        Uint256 m = modulus;
        Check(operation(last, Uint256{7}, m, m) == Status::Success && m == expected, "modulus alias");
        m = modulus;
        Check(operation(m, m, m, m) == Status::Success && m == zero, "all modular inputs alias");
        output = marker;
        Check(operation(last, one, zero, output) == Status::InvalidModulus && output == marker, "zero modulus");
    }
    Uint256 alias = modulus;
    Check(Reduce(alias, alias, alias) == Status::Success && alias == zero, "reduce all alias");
    alias = modulus;
    const auto wide = Multiply(last, last);
    Check(Reduce(wide, alias, alias) == Status::Success && alias == one, "wide reduce modulus alias");
    Uint256 inverse{};
    Check(InverseMod(Uint256{2}, modulus, inverse) == Status::Success, "inverse two");
    alias = modulus;
    Check(InverseMod(Uint256{2}, alias, alias) == Status::Success && alias == inverse, "inverse modulus alias");
    alias = Uint256{2};
    Check(InverseMod(alias, modulus, alias) == Status::Success && alias == inverse, "inverse input alias");
    alias = last;
    Check(SquareMod(alias, modulus, alias) == Status::Success && alias == one, "square input alias");
}

void SmallModuli()
{
    // Independent machine-integer oracle, including even and composite moduli.
    for (uint32_t m = 1; m <= 63; ++m) {
        for (uint32_t a = 0; a <= 2 * m; ++a) {
            const uint32_t b = 2 * m + 7 - a;
            Uint256 result{};
            const Uint256 modulus{m};
            Check(
                AddMod(Uint256{a}, Uint256{b}, modulus, result) == Status::Success && result == Uint256{(a + b) % m},
                "small add");
            Check(
                SubtractMod(Uint256{a}, Uint256{b}, modulus, result) == Status::Success &&
                    result == Uint256{(a % m + m - b % m) % m},
                "small subtract");
            Check(
                MultiplyMod(Uint256{a}, Uint256{b}, modulus, result) == Status::Success &&
                    result == Uint256{(a * b) % m},
                "small multiply");
            result = Uint256{999};
            const Status status = InverseMod(Uint256{a}, modulus, result);
            if (m == 1 || m % 2 == 0) {
                Check(status == Status::InvalidModulus && result == Uint256{999}, "unsupported inverse modulus");
            } else if (std::gcd(a, m) != 1) {
                Check(status == Status::NotInvertible && result == Uint256{999}, "composite noninvertible");
            } else {
                Check(status == Status::Success && result[0] < m && (result[0] * a) % m == 1, "small inverse");
                for (size_t i = 1; i < result.size(); ++i) {
                    Check(result[i] == 0, "small inverse high limbs");
                }
            }
        }
    }
    const Uint256 marker{123};
    Uint256 output = marker;
    Check(Reduce(Uint256{3}, Uint256{}, output) == Status::InvalidModulus && output == marker, "bad reduce");
    Check(Reduce(Uint512{3}, Uint256{}, output) == Status::InvalidModulus && output == marker, "bad wide reduce");
    Check(SquareMod(Uint256{3}, Uint256{}, output) == Status::InvalidModulus && output == marker, "bad square");
    Check(InverseMod(Uint256{3}, Uint256{}, output) == Status::InvalidModulus && output == marker, "bad inverse");
}
} // namespace

int main()
{
    try {
        Check(Hex(FIELD_PRIME) == "fffffffeffffffffffffffffffffffffffffffff00000000ffffffffffffffff", "SM2 p");
        Check(Hex(GROUP_ORDER) == "fffffffeffffffffffffffffffffffff7203df6b21c6052b53bbf40939d54123", "SM2 n");
        RawArithmetic();
        ModulusChecks(FIELD_PRIME);
        ModulusChecks(GROUP_ORDER);
        SmallModuli();
        std::cout << "uint256 CPU checks=" << checks << " failures=0\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL check=" << checks << ": " << error.what() << '\n';
        return 1;
    }
}
