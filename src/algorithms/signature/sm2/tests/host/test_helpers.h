/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef CANN_CRYPTO_SM2_TEST_HELPERS_H
#define CANN_CRYPTO_SM2_TEST_HELPERS_H
#include "sm2_internal.h"
#include "../vectors/verify_vectors.h"
#include <algorithm>
#include <stdexcept>
#include <string>

namespace sm2_test {
namespace sm2 = cann_crypto::sm2;
namespace u = cann_crypto::math::uint256;
inline sm2::Digest Hex(const char* text)
{
    const std::string input(text);
    if (input.size() != 64) {
        throw std::runtime_error("invalid test hex length");
    }
    auto nibble = [](char c) -> uint8_t {
        if (c >= '0' && c <= '9') {
            return static_cast<uint8_t>(c - '0');
        }
        if (c >= 'a' && c <= 'f') {
            return static_cast<uint8_t>(c - 'a' + 10);
        }
        throw std::runtime_error("invalid test hex digit");
    };
    sm2::Digest result{};
    for (size_t i = 0; i < result.size(); ++i) {
        result[i] = static_cast<uint8_t>((nibble(input[2 * i]) << 4) | nibble(input[2 * i + 1]));
    }
    return result;
}
inline sm2::PublicKey Public(const VerifyVector& v)
{
    return {u::FromBigEndian(Hex(v.x)), u::FromBigEndian(Hex(v.y)), false};
}
inline sm2::Signature Signature(const VerifyVector& v)
{
    return {u::FromBigEndian(Hex(v.r)), u::FromBigEndian(Hex(v.s))};
}
inline std::array<uint8_t, 64> Pack(const u::Uint256& a, const u::Uint256& b)
{
    std::array<uint8_t, 64> result{};
    const auto first = u::ToBigEndian(a), second = u::ToBigEndian(b);
    std::copy(first.begin(), first.end(), result.begin());
    std::copy(second.begin(), second.end(), result.begin() + 32);
    return result;
}
} // namespace sm2_test
#endif
