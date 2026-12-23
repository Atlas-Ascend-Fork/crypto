/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef CANN_CRYPTO_NPU_FIXTURE_HELPERS_H
#define CANN_CRYPTO_NPU_FIXTURE_HELPERS_H
#include "sm2_npu_internal.h"
#include "vectors/message_fixtures.h"
#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>
namespace npu_test {
inline std::vector<uint8_t> HexBytes(const char* text)
{
    const std::string input(text);
    if (input.size() % 2)
        throw std::runtime_error("fixture hex length");
    auto nibble = [](char c) -> uint8_t {
        if (c >= '0' && c <= '9')
            return uint8_t(c - '0');
        if (c >= 'a' && c <= 'f')
            return uint8_t(c - 'a' + 10);
        throw std::runtime_error("fixture hex digit");
    };
    std::vector<uint8_t> output(input.size() / 2);
    for (size_t i = 0; i < output.size(); ++i)
        output[i] = uint8_t((nibble(input[i * 2]) << 4) | nibble(input[i * 2 + 1]));
    return output;
}
template <size_t N>
inline std::array<uint8_t, N> FixedHex(const char* text)
{
    const auto bytes = HexBytes(text);
    if (bytes.size() != N)
        throw std::runtime_error("fixed fixture length");
    std::array<uint8_t, N> output{};
    std::copy(bytes.begin(), bytes.end(), output.begin());
    return output;
}
struct Fixture {
    std::vector<uint8_t> id, message;
    cann_crypto::sm2::PublicKeyBytes key{};
    cann_crypto::sm2::SignatureBytes signature{};
    cann_crypto::sm2::Digest za{}, digest{};
    bool valid;
};
inline std::vector<Fixture> LoadFixtures()
{
    std::vector<Fixture> fixtures;
    for (const auto& f : MESSAGE_FIXTURES)
        fixtures.push_back(
            {HexBytes(f.id), HexBytes(f.message), FixedHex<64>(f.key), FixedHex<64>(f.signature), FixedHex<32>(f.za),
             FixedHex<32>(f.digest), f.valid});
    return fixtures;
}
} // namespace npu_test
#endif
