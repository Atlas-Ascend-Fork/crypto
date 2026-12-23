/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "../../../op_host/sm2_g8_table.h"
#include <openssl/bn.h>
#include <openssl/ec.h>
#include <openssl/obj_mac.h>
#include <array>
#include <iostream>
#include <memory>
#include <stdexcept>

namespace {
using Bn = std::unique_ptr<BIGNUM, decltype(&BN_free)>;
using BnCtx = std::unique_ptr<BN_CTX, decltype(&BN_CTX_free)>;
using Group = std::unique_ptr<EC_GROUP, decltype(&EC_GROUP_free)>;
using Point = std::unique_ptr<EC_POINT, decltype(&EC_POINT_free)>;

void Check(bool condition, const char* message)
{
    if (!condition) {
        throw std::runtime_error(message);
    }
}

std::array<uint8_t, 32> Encode(const BIGNUM* number)
{
    std::array<uint8_t, 32> bytes{};
    Check(
        BN_bn2binpad(number, bytes.data(), static_cast<int>(bytes.size())) == static_cast<int>(bytes.size()),
        "table coordinate encoding");
    return bytes;
}
} // namespace

int main()
{
    namespace g8 = cann_crypto::sm2::g8;
    Group group(EC_GROUP_new_by_curve_name(NID_sm2), EC_GROUP_free);
    BnCtx ctx(BN_CTX_new(), BN_CTX_free);
    Point point(EC_POINT_new(group.get()), EC_POINT_free);
    Bn scalar(BN_new(), BN_free);
    Bn x(BN_new(), BN_free);
    Bn y(BN_new(), BN_free);
    Check(group && ctx && point && scalar && x && y, "table oracle allocations");
    for (unsigned window = 0; window < 32; ++window)
        for (unsigned digit = 1; digit < 256; ++digit) {
            Check(
                BN_set_word(scalar.get(), digit) == 1 && BN_lshift(scalar.get(), scalar.get(), 8 * window) == 1 &&
                    EC_POINT_mul(group.get(), point.get(), scalar.get(), nullptr, nullptr, ctx.get()) == 1 &&
                    EC_POINT_get_affine_coordinates(group.get(), point.get(), x.get(), y.get(), ctx.get()) == 1,
                "table point");
            const auto xb = Encode(x.get()), yb = Encode(y.get());
            const size_t offset = (window * 255 + digit - 1) * 16;
            for (unsigned word = 0; word < 8; ++word) {
                uint32_t expectedX = 0, expectedY = 0;
                for (unsigned byte = 0; byte < 4; ++byte) {
                    expectedX |= uint32_t(xb[31 - 4 * word - byte]) << (byte * 8);
                    expectedY |= uint32_t(yb[31 - 4 * word - byte]) << (byte * 8);
                }
                Check(
                    g8::G_TABLE[offset + word] == expectedX && g8::G_TABLE[offset + 8 + word] == expectedY,
                    "table word");
            }
        }
    std::cout << "All 8160 chunked G8 table points independently verified by OpenSSL\n";
}
