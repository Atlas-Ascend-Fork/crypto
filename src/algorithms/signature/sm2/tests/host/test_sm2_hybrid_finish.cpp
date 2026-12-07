/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "../../sm2_hybrid_internal.h"
#include <openssl/bn.h>
#include <algorithm>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
namespace {
namespace sm = cann_crypto::sm2;
namespace u = cann_crypto::math::uint256;
using Bn = std::unique_ptr<BIGNUM, decltype(&BN_free)>;
void Check(bool ok, const char* why)
{
    if (!ok)
        throw std::runtime_error(why);
}
Bn Decode(const sm::Digest& bytes) { return Bn(BN_bin2bn(bytes.data(), bytes.size(), nullptr), BN_free); }
sm::Digest Encode(const BIGNUM* value)
{
    sm::Digest out{};
    Check(BN_bn2binpad(value, out.data(), out.size()) == 32, "BN encode");
    return out;
}
void PrepareDifferentialBatch(
    std::vector<sm::DigestInput>& input, std::vector<sm::ProjectiveOutput>& points, std::vector<uint32_t>& expected)
{
    std::mt19937_64 generator(0x534d3254494653ULL);
    auto p = Decode(u::ToBigEndian(sm::FIELD_PRIME)), n = Decode(u::ToBigEndian(sm::GROUP_ORDER));
    std::unique_ptr<BN_CTX, decltype(&BN_CTX_free)> ctx(BN_CTX_new(), BN_CTX_free);
    for (size_t i = 0; i < input.size(); ++i) {
        sm::Digest xBytes{}, zBytes{}, eBytes{};
        for (size_t j = 0; j < 32; ++j) {
            xBytes[j] = generator();
            zBytes[j] = generator();
            eBytes[j] = generator();
        }
        if (i == 1)
            eBytes = u::ToBigEndian(sm::GROUP_ORDER);
        if (i == 2)
            eBytes.fill(0xFF);
        auto x = Decode(xBytes), z = Decode(zBytes), e = Decode(eBytes);
        Check(
            BN_nnmod(x.get(), x.get(), p.get(), ctx.get()) == 1 && BN_nnmod(z.get(), z.get(), p.get(), ctx.get()) == 1,
            "BN mod");
        if (BN_is_zero(z.get()))
            BN_one(z.get());
        Bn inverse(BN_mod_inverse(nullptr, z.get(), p.get(), ctx.get()), BN_free), affine(BN_new(), BN_free),
            sum(BN_new(), BN_free);
        Check(
            inverse && BN_mod_mul(affine.get(), x.get(), inverse.get(), p.get(), ctx.get()) == 1 &&
                BN_mod_add(sum.get(), e.get(), affine.get(), n.get(), ctx.get()) == 1,
            "independent finish");
        points[i] = {sm::VerifyStatus::Verified, Encode(x.get()), Encode(z.get())};
        input[i].digest = eBytes;
        const auto signature = Encode(sum.get());
        std::copy(signature.begin(), signature.end(), input[i].signature.begin());
        if (i % 11 == 0) {
            points[i].status = sm::VerifyStatus::InvalidPublicKey;
            expected[i] = static_cast<uint32_t>(sm::VerifyStatus::InvalidPublicKey);
        } else if (i % 7 == 0) {
            points[i].zSquared = {};
            expected[i] = static_cast<uint32_t>(sm::VerifyStatus::InvalidSignature);
        } else if (i % 5 == 0) {
            input[i].signature[0] ^= 1;
            expected[i] = static_cast<uint32_t>(sm::VerifyStatus::InvalidSignature);
        }
    }
}
} // namespace
int main()
{
    try {
        constexpr size_t count = 1025;
        std::vector<sm::DigestInput> input(count);
        std::vector<sm::ProjectiveOutput> points(count);
        std::vector<uint32_t> expected(count, static_cast<uint32_t>(sm::VerifyStatus::Verified));
        PrepareDifferentialBatch(input, points, expected);
        Check(
            sm::FinishProjectiveBatch(input.data(), points.data(), count) == expected,
            "1025 generator independent BN comparisons");
        Check(sm::FinishProjectiveBatch(nullptr, nullptr, 0).empty(), "empty batch");
        for (auto& point : points)
            point.status = sm::VerifyStatus::InvalidSignature;
        const auto allInvalid = sm::FinishProjectiveBatch(input.data(), points.data(), count);
        Check(
            std::all_of(
                allInvalid.begin(), allInvalid.end(),
                [](uint32_t x) { return x == static_cast<uint32_t>(sm::VerifyStatus::InvalidSignature); }),
            "all invalid batch");
        points[0].status = sm::VerifyStatus::Verified;
        points[0].zSquared = u::ToBigEndian(sm::FIELD_PRIME);
        bool rejected = false;
        try {
            sm::FinishProjectiveBatch(input.data(), points.data(), 1);
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        Check(rejected, "noncanonical result must fail");
        std::cout << "HYBRID_FINISH 1025 fixed-seed OpenSSL BN cases plus empty, all invalid, noncanonical PASS\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
