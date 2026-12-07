/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "../sm2_hybrid_internal.h"
#include <stdexcept>
namespace cann_crypto::sm2 {
namespace {
namespace u = math::uint256;
u::Uint256 Product(const u::Uint256& a, const u::Uint256& b)
{
    u::Uint256 result{};
    if (u::MultiplyMod(a, b, FIELD_PRIME, result) != u::Status::Success)
        throw std::runtime_error("SM2 field multiplication");
    return result;
}
} // namespace
std::vector<uint32_t> FinishProjectiveBatch(const DigestInput* input, const ProjectiveOutput* points, size_t count)
{
    std::vector<uint32_t> results(count);
    std::vector<size_t> active;
    std::vector<u::Uint256> prefixes;
    std::vector<u::Uint256> denominators;
    auto product = u::Uint256{{1}};
    for (size_t i = 0; i < count; ++i) {
        results[i] = static_cast<uint32_t>(points[i].status);
        if (points[i].status != VerifyStatus::Verified)
            continue;
        const auto x = u::FromBigEndian(points[i].x);
        const auto z2 = u::FromBigEndian(points[i].zSquared);
        if (u::Compare(x, FIELD_PRIME) >= 0 || u::Compare(z2, FIELD_PRIME) >= 0)
            throw std::runtime_error("Noncanonical SM2 projective result");
        if (u::IsZero(z2)) {
            results[i] = static_cast<uint32_t>(VerifyStatus::InvalidSignature);
            continue;
        }
        active.push_back(i);
        denominators.push_back(z2);
        prefixes.push_back(product);
        product = active.size() == 1 ? z2 : Product(product, z2);
    }
    if (active.empty())
        return results;
    u::Uint256 inverse{};
    if (u::InverseMod(product, FIELD_PRIME, inverse) != u::Status::Success)
        throw std::runtime_error("SM2 batch inverse");
    for (size_t j = active.size(); j-- > 0;) {
        const size_t i = active[j];
        const auto reciprocal = j == 0 ? inverse : Product(inverse, prefixes[j]);
        if (j != 0)
            inverse = Product(inverse, denominators[j]);
        const auto x = Product(u::FromBigEndian(points[i].x), reciprocal);
        u::Uint256 expected{};
        if (u::AddMod(u::FromBigEndian(input[i].digest), x, GROUP_ORDER, expected) != u::Status::Success)
            throw std::runtime_error("SM2 final reduction");
        results[i] = expected == DecodeSignature(input[i].signature).r ?
                         static_cast<uint32_t>(VerifyStatus::Verified) :
                         static_cast<uint32_t>(VerifyStatus::InvalidSignature);
    }
    return results;
}
} // namespace cann_crypto::sm2
