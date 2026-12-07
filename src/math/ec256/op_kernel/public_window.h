/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// Public-scalar SM2 verification helpers. Not suitable for secret-scalar operations.
#ifndef CANN_CRYPTO_EC256_PUBLIC_WINDOW_H
#define CANN_CRYPTO_EC256_PUBLIC_WINDOW_H
#include "ec256_device_internal.h"
namespace cann_crypto::math::ec256::public_window {
namespace e = math::ec256::device;
namespace u = math::uint256::device;
struct PublicPointTable {
    e::JacobianPoint points[16];
};

// Caller has checked the finite canonical input on the fixed SM2 curve.
// Batch normalization includes infinity safely; one inverse for all nonzero Z.
CANN_CRYPTO_DEVICE_INLINE __attribute__((noinline)) bool PreparePublicPoint(
    const e::Curve& curve, const e::JacobianPoint& p, PublicPointTable& table)
{
    table.points[0] = {};
    table.points[1] = p;
    for (uint32_t i = 2; i < 16; ++i)
        table.points[i] = e::AddUnchecked(curve, table.points[i - 1], p);
    const e::Field f{curve.p};
    u::Uint256 prefix[16], product{{1}}, inverse{};
    for (uint32_t i = 1; i < 16; ++i) {
        prefix[i] = product;
        if (!u::IsZero(table.points[i].z))
            product = f.Product(product, table.points[i].z);
    }
    if (u::InverseMod(product, curve.p, inverse) != u::Status::Success)
        return false;
    for (uint32_t i = 16; --i > 0;) {
        auto& point = table.points[i];
        if (u::IsZero(point.z))
            continue;
        const auto zi = f.Product(inverse, prefix[i]);
        inverse = f.Product(inverse, point.z);
        const auto zi2 = f.Square(zi);
        point.x = f.Product(point.x, zi2);
        point.y = f.Product(point.y, f.Product(zi2, zi));
        point.z = {{1}};
    }
    return true;
}

CANN_CRYPTO_DEVICE_INLINE __attribute__((noinline)) e::JacobianPoint VariableMultiply(
    const e::Curve& curve, const PublicPointTable& table, const u::Uint256& scalar)
{
    e::JacobianPoint result{};
    for (uint32_t window = 64; window-- > 0;) {
        for (uint32_t i = 0; i < 4; ++i)
            result = e::DoubleUnchecked(curve, result);
        const uint32_t digit = (scalar[window / 8] >> (4 * (window % 8))) & 15U;
        if (digit)
            result = e::AddUnchecked(curve, result, table.points[digit]);
    }
    return result;
}

// T[window][digit-1] is [digit*16^window]G. No scalar reduction or secret-index protection.
template <typename Reader>
CANN_CRYPTO_DEVICE_INLINE __attribute__((noinline)) e::JacobianPoint FixedMultiply(
    const e::Curve& curve, const u::Uint256& scalar, const Reader& reader)
{
    e::JacobianPoint result{};
    for (uint32_t window = 0; window < 64; ++window) {
        const uint32_t digit = (scalar[window / 8] >> (4 * (window % 8))) & 15U;
        if (!digit)
            continue;
        const uint32_t offset = (window * 15 + digit - 1) * 16;
        e::JacobianPoint point{};
        for (uint32_t i = 0; i < 8; ++i) {
            point.x[i] = reader.GetValue(offset + i);
            point.y[i] = reader.GetValue(offset + 8 + i);
        }
        point.z = {{1}};
        result = e::AddUnchecked(curve, result, point);
    }
    return result;
}
} // namespace cann_crypto::math::ec256::public_window
#endif
