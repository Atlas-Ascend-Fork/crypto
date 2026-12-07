/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef CANN_CRYPTO_MODEL_BRIDGE_H
#define CANN_CRYPTO_MODEL_BRIDGE_H
#include "sm2_internal.h"
#include "op_kernel/sm2_device_internal.h"
namespace model_bridge {
namespace u = cann_crypto::math::uint256;
namespace e = cann_crypto::math::ec256;
template <size_t N>
inline u::device::Words<N> ToDevice(const std::array<uint32_t, N>& a)
{
    u::device::Words<N> b{};
    for (size_t i = 0; i < N; ++i)
        b[i] = a[i];
    return b;
}
template <size_t N>
inline std::array<uint32_t, N> FromDevice(const u::device::Words<N>& a)
{
    std::array<uint32_t, N> b{};
    for (size_t i = 0; i < N; ++i)
        b[i] = a[i];
    return b;
}
inline e::device::Curve ToDevice(const e::Curve& c) { return {ToDevice(c.p), ToDevice(c.a), ToDevice(c.b)}; }
inline e::device::AffinePoint ToDevice(const e::AffinePoint& p) { return {ToDevice(p.x), ToDevice(p.y), p.infinity}; }
inline e::device::JacobianPoint ToDevice(const e::JacobianPoint& p)
{
    return {ToDevice(p.x), ToDevice(p.y), ToDevice(p.z)};
}
inline e::AffinePoint FromDevice(const e::device::AffinePoint& p)
{
    return {FromDevice(p.x), FromDevice(p.y), p.infinity};
}
inline e::JacobianPoint FromDevice(const e::device::JacobianPoint& p)
{
    return {FromDevice(p.x), FromDevice(p.y), FromDevice(p.z)};
}
} // namespace model_bridge
#endif
