/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BIT_PLANE_TRANSFORM_REFERENCE_H
#define BIT_PLANE_TRANSFORM_REFERENCE_H

#include <cstddef>
#include <cstdint>
#include <vector>

namespace BitPlaneTransformTest {

using Bytes = std::vector<uint8_t>;

inline void ScatterByteToPlanes(Bytes& y, size_t outGroupBase, uint32_t c, uint8_t v, uint32_t blk, uint8_t bitMask)
{
    for (uint32_t b = 0U; b < 8U; ++b) {
        if (((v >> b) & 1U) != 0U) {
            y[outGroupBase + (static_cast<size_t>(c) * 8U + b) * 4U + blk] |= bitMask;
        }
    }
}

inline Bytes Transpose(const Bytes& x, uint32_t nRows, uint32_t channels)
{
    const uint32_t groups = (nRows + 31U) / 32U;
    Bytes y(static_cast<size_t>(groups) * static_cast<size_t>(channels) * 32U, 0U);
    for (uint32_t r = 0U; r < nRows; ++r) {
        const uint32_t g = r >> 5U;
        const uint32_t lane = r & 31U;
        const uint32_t blk = lane >> 3U;
        const uint8_t bitMask = static_cast<uint8_t>(1U << (lane & 7U));
        const size_t inRowBase = static_cast<size_t>(r) * channels;
        const size_t outGroupBase = static_cast<size_t>(g) * channels * 32U;
        for (uint32_t c = 0U; c < channels; ++c) {
            ScatterByteToPlanes(y, outGroupBase, c, x[inRowBase + c], blk, bitMask);
        }
    }
    return y;
}

inline Bytes Inverse(const Bytes& x, uint32_t nRows, uint32_t channels)
{
    Bytes y(static_cast<size_t>(nRows) * channels, 0U);
    for (uint32_t r = 0U; r < nRows; ++r) {
        const uint32_t g = r >> 5U;
        const uint32_t lane = r & 31U;
        const uint32_t blk = lane >> 3U;
        const uint32_t bit = lane & 7U;
        const size_t inGroupBase = static_cast<size_t>(g) * channels * 32U;
        const size_t outRowBase = static_cast<size_t>(r) * channels;
        for (uint32_t c = 0U; c < channels; ++c) {
            uint8_t v = 0U;
            for (uint32_t b = 0U; b < 8U; ++b) {
                const uint8_t planeByte = x[inGroupBase + (static_cast<size_t>(c) * 8U + b) * 4U + blk];
                v |= static_cast<uint8_t>(((planeByte >> bit) & 1U) << b);
            }
            y[outRowBase + c] = v;
        }
    }
    return y;
}

inline Bytes MakePattern(size_t count, uint32_t seed)
{
    Bytes buf(count);
    uint32_t state = seed ^ 0x9E3779B9U;
    for (size_t i = 0; i < count; ++i) {
        state = state * 1664525U + 1013904223U;
        buf[i] = static_cast<uint8_t>((state >> 24U) ^ (i & 0xFFU));
    }
    return buf;
}

} // namespace BitPlaneTransformTest

#endif // BIT_PLANE_TRANSFORM_REFERENCE_H
