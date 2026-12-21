/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GF2K_MUL_SQUARE_TEST_REFERENCE_H
#define GF2K_MUL_SQUARE_TEST_REFERENCE_H

#include <cstddef>
#include <cstdint>
#include <vector>

namespace Gf2kMulSquareRef {

using Bytes = std::vector<uint8_t>;

inline bool GetBit(const uint8_t* data, size_t bitIdx) { return ((data[bitIdx >> 3U] >> (bitIdx & 7U)) & 1U) != 0U; }

inline void XorBit(Bytes& data, size_t bitIdx) { data[bitIdx >> 3U] ^= static_cast<uint8_t>(1U << (bitIdx & 7U)); }

inline size_t PolyDegree(const Bytes& poly)
{
    for (size_t byteIdx = poly.size(); byteIdx > 0U; --byteIdx) {
        const uint8_t b = poly[byteIdx - 1U];
        if (b == 0U) {
            continue;
        }
        for (size_t bit = 8U; bit > 0U; --bit) {
            if (((b >> (bit - 1U)) & 1U) != 0U) {
                return (byteIdx - 1U) * 8U + (bit - 1U);
            }
        }
    }
    return 0U;
}

inline Bytes CarrylessMul(const uint8_t* a, const uint8_t* b, size_t byteLen)
{
    Bytes prod(byteLen * 2U, 0U);
    const size_t nBits = byteLen * 8U;
    for (size_t i = 0U; i < nBits; ++i) {
        if (!GetBit(a, i)) {
            continue;
        }
        for (size_t j = 0U; j < nBits; ++j) {
            if (GetBit(b, j)) {
                XorBit(prod, i + j);
            }
        }
    }
    return prod;
}

inline Bytes PolyMod(const Bytes& dividend, const Bytes& modulus)
{
    Bytes rem = dividend;
    const size_t degM = PolyDegree(modulus);
    if (degM == 0U) {
        return Bytes{};
    }
    const size_t totalBits = rem.size() * 8U;
    for (size_t bit = totalBits; bit > degM; --bit) {
        const size_t pos = bit - 1U;
        if (!GetBit(rem.data(), pos)) {
            continue;
        }
        const size_t shift = pos - degM;
        for (size_t mBit = 0U; mBit <= degM; ++mBit) {
            if (GetBit(modulus.data(), mBit)) {
                XorBit(rem, mBit + shift);
            }
        }
    }
    const size_t outBytes = (degM + 7U) >> 3U;
    rem.resize(outBytes);
    return rem;
}

inline Bytes Gf2kModulus(int64_t kBits)
{
    if (kBits == 8) {
        return Bytes{0x1BU, 0x01U};
    }
    Bytes mod(17U, 0U);
    mod[0] = 0x87U;
    mod[16] = 0x01U;
    return mod;
}

inline Bytes Gf2kMulElement(const uint8_t* a, const uint8_t* b, int64_t kBits)
{
    const size_t byteLen = static_cast<size_t>(kBits >> 3);
    return PolyMod(CarrylessMul(a, b, byteLen), Gf2kModulus(kBits));
}

inline Bytes Gf2kBatchEval(const Bytes& a, const Bytes& b, size_t rows, int64_t kBits, bool isSquare)
{
    const size_t elemBytes = static_cast<size_t>(kBits >> 3);
    Bytes out(rows * elemBytes, 0U);
    for (size_t r = 0U; r < rows; ++r) {
        const uint8_t* pa = a.data() + r * elemBytes;
        const uint8_t* pb = isSquare ? pa : (b.data() + r * elemBytes);
        const Bytes elem = Gf2kMulElement(pa, pb, kBits);
        for (size_t i = 0U; i < elemBytes; ++i) {
            out[r * elemBytes + i] = elem[i];
        }
    }
    return out;
}

} // namespace Gf2kMulSquareRef

#endif
