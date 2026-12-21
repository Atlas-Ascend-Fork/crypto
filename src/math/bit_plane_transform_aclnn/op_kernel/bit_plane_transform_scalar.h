/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BIT_PLANE_TRANSFORM_SCALAR_H
#define BIT_PLANE_TRANSFORM_SCALAR_H

#include <cstdint>

#ifndef BPT_SCALAR_INLINE
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__) || defined(__DAV_C220__) || defined(__DAV_C220_VEC__) || \
    defined(__CCE__) || defined(__aicore__)
#define BPT_SCALAR_INLINE __attribute__((always_inline)) __aicore__ inline
#else
#define BPT_SCALAR_INLINE inline
#endif
#endif

namespace NsBitPlaneTransform {

BPT_SCALAR_INLINE uint64_t TransposeBit8x8U64(uint64_t x)
{
    uint64_t t = (x ^ (x >> 7U)) & 0x00AA00AA00AA00AAULL;
    x = x ^ t ^ (t << 7U);
    t = (x ^ (x >> 14U)) & 0x0000CCCC0000CCCCULL;
    x = x ^ t ^ (t << 14U);
    t = (x ^ (x >> 28U)) & 0x00000000F0F0F0F0ULL;
    x = x ^ t ^ (t << 28U);
    return x;
}

BPT_SCALAR_INLINE void DeltaSwap64(uint64_t& a, uint64_t& b, uint32_t shift, uint64_t mask)
{
    const uint64_t t = ((a >> shift) ^ b) & mask;
    b ^= t;
    a ^= (t << shift);
}

BPT_SCALAR_INLINE void TransposeBit8x8U64x4(uint64_t& w0, uint64_t& w1, uint64_t& w2, uint64_t& w3)
{
    w0 = TransposeBit8x8U64(w0);
    w1 = TransposeBit8x8U64(w1);
    w2 = TransposeBit8x8U64(w2);
    w3 = TransposeBit8x8U64(w3);
}

BPT_SCALAR_INLINE void PackTinyC1Words(uint64_t& w0, uint64_t& w1, uint64_t& w2, uint64_t& w3)
{
    TransposeBit8x8U64x4(w0, w1, w2, w3);
    constexpr uint64_t kMask0 = 0x00FF00FF00FF00FFULL;
    constexpr uint64_t kMask1 = 0x0000FFFF0000FFFFULL;
    constexpr uint64_t kMask2 = 0x00000000FFFFFFFFULL;
    DeltaSwap64(w0, w1, 8U, kMask0);
    DeltaSwap64(w2, w3, 8U, kMask0);
    DeltaSwap64(w0, w2, 16U, kMask1);
    DeltaSwap64(w1, w3, 16U, kMask1);
    DeltaSwap64(w0, w1, 32U, kMask2);
    DeltaSwap64(w2, w3, 32U, kMask2);
    const uint64_t tmp = w1;
    w1 = w2;
    w2 = tmp;
}

BPT_SCALAR_INLINE uint8_t UnpackTinyC1Row0Words(uint64_t q0, uint64_t q1, uint64_t q2, uint64_t q3)
{
    constexpr uint64_t kPack = 0x0000000100000001ULL;
    const uint64_t s = (q0 & kPack) | ((q1 & kPack) << 2U) | ((q2 & kPack) << 4U) | ((q3 & kPack) << 6U);
    return static_cast<uint8_t>(s | (s >> 31U));
}

template <typename WordPtr>
BPT_SCALAR_INLINE void PackTinyC1SingleRowByte(WordPtr dstU64, uint8_t byteVal)
{
    const uint32_t v = static_cast<uint32_t>(byteVal);
    dstU64[0] = static_cast<uint64_t>((v >> 0U) & 1U) | (static_cast<uint64_t>((v >> 1U) & 1U) << 32U);
    dstU64[1] = static_cast<uint64_t>((v >> 2U) & 1U) | (static_cast<uint64_t>((v >> 3U) & 1U) << 32U);
    dstU64[2] = static_cast<uint64_t>((v >> 4U) & 1U) | (static_cast<uint64_t>((v >> 5U) & 1U) << 32U);
    dstU64[3] = static_cast<uint64_t>((v >> 6U) & 1U) | (static_cast<uint64_t>((v >> 7U) & 1U) << 32U);
}

template <typename U32Ptr>
BPT_SCALAR_INLINE uint64_t Pack8BytesFromU32(U32Ptr p, uint32_t sh)
{
    return static_cast<uint64_t>((p[0] >> sh) & 0xFFU) | (static_cast<uint64_t>((p[1] >> sh) & 0xFFU) << 8U) |
           (static_cast<uint64_t>((p[2] >> sh) & 0xFFU) << 16U) | (static_cast<uint64_t>((p[3] >> sh) & 0xFFU) << 24U) |
           (static_cast<uint64_t>((p[4] >> sh) & 0xFFU) << 32U) | (static_cast<uint64_t>((p[5] >> sh) & 0xFFU) << 40U) |
           (static_cast<uint64_t>((p[6] >> sh) & 0xFFU) << 48U) | (static_cast<uint64_t>((p[7] >> sh) & 0xFFU) << 56U);
}

BPT_SCALAR_INLINE void Transpose32x32Stage1(uint64_t& w)
{
    constexpr uint64_t kMask1 = 0x00000000AAAAAAAAULL;
    const uint64_t t = (w ^ (w >> 31U)) & kMask1;
    w ^= t ^ (t << 31U);
}

BPT_SCALAR_INLINE void Transpose32x32Half(
    uint64_t& w0, uint64_t& w1, uint64_t& w2, uint64_t& w3, uint64_t& w4, uint64_t& w5, uint64_t& w6, uint64_t& w7)
{
    Transpose32x32Stage1(w0);
    Transpose32x32Stage1(w1);
    Transpose32x32Stage1(w2);
    Transpose32x32Stage1(w3);
    Transpose32x32Stage1(w4);
    Transpose32x32Stage1(w5);
    Transpose32x32Stage1(w6);
    Transpose32x32Stage1(w7);

    constexpr uint64_t kMask2 = 0x3333333333333333ULL;
    DeltaSwap64(w0, w1, 2U, kMask2);
    DeltaSwap64(w2, w3, 2U, kMask2);
    DeltaSwap64(w4, w5, 2U, kMask2);
    DeltaSwap64(w6, w7, 2U, kMask2);

    constexpr uint64_t kMask3 = 0x0F0F0F0F0F0F0F0FULL;
    DeltaSwap64(w0, w2, 4U, kMask3);
    DeltaSwap64(w1, w3, 4U, kMask3);
    DeltaSwap64(w4, w6, 4U, kMask3);
    DeltaSwap64(w5, w7, 4U, kMask3);

    constexpr uint64_t kMask4 = 0x00FF00FF00FF00FFULL;
    DeltaSwap64(w0, w4, 8U, kMask4);
    DeltaSwap64(w1, w5, 8U, kMask4);
    DeltaSwap64(w2, w6, 8U, kMask4);
    DeltaSwap64(w3, w7, 8U, kMask4);
}

template <typename OutPtr, typename InPtr>
BPT_SCALAR_INLINE void Transpose32x32U64(OutPtr outU64, InPtr inU64)
{
    uint64_t a[8];
    uint64_t b[8];
    for (uint32_t i = 0U; i < 8U; ++i) {
        a[i] = inU64[i];
        b[i] = inU64[i + 8U];
    }
    Transpose32x32Half(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]);
    Transpose32x32Half(b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]);

    constexpr uint64_t kMask5 = 0x0000FFFF0000FFFFULL;
    for (uint32_t i = 0U; i < 8U; ++i) {
        DeltaSwap64(a[i], b[i], 16U, kMask5);
        outU64[i] = a[i];
        outU64[i + 8U] = b[i];
    }
}

BPT_SCALAR_INLINE void DecodePackedCoreSlice(
    uint64_t pk, uint32_t blockIdx, uint32_t& validRows, uint32_t& totalGroups, uint32_t& myGroups, uint32_t& gBegin)
{
    const uint32_t baseG = static_cast<uint32_t>(pk & 0xFFFFFULL);
    const uint32_t remC = static_cast<uint32_t>((pk >> 20U) & 0xFFULL);
    const uint32_t chLog2 = static_cast<uint32_t>((pk >> 28U) & 0xFULL);
    totalGroups = static_cast<uint32_t>((pk >> 32U) & 0xFFFFFULL);
    const uint32_t remR = static_cast<uint32_t>((pk >> 52U) & 0x1FULL);
    validRows = (remR == 0U) ? (totalGroups << 5U) : (((totalGroups - 1U) << 5U) + remR);
    const bool isHi = (blockIdx < remC);
    myGroups = baseG + (isHi ? (1U << chLog2) : 0U);
    gBegin = blockIdx * baseG + ((isHi ? blockIdx : remC) << chLog2);
}

template <typename TilingRef>
BPT_SCALAR_INLINE void DecodeFallbackCoreSlice(
    const TilingRef& td, uint32_t blockIdx, uint32_t& validRows, uint32_t& totalGroups, uint32_t& myGroups,
    uint32_t& gBegin)
{
    validRows = td.validRows;
    totalGroups = td.totalGroups;
    const uint32_t baseG = td.groupsPerCore;
    const uint32_t remC = td.remGroups;
    const uint32_t chG = td.chunkGroups;
    myGroups = baseG + ((blockIdx < remC) ? chG : 0U);
    gBegin = blockIdx * baseG + ((blockIdx < remC) ? blockIdx : remC) * chG;
}

template <typename BytePtr>
BPT_SCALAR_INLINE void TransformScalarBlock(
    BytePtr outPtr, BytePtr inPtr, uint32_t gOff, uint32_t c, uint32_t blk, uint32_t cVal, bool isInv)
{
    uint64_t w = 0ULL;
    if (!isInv) {
        for (uint32_t r = 0U; r < 8U; ++r) {
            w |= static_cast<uint64_t>(inPtr[gOff + (blk * 8U + r) * cVal + c]) << (r * 8U);
        }
        const uint64_t tw = TransposeBit8x8U64(w);
        for (uint32_t b = 0U; b < 8U; ++b) {
            outPtr[gOff + (c * 8U + b) * 4U + blk] = static_cast<uint8_t>(tw >> (b * 8U));
        }
        return;
    }
    for (uint32_t b = 0U; b < 8U; ++b) {
        w |= static_cast<uint64_t>(inPtr[gOff + (c * 8U + b) * 4U + blk]) << (b * 8U);
    }
    const uint64_t tw = TransposeBit8x8U64(w);
    for (uint32_t r = 0U; r < 8U; ++r) {
        outPtr[gOff + (blk * 8U + r) * cVal + c] = static_cast<uint8_t>(tw >> (r * 8U));
    }
}

template <typename BytePtr>
BPT_SCALAR_INLINE void TransformScalarGroup(BytePtr outPtr, BytePtr inPtr, uint32_t gOff, uint32_t cVal, bool isInv)
{
    for (uint32_t c = 0U; c < cVal; ++c) {
        for (uint32_t blk = 0U; blk < 4U; ++blk) {
            TransformScalarBlock(outPtr, inPtr, gOff, c, blk, cVal, isInv);
        }
    }
}

} // namespace NsBitPlaneTransform

#endif // BIT_PLANE_TRANSFORM_SCALAR_H
