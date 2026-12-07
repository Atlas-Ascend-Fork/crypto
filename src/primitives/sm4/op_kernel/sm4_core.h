/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once
#include "../sm4_internal.h"
#include "sm4_sbox.h"

#if defined(__NPU_DEVICE__) || defined(CANN_CRYPTO_SM4_ASCEND)
#define SM4_INLINE __aicore__ inline
#else
#define SM4_INLINE inline
#endif

namespace cann_crypto::sm4 {
template <class Buffer>
SM4_INLINE uint32_t ReadBe(const Buffer& buffer, uint32_t offset)
{
    return (static_cast<uint32_t>(buffer.GetValue(offset)) << 24) |
           (static_cast<uint32_t>(buffer.GetValue(offset + 1)) << 16) |
           (static_cast<uint32_t>(buffer.GetValue(offset + 2)) << 8) |
           static_cast<uint32_t>(buffer.GetValue(offset + 3));
}

SM4_INLINE uint32_t Rotl(uint32_t x, uint32_t n) { return (x << n) | (x >> (32 - n)); }

SM4_INLINE uint32_t KeyConstant(uint32_t round)
{
    const uint32_t first = 28 * round;
    return ((first & 255) << 24) | (((first + 7) & 255) << 16) | (((first + 14) & 255) << 8) | ((first + 21) & 255);
}

template <class Buffer>
SM4_INLINE void ExpandKey(const Buffer& key, uint32_t (&roundKeys)[32], bool decrypt)
{
    uint32_t k0 = ReadBe(key, 0) ^ 0xa3b1bac6U;
    uint32_t k1 = ReadBe(key, 4) ^ 0x56aa3350U;
    uint32_t k2 = ReadBe(key, 8) ^ 0x677d9197U;
    uint32_t k3 = ReadBe(key, 12) ^ 0xb27022dcU;
    for (uint32_t round = 0; round < 32; ++round) {
        const uint32_t x = Substitute(k1 ^ k2 ^ k3 ^ KeyConstant(round));
        const uint32_t next = k0 ^ x ^ Rotl(x, 13) ^ Rotl(x, 23);
        roundKeys[decrypt ? 31 - round : round] = next;
        k0 = k1;
        k1 = k2;
        k2 = k3;
        k3 = next;
    }
}

SM4_INLINE uint32_t Round(uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t key)
{
    const uint32_t x = Substitute(b ^ c ^ d ^ key);
    return a ^ x ^ Rotl(x, 2) ^ Rotl(x, 10) ^ Rotl(x, 18) ^ Rotl(x, 24);
}

SM4_INLINE Counter Transform(Counter x, const uint32_t (&keys)[32])
{
    for (uint32_t round = 0; round < 32; round += 4) {
        x.hi = Round(x.hi, x.midHi, x.midLo, x.lo, keys[round]);
        x.midHi = Round(x.midHi, x.midLo, x.lo, x.hi, keys[round + 1]);
        x.midLo = Round(x.midLo, x.lo, x.hi, x.midHi, keys[round + 2]);
        x.lo = Round(x.lo, x.hi, x.midHi, x.midLo, keys[round + 3]);
    }
    return {x.lo, x.midLo, x.midHi, x.hi};
}

// Add a public block index to a big-endian 128-bit counter using 32-bit
// carry propagation. Device processing rejects use of a wrapped counter.
SM4_INLINE bool AddCounter(Counter& counter, uint32_t block)
{
    const uint32_t oldLo = counter.lo;
    counter.lo += block;
    if (counter.lo >= oldLo) {
        return true;
    }
    if (++counter.midLo != 0 || ++counter.midHi != 0) {
        return true;
    }
    return ++counter.hi != 0;
}

SM4_INLINE uint32_t PaddedSize(uint32_t length) { return (length + DmaBytes - 1) & ~(DmaBytes - 1); }

SM4_INLINE bool IsCbc(Operation op) { return op == Operation::CbcEncrypt || op == Operation::CbcDecrypt; }

SM4_INLINE bool IsFeedback(Operation op)
{
    return IsCbc(op) || op == Operation::CfbEncrypt || op == Operation::CfbDecrypt || op == Operation::Ofb;
}

SM4_INLINE bool FeedbackIsSequential(Operation op)
{
    return op == Operation::CbcEncrypt || op == Operation::CfbEncrypt || op == Operation::Ofb;
}

SM4_INLINE uint32_t ChooseTileBytes(uint32_t length)
{
    return length >= LargeTileThreshold ? LargeTileBytes : SmallTileBytes;
}

SM4_INLINE uint32_t TileCount(uint32_t length, uint32_t tileBytes)
{
    if (tileBytes == 0) {
        return 0;
    }
    return length / tileBytes + (length % tileBytes != 0);
}

struct TileRange {
    uint32_t begin, end;
};

SM4_INLINE TileRange Partition(uint32_t tiles, uint32_t core, uint32_t cores)
{
    if (cores == 0) {
        return {};
    }
    const uint32_t base = tiles / cores;
    const uint32_t extra = tiles % cores;
    const uint32_t begin = core * base + (core < extra ? core : extra);
    return {begin, begin + base + (core < extra ? 1U : 0U)};
}

// in/out is one local tile. Reads only valid input bytes and initializes
// all bytes that the aligned output DMA will publish.
template <class Local>
SM4_INLINE void ProcessTile(
    Local& local, uint32_t valid, uint32_t offset, Operation op, Counter initial, const uint32_t (&keys)[32])
{
    for (uint32_t pos = 0; pos < valid; pos += 16) {
        const uint32_t remaining = valid - pos;
        const uint32_t blockBytes = remaining < 16 ? remaining : 16;
        Counter block = initial;
        if (op == Operation::Ctr) {
            AddCounter(block, (offset + pos) / 16);
        } else {
            block = {ReadBe(local, pos), ReadBe(local, pos + 4), ReadBe(local, pos + 8), ReadBe(local, pos + 12)};
        }
        const Counter transformed = Transform(block, keys);
        const uint32_t words[] = {transformed.hi, transformed.midHi, transformed.midLo, transformed.lo};
        for (uint32_t j = 0; j < blockBytes; ++j) {
            uint8_t result = static_cast<uint8_t>(words[j / 4] >> (24 - (j % 4) * 8));
            if (op == Operation::Ctr) {
                result ^= local.GetValue(pos + j);
            }
            local.SetValue(pos + j, result);
        }
    }
    const uint32_t padded = PaddedSize(valid);
    for (uint32_t pos = valid; pos < padded; ++pos) {
        local.SetValue(pos, uint8_t{0});
    }
}

SM4_INLINE void WipeRoundKeys(uint32_t (&keys)[32])
{
    volatile uint32_t* words = keys;
    for (uint32_t i = 0; i < 32; ++i) {
        words[i] = 0;
    }
}
} // namespace cann_crypto::sm4
#undef SM4_INLINE
