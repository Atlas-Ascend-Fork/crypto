/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_SM3_DEVICE_INTERNAL_H
#define CANN_CRYPTO_SM3_DEVICE_INTERNAL_H
#include "../../../common/device_qualifiers.h"
#include "../../../common/device_erase.h"
namespace cann_crypto::sm3::device {

CANN_CRYPTO_DEVICE_INLINE uint32_t RotateLeft(uint32_t value, uint32_t bits) noexcept
{
    bits %= 32;
    return bits == 0 ? value : (value << bits) | (value >> (32 - bits));
}

CANN_CRYPTO_DEVICE_INLINE uint32_t LoadBigEndian(const volatile uint8_t* bytes) noexcept
{
    return (static_cast<uint32_t>(bytes[0]) << 24) | (static_cast<uint32_t>(bytes[1]) << 16) |
           (static_cast<uint32_t>(bytes[2]) << 8) | static_cast<uint32_t>(bytes[3]);
}

CANN_CRYPTO_DEVICE_INLINE void StoreBigEndian(uint32_t value, volatile uint8_t* bytes) noexcept
{
    for (size_t i = 0; i < 4; ++i) {
        bytes[i] = static_cast<uint8_t>(value >> (24 - 8 * i));
    }
}

CANN_CRYPTO_DEVICE_INLINE uint32_t Permutation0(uint32_t value) noexcept
{
    return value ^ RotateLeft(value, 9) ^ RotateLeft(value, 17);
}

CANN_CRYPTO_DEVICE_INLINE uint32_t Permutation1(uint32_t value) noexcept
{
    return value ^ RotateLeft(value, 15) ^ RotateLeft(value, 23);
}

// Internal byte-stream primitive; caller checks length and finalizes exactly once.
template <bool Sensitive = false>
struct BasicContext {
    uint32_t state_[8];
    // Volatile byte accesses prevent CANN 9.0 Bisheng from folding the
    // serialization into an unsupported i64 bswap during AI Core lowering.
    volatile uint8_t buffer_[64];
    uint64_t length;
    uint32_t buffered;
    CANN_CRYPTO_DEVICE_INLINE ~BasicContext() noexcept
    {
        if constexpr (Sensitive) {
            cann_crypto::device::Erase(*this);
        }
    }
    CANN_CRYPTO_DEVICE_INLINE void Reset()
    {
        const uint32_t initial[8] = {0x7380166fU, 0x4914b2b9U, 0x172442d7U, 0xda8a0600U,
                                     0xa96f30bcU, 0x163138aaU, 0xe38dee4dU, 0xb0fb0e4eU};
        for (uint32_t i = 0; i < 8; ++i)
            state_[i] = initial[i];
        length = 0;
        buffered = 0;
    }
    CANN_CRYPTO_DEVICE_INLINE void Compress(const volatile uint8_t* block)
    {
        uint32_t words[68]{};
        cann_crypto::device::EraseOnExit<decltype(words), Sensitive> eraseWords(words);
        for (size_t i = 0; i < 16; ++i) {
            words[i] = LoadBigEndian(block + 4 * i);
        }
#include "../sm3_compress_words.inc"
    }

    CANN_CRYPTO_DEVICE_INLINE void Push(uint8_t value)
    {
        buffer_[buffered++] = value;
        ++length;
        if (buffered == 64) {
            Compress(buffer_);
            buffered = 0;
        }
    }
    CANN_CRYPTO_DEVICE_INLINE void Final(volatile uint8_t* output)
    {
        const uint64_t bits = length * 8;
        buffer_[buffered++] = 0x80;
        if (buffered > 56) {
            while (buffered < 64)
                buffer_[buffered++] = 0;
            Compress(buffer_);
            buffered = 0;
        }
        while (buffered < 56)
            buffer_[buffered++] = 0;
        for (uint32_t i = 0; i < 8; ++i)
            buffer_[56 + i] = uint8_t(bits >> (56 - 8 * i));
        Compress(buffer_);
        for (uint32_t i = 0; i < 8; ++i)
            StoreBigEndian(state_[i], output + 4 * i);
    }
};
using Context = BasicContext<false>;
} // namespace cann_crypto::sm3::device
#endif
