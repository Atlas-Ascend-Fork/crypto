/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "sm3_cpu_internal.h"

#include <algorithm>
#include <securec.h>

namespace cann_crypto::sm3 {
namespace {

uint32_t RotateLeft(uint32_t value, uint32_t bits) noexcept
{
    bits %= 32;
    return bits == 0 ? value : (value << bits) | (value >> (32 - bits));
}

uint32_t LoadBigEndian(const uint8_t* bytes) noexcept
{
    return (static_cast<uint32_t>(bytes[0]) << 24) | (static_cast<uint32_t>(bytes[1]) << 16) |
           (static_cast<uint32_t>(bytes[2]) << 8) | static_cast<uint32_t>(bytes[3]);
}

void StoreBigEndian(uint32_t value, uint8_t* bytes) noexcept
{
    for (size_t i = 0; i < 4; ++i) {
        bytes[i] = static_cast<uint8_t>(value >> (24 - 8 * i));
    }
}

uint32_t Permutation0(uint32_t value) noexcept { return value ^ RotateLeft(value, 9) ^ RotateLeft(value, 17); }

uint32_t Permutation1(uint32_t value) noexcept { return value ^ RotateLeft(value, 15) ^ RotateLeft(value, 23); }

} // namespace

void Context::Reset() noexcept
{
    state_ = {0x7380166fU, 0x4914b2b9U, 0x172442d7U, 0xda8a0600U, 0xa96f30bcU, 0x163138aaU, 0xe38dee4dU, 0xb0fb0e4eU};
    buffer_.fill(0);
    messageBytes_ = 0;
    buffered_ = 0;
    finalized_ = false;
}

void Context::Compress(const uint8_t* block) noexcept
{
    std::array<uint32_t, 68> words{};
    for (size_t i = 0; i < 16; ++i) {
        words[i] = LoadBigEndian(block + 4 * i);
    }
#include "../sm3_compress_words.inc"
}

Status Context::Update(const void* data, size_t length) noexcept
{
    if (finalized_) {
        return Status::InvalidState;
    }
    if (data == nullptr && length != 0) {
        return Status::InvalidArgument;
    }
    // Validate before reading input or changing the state; never wrap the bit length.
    if (length > MAX_MESSAGE_BYTES - messageBytes_) {
        return Status::InputTooLong;
    }
    if (length == 0) {
        return Status::Success;
    }
    const auto* bytes = static_cast<const uint8_t*>(data);
    messageBytes_ += length;
    if (buffered_ != 0) {
        const size_t take = std::min(length, BLOCK_BYTES - buffered_);
        if (memcpy_s(buffer_.data() + buffered_, BLOCK_BYTES - buffered_, bytes, take) != EOK) {
            finalized_ = true;
            return Status::MemoryFailure;
        }
        buffered_ += take;
        bytes += take;
        length -= take;
        if (buffered_ == BLOCK_BYTES) {
            Compress(buffer_.data());
            buffered_ = 0;
        }
    }
    while (length >= BLOCK_BYTES) {
        Compress(bytes);
        bytes += BLOCK_BYTES;
        length -= BLOCK_BYTES;
    }
    if (length != 0) {
        if (memcpy_s(buffer_.data(), buffer_.size(), bytes, length) != EOK) {
            finalized_ = true;
            return Status::MemoryFailure;
        }
        buffered_ = length;
    }
    return Status::Success;
}

Status Context::Final(Digest& output) noexcept
{
    if (finalized_) {
        return Status::InvalidState;
    }
    const uint64_t bitLength = messageBytes_ * 8;
    buffer_[buffered_++] = 0x80;
    if (buffered_ > BLOCK_BYTES - 8) {
        std::fill(buffer_.begin() + buffered_, buffer_.end(), 0);
        Compress(buffer_.data());
        buffered_ = 0;
    }
    std::fill(buffer_.begin() + buffered_, buffer_.begin() + BLOCK_BYTES - 8, 0);
    for (size_t i = 0; i < 8; ++i) {
        buffer_[BLOCK_BYTES - 8 + i] = static_cast<uint8_t>(bitLength >> (56 - 8 * i));
    }
    Compress(buffer_.data());
    for (size_t i = 0; i < state_.size(); ++i) {
        StoreBigEndian(state_[i], output.data() + 4 * i);
    }
    finalized_ = true;
    buffered_ = 0;
    buffer_.fill(0);
    state_.fill(0);
    return Status::Success;
}

Status Hash(const void* data, size_t length, Digest& output) noexcept
{
    Context context;
    const auto status = context.Update(data, length);
    return status == Status::Success ? context.Final(output) : status;
}

} // namespace cann_crypto::sm3
