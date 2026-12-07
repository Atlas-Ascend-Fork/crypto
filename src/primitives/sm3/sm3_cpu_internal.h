/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_SM3_CPU_INTERNAL_H
#define CANN_CRYPTO_SM3_CPU_INTERNAL_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace cann_crypto::sm3 {

constexpr size_t DIGEST_BYTES = 32;
constexpr size_t BLOCK_BYTES = 64;
constexpr uint64_t MAX_MESSAGE_BYTES = std::numeric_limits<uint64_t>::max() / 8;
using Digest = std::array<uint8_t, DIGEST_BYTES>;

enum class Status : uint32_t { Success, InvalidArgument, InvalidState, InputTooLong, MemoryFailure };

// Internal C++17 CPU interface. This is not the stable public C ABI.
// Contexts are independent; simultaneous mutation of one context is unsupported.
class Context {
public:
    Context() noexcept { Reset(); }
    void Reset() noexcept;

    // Null data is accepted only for an empty update. Input errors leave state unchanged.
    // A secure-C copy failure invalidates the context; Reset before reuse.
    Status Update(const void* data, size_t length) noexcept;

    // Produces a big-endian digest and consumes the context. Reset before reuse.
    // On error the output is unchanged.
    Status Final(Digest& output) noexcept;

private:
    void Compress(const uint8_t* block) noexcept;
    std::array<uint32_t, 8> state_{};
    std::array<uint8_t, BLOCK_BYTES> buffer_{};
    uint64_t messageBytes_ = 0;
    size_t buffered_ = 0;
    bool finalized_ = false;
};

// One-shot hashing with the same input contract; output is unchanged on error.
Status Hash(const void* data, size_t length, Digest& output) noexcept;

} // namespace cann_crypto::sm3
#endif
