/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "../batch_internal.h"
#include "../../../math/uint256/sm2_modulus_words.h"
#include "../../../math/uint256/uint256_internal.h"
#include <algorithm>
#include <cerrno>
#include <cstdlib>
#if defined(__linux__)
#include <sys/random.h>
#else
#include <unistd.h>
#endif
namespace cann_crypto::sm2::private_batch {
void Wipe(void* pointer, size_t bytes) noexcept
{
    volatile auto* out = static_cast<volatile uint8_t*>(pointer);
    for (size_t i = 0; i < bytes; ++i)
        out[i] = 0;
}
namespace {
bool ReadNonce(uint8_t* nonce) noexcept
{
#if defined(__linux__)
    size_t filled = 0;
    while (filled < 32) {
        const auto result = getrandom(nonce + filled, 32 - filled, 0);
        if (result < 0 && errno == EINTR)
            continue;
        if (result <= 0)
            return false;
        filled += static_cast<size_t>(result);
    }
#elif defined(__APPLE__)
    arc4random_buf(nonce, 32);
#else
    while (getentropy(nonce, 32) != 0) {
        if (errno != EINTR)
            return false;
    }
#endif
    return true;
}
} // namespace

bool FillNonces(uint8_t* output, size_t count) noexcept
{
    constexpr math::uint256::Uint256 order{CANN_SM2_N_WORDS};
    for (size_t row = 0; row < count; ++row) {
        auto* nonce = output + row * 32;
        bool accepted = false;
        // Range rejection is over newly sampled randomness. Failure is bounded.
        for (unsigned trial = 0; trial < 128 && !accepted; ++trial) {
            if (!ReadNonce(nonce)) {
                Wipe(output, count * 32);
                return false;
            }
            // Reuse fixed-width math for range testing; Compare has an early
            // exit and is intentionally not used on the secret nonce.
            math::uint256::Bytes32 sampled{};
            std::copy_n(nonce, 32, sampled.begin());
            auto value = math::uint256::FromBigEndian(sampled);
            math::uint256::Uint256 difference{};
            const auto belowOrder = math::uint256::Subtract(value, order, difference);
            accepted = (belowOrder & uint32_t(!math::uint256::IsZero(value))) != 0;
            Wipe(sampled.data(), sampled.size());
            Wipe(value.data(), sizeof(value));
            Wipe(difference.data(), sizeof(difference));
        }
        if (!accepted) {
            Wipe(output, count * 32);
            return false;
        }
    }
    return true;
}
} // namespace cann_crypto::sm2::private_batch
