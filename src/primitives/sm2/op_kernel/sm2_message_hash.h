/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef CANN_CRYPTO_SM2_MESSAGE_HASH_H
#define CANN_CRYPTO_SM2_MESSAGE_HASH_H
#include "../../../math/uint256/op_kernel/uint256_device_internal.h"
#include "../../../math/ec256/sm2_curve_words.h"
#include "../../sm3/op_kernel/sm3_device_internal.h"
namespace cann_crypto::sm2::device {
using MessageNumber = math::uint256::device::Uint256;
template <class Hash>
CANN_CRYPTO_DEVICE_INLINE void HashInteger(Hash& hash, const math::uint256::device::Uint256& value)
{
    for (uint32_t byte = 0; byte < 32; ++byte) {
        const uint32_t index = 31 - byte;
        hash.Push(uint8_t(value[index / 4] >> (8 * (index % 4))));
    }
}
// Internal protocol composition. Caller has established a finite valid key,
// idLength <=8191, and valid ID/message slices. This helper performs no key
// validation and publishes no user output. Verification retains CheckKey first;
// signing obtains this key from a validated private scalar using fixed flow.
template <bool Sensitive = false, class Reader>
CANN_CRYPTO_DEVICE_INLINE void HashMessageAfterKeyValidation(
    const MessageNumber& publicX, const MessageNumber& publicY, const Reader& bytes, uint32_t idOffset,
    uint32_t idLength, uint32_t messageOffset, uint32_t messageLength, MessageNumber& za, MessageNumber& digest)
{
    sm3::device::BasicContext<Sensitive> hash;
    hash.Reset();
    const uint32_t bits = idLength * 8;
    hash.Push(uint8_t(bits >> 8));
    hash.Push(uint8_t(bits));
    for (uint32_t i = 0; i < idLength; ++i)
        hash.Push(bytes.GetValue(idOffset + i));
    HashInteger(hash, MessageNumber{{CANN_SM2_A_WORDS}});
    HashInteger(hash, MessageNumber{{CANN_SM2_B_WORDS}});
    HashInteger(hash, MessageNumber{{CANN_SM2_GX_WORDS}});
    HashInteger(hash, MessageNumber{{CANN_SM2_GY_WORDS}});
    HashInteger(hash, publicX);
    HashInteger(hash, publicY);
    uint8_t zaBytes[32], digestBytes[32];
    cann_crypto::device::EraseOnExit<decltype(zaBytes), Sensitive> eraseZa(zaBytes);
    cann_crypto::device::EraseOnExit<decltype(digestBytes), Sensitive> eraseDigest(digestBytes);
    hash.Final(zaBytes);
    hash.Reset();
    for (uint32_t i = 0; i < 32; ++i)
        hash.Push(zaBytes[i]);
    for (uint32_t i = 0; i < messageLength; ++i)
        hash.Push(bytes.GetValue(messageOffset + i));
    hash.Final(digestBytes);
    MessageNumber z{}, e{};
    cann_crypto::device::EraseOnExit<decltype(z), Sensitive> eraseZ(z);
    cann_crypto::device::EraseOnExit<decltype(e), Sensitive> eraseE(e);
    for (uint32_t i = 0; i < 32; ++i) {
        z[(31 - i) / 4] |= uint32_t(zaBytes[i]) << (8 * ((31 - i) % 4));
        e[(31 - i) / 4] |= uint32_t(digestBytes[i]) << (8 * ((31 - i) % 4));
    }
    za = z;
    digest = e;
}
} // namespace cann_crypto::sm2::device
#endif
