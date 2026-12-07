/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once
#include "../../../include/cann_crypto/sm2.h"
#include <cstddef>
namespace cann_crypto::sm2::abi {
constexpr uint32_t RESULT_WORDS = sizeof(CannCryptoSm2Result) / 4;
template <class Record>
struct MessageLayout {
    static constexpr uint32_t RECORD_BYTES = sizeof(Record), RECORD_WORDS = RECORD_BYTES / 4;
    static constexpr uint32_t DIGEST = offsetof(Record, input);
    static constexpr uint32_t ID_OFFSET = DIGEST + offsetof(CannCryptoSm2MessageInput, id);
    static constexpr uint32_t ID_LENGTH = ID_OFFSET + offsetof(CannCryptoSm2Slice, length);
    static constexpr uint32_t DATA_OFFSET = DIGEST + offsetof(CannCryptoSm2MessageInput, message);
    static constexpr uint32_t DATA_LENGTH = DATA_OFFSET + offsetof(CannCryptoSm2Slice, length);
    static constexpr uint32_t RESERVED = DIGEST + offsetof(CannCryptoSm2MessageInput, reserved);
};
struct Verify : MessageLayout<CannCryptoSm2VerifyInput> {
    static constexpr uint32_t PUBLIC_KEY = offsetof(CannCryptoSm2VerifyInput, publicKey);
    static constexpr uint32_t SIGNATURE = offsetof(CannCryptoSm2VerifyInput, signature);
};
struct Sign : MessageLayout<CannCryptoSm2SignInput> {
    static constexpr uint32_t PRIVATE_KEY = offsetof(CannCryptoSm2SignInput, privateKey);
};
struct Encrypt {
    static constexpr uint32_t RECORD_BYTES = sizeof(CannCryptoSm2EncryptInput);
    static constexpr uint32_t PUBLIC_KEY = offsetof(CannCryptoSm2EncryptInput, publicKey);
    static constexpr uint32_t DATA_OFFSET = offsetof(CannCryptoSm2EncryptInput, plaintext);
    static constexpr uint32_t RESERVED = offsetof(CannCryptoSm2EncryptInput, reserved);
};
struct Decrypt {
    static constexpr uint32_t RECORD_BYTES = sizeof(CannCryptoSm2DecryptInput);
    static constexpr uint32_t PRIVATE_KEY = offsetof(CannCryptoSm2DecryptInput, privateKey);
    static constexpr uint32_t DATA_OFFSET = offsetof(CannCryptoSm2DecryptInput, ciphertext);
    static constexpr uint32_t RESERVED = offsetof(CannCryptoSm2DecryptInput, reserved);
};
static_assert(sizeof(CannCryptoSm2Slice) == 8 && sizeof(CannCryptoSm2Data) == 32, "SM2 ABI v3 payload");
static_assert(Verify::RECORD_BYTES == 160 && Sign::RECORD_BYTES == 64, "SM2 ABI v3 sign/verify sizes");
static_assert(Encrypt::RECORD_BYTES == 96 && Decrypt::RECORD_BYTES == 64, "SM2 ABI v3 cipher sizes");
static_assert(Verify::DIGEST == 128 && Verify::RESERVED == 144 && Sign::DIGEST == 32, "SM2 ABI v3 input offsets");
static_assert(
    Encrypt::DATA_OFFSET == 64 && Encrypt::RESERVED == 72 && Decrypt::RESERVED == 40, "SM2 ABI v3 cipher offsets");
static_assert(RESULT_WORDS == 8 && sizeof(void*) == 8, "SM2 ABI v3 host/result layout");
static_assert(
    sizeof(CannCryptoSm2Blob) == 16 && sizeof(CannCryptoSm2Output) == 24 && sizeof(CannCryptoSm2Results) == 16,
    "SM2 ABI v3 host descriptors");
} // namespace cann_crypto::sm2::abi
