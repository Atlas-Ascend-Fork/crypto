/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#define CANN_CRYPTO_DEVICE_MODEL 1
#include <stdexcept>
#include <securec.h>
#include "../../../../../../primitives/sm2/op_kernel/private_core.h"
#include "../../../../../../primitives/sm2/batch_internal.h"
#include <cstring>
namespace cann_crypto::sm2::private_batch {
namespace {
struct Reader {
    const uint8_t* bytes;
    uint8_t GetValue(uint32_t at) const { return bytes[at]; }
    uint32_t Word(uint32_t at) const
    {
        uint32_t value;
        if (memcpy_s(&value, sizeof(value), bytes + at, sizeof(value)) != EOK)
            throw std::runtime_error("model record copy");
        return value;
    }
};
struct Writer {
    uint8_t* out;
    void Bytes(uint32_t at, const volatile uint8_t* in, uint32_t length)
    {
        for (uint32_t j = 0; j < length; ++j)
            out[at + j] = in[j];
    }
};
} // namespace
int32_t Launch(
    uint32_t operation, const void* records, const void* bytes, void* output, void* results, const void* nonces,
    uint32_t count, uint32_t blobBytes, uint32_t stride, uint32_t round, void*) noexcept
{
    auto* result = static_cast<CannCryptoSm2Result*>(results);
    Reader input{static_cast<const uint8_t*>(records)}, blob{static_cast<const uint8_t*>(bytes)},
        nonce{static_cast<const uint8_t*>(nonces)};
    Writer writer{static_cast<uint8_t*>(output)};
    for (uint32_t row = 0; row < count; ++row) {
        if (round && result[row].status != RETRY)
            continue;
        uint32_t length = 0;
        const auto status =
            operation < 2 ? ProcessSign(input, blob, nonce, writer, row, blobBytes, stride, operation, length) :
                            ProcessCipher(input, blob, nonce, writer, row, blobBytes, stride, operation == 2, length);
        result[row] = {};
        result[row].status = status;
        result[row].length = length;
    }
    return 0;
}
} // namespace cann_crypto::sm2::private_batch
