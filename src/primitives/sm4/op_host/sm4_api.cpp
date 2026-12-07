/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "../op_kernel/sm4_core.h"

namespace {
using namespace cann_crypto::sm4;

struct Range {
    uintptr_t begin = 0;
    uintptr_t end = 0;
};

bool MakeRange(const void* pointer, uint64_t size, Range& range)
{
    if (size == 0) {
        return true;
    }
    const auto address = reinterpret_cast<uintptr_t>(pointer);
    if (!pointer || size > UINTPTR_MAX - address) {
        return false;
    }
    range = {address, address + static_cast<uintptr_t>(size)};
    return true;
}

bool Overlaps(Range a, Range b) { return a.begin < b.end && b.begin < a.end; }

bool Disjoint(const Range (&reads)[3], const Range (&writes)[2])
{
    for (unsigned i = 0; i < 2; ++i) {
        for (const auto& read : reads) {
            if (Overlaps(writes[i], read))
                return false;
        }
        for (unsigned j = 0; j < i; ++j) {
            if (Overlaps(writes[i], writes[j]))
                return false;
        }
    }
    return true;
}

Operation GetOperation(uint32_t mode, bool decrypt)
{
    switch (mode) {
        case CANN_CRYPTO_SM4_ECB:
            return decrypt ? Operation::Decrypt : Operation::Encrypt;
        case CANN_CRYPTO_SM4_CBC:
            return decrypt ? Operation::CbcDecrypt : Operation::CbcEncrypt;
        case CANN_CRYPTO_SM4_CFB128:
            return decrypt ? Operation::CfbDecrypt : Operation::CfbEncrypt;
        case CANN_CRYPTO_SM4_OFB:
            return Operation::Ofb;
        default:
            return Operation::Ctr;
    }
}

bool ValidBuffers(const CannCryptoSm4Batch& batch, uint32_t size, uint32_t stride)
{
    const uint64_t rows = batch.batchSize;
    const uint64_t outputBytes = rows * stride;
    const uint64_t keyBytes = rows * CANN_CRYPTO_SM4_KEY_BYTES;
    const bool useKey = size != 0;
    const uint64_t perIv = batch.mode == CANN_CRYPTO_SM4_ECB ? 0U : CANN_CRYPTO_SM4_BLOCK_BYTES;
    const uint64_t inputBytes = size == 0 ? 0 : (rows - 1) * stride + size;
    Range reads[3]{}, writes[2]{};
    return MakeRange(batch.keys, useKey ? keyBytes : 0, reads[0]) &&
           MakeRange(batch.ivs, useKey ? rows * perIv : 0, reads[1]) && MakeRange(batch.input, inputBytes, reads[2]) &&
           MakeRange(batch.output, outputBytes, writes[0]) &&
           MakeRange(batch.status, rows * sizeof(int32_t), writes[1]) && reads[2].begin % DmaBytes == 0 &&
           writes[0].begin % DmaBytes == 0 && writes[1].begin % alignof(int32_t) == 0 && Disjoint(reads, writes);
}

int32_t Submit(const CannCryptoSm4Batch* batch, bool decrypt, void* stream)
{
    if (!batch || batch->mode > CANN_CRYPTO_SM4_CTR) {
        return CANN_CRYPTO_SM4_BAD_ARGUMENT;
    }
    if (batch->batchSize == 0) {
        return CANN_CRYPTO_SM4_SUCCESS;
    }

    constexpr uint64_t max = CANN_CRYPTO_SM4_MAX_BYTES;
    const auto op = GetOperation(batch->mode, decrypt);
    if (batch->messageBytes > max) {
        return CANN_CRYPTO_SM4_INPUT_TOO_LONG;
    }
    const uint64_t rows = batch->batchSize;
    const auto size = static_cast<uint32_t>(batch->messageBytes);
    const uint32_t stride = PaddedSize(size);
    const uint64_t outputBytes = rows * stride;
    const uint64_t keyBytes = rows * CANN_CRYPTO_SM4_KEY_BYTES;
    if (outputBytes > max || keyBytes > max) {
        return CANN_CRYPTO_SM4_INPUT_TOO_LONG;
    }
    if (!stream || batch->outputCapacity < outputBytes ||
        ((batch->mode == CANN_CRYPTO_SM4_ECB || IsCbc(op)) && size % CANN_CRYPTO_SM4_BLOCK_BYTES != 0)) {
        return CANN_CRYPTO_SM4_BAD_ARGUMENT;
    }

    if (!ValidBuffers(*batch, size, stride)) {
        return CANN_CRYPTO_SM4_BAD_ARGUMENT;
    }

#if defined(CANN_CRYPTO_SM4_HAS_NPU)
    return RunDevice({*batch, stride, op, stream});
#else
    return CANN_CRYPTO_SM4_NOT_SUPPORTED;
#endif
}
} // namespace

extern "C" {
int32_t CannCryptoSm4EncryptBatchDeviceV1(const CannCryptoSm4Batch* batch, void* stream)
{
    return Submit(batch, false, stream);
}

int32_t CannCryptoSm4DecryptBatchDeviceV1(const CannCryptoSm4Batch* batch, void* stream)
{
    return Submit(batch, true, stream);
}
}
