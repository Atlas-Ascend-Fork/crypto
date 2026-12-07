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
#include <stdint.h>

#if defined(__GNUC__) || defined(__clang__)
#define CANN_CRYPTO_SM4_API __attribute__((visibility("default")))
#else
#define CANN_CRYPTO_SM4_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define CANN_CRYPTO_SM4_SUCCESS 0
#define CANN_CRYPTO_SM4_BAD_ARGUMENT 1
#define CANN_CRYPTO_SM4_NOT_SUPPORTED 2
#define CANN_CRYPTO_SM4_RUNTIME_FAILURE 3
#define CANN_CRYPTO_SM4_COUNTER_OVERFLOW 4
#define CANN_CRYPTO_SM4_INPUT_TOO_LONG 5

#define CANN_CRYPTO_SM4_ABI_VERSION 1U
#define CANN_CRYPTO_SM4_KEY_BYTES 16U
#define CANN_CRYPTO_SM4_BLOCK_BYTES 16U
#define CANN_CRYPTO_SM4_ALIGNMENT 32U
#define CANN_CRYPTO_SM4_MAX_BYTES UINT32_C(4294967264)

#define CANN_CRYPTO_SM4_ECB 0U
#define CANN_CRYPTO_SM4_CBC 1U
#define CANN_CRYPTO_SM4_CFB128 2U
#define CANN_CRYPTO_SM4_OFB 3U
#define CANN_CRYPTO_SM4_CTR 4U

/* Host metadata for a batch of independent equal-length messages. All
 * pointer fields refer to device memory. Each row has a raw 16-byte key.
 * Repeat the key bytes across rows when using one key for the whole batch.
 * Each row except ECB has a 16-byte IV or counter. Pass NULL for the ECB IV.
 * IVs and keys are packed and read-only.
 *
 * input and output bases are 32-byte aligned. The row stride is messageBytes
 * rounded up to 32. Only payload bytes are read. Successful rows have a zeroed
 * output alignment tail. outputCapacity is the total writable size in bytes.
 * Each writable range must be disjoint from all other ranges. Buffers must
 * remain valid until return; read-only buffers must also remain unchanged.
 *
 * status is an aligned array of batchSize int32_t values in device memory.
 * The return value reports argument or runtime errors for the entire call.
 * After a successful return, only rows with status SUCCESS contain output.
 * COUNTER_OVERFLOW leaves the entire output row untouched. On a runtime error
 * disregard all results. The library owns no GM buffers and makes no
 * host/device data copies. Calls complete synchronously on the ACL stream.
 *
 * A zero batchSize is a no-op. For empty messages, key, IV, input and output
 * may be null; a nonempty batch still requires status and stream. ECB and
 * CBC take complete blocks without padding. CTR uses a 128-bit big-endian
 * counter. The caller is responsible for IV and counter selection.
 * These modes provide no authentication. The caller owns and must clear
 * sensitive GM buffers when no longer needed. Kernel-local key, expanded
 * key and payload buffers are cleared on normal execution; device aborts
 * can prevent that cleanup.
 */
typedef struct CannCryptoSm4Batch {
    uint32_t mode;
    uint32_t batchSize;
    uint64_t messageBytes;
    const uint8_t* keys;
    const uint8_t* ivs;
    const uint8_t* input;
    uint8_t* output;
    uint64_t outputCapacity;
    int32_t* status;
} CannCryptoSm4Batch;

/* Map the C source API to ABI 1 symbols. Mixing this header with an
 * older experimental library must fail when linking. */
#define CannCryptoSm4EncryptBatchDevice CannCryptoSm4EncryptBatchDeviceV1
#define CannCryptoSm4DecryptBatchDevice CannCryptoSm4DecryptBatchDeviceV1
CANN_CRYPTO_SM4_API int32_t CannCryptoSm4EncryptBatchDeviceV1(const CannCryptoSm4Batch* batch, void* stream);
CANN_CRYPTO_SM4_API int32_t CannCryptoSm4DecryptBatchDeviceV1(const CannCryptoSm4Batch* batch, void* stream);

#ifdef __cplusplus
}
#endif
