/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef CANN_CRYPTO_SM2_H
#define CANN_CRYPTO_SM2_H
#include <stdint.h>
#if defined(_WIN32)
#if defined(CANN_CRYPTO_SM2_BUILDING)
#define CANN_CRYPTO_SM2_API __declspec(dllexport)
#else
#define CANN_CRYPTO_SM2_API __declspec(dllimport)
#endif
#else
#define CANN_CRYPTO_SM2_API __attribute__((visibility("default")))
#endif
#ifdef __cplusplus
extern "C" {
#endif

#define CANN_CRYPTO_SM2_VERSION 3U
#define CANN_CRYPTO_SM2_DIGEST 0U
#define CANN_CRYPTO_SM2_MESSAGE 1U
#define CANN_CRYPTO_SM2_MAX_BATCH_COUNT 19173961U

/* Whole-call errors. Argument errors preserve all output. After a runtime
 * failure discard ALL device output. CPU-assisted output is committed only
 * after successful completion, and is preserved on every whole-call error. */
#define CANN_CRYPTO_SM2_SUCCESS 0
#define CANN_CRYPTO_SM2_BAD_ARGUMENT 1
#define CANN_CRYPTO_SM2_UNSUPPORTED_VERSION 2 /* Reserved: ABI v3 uses SONAME isolation. */
#define CANN_CRYPTO_SM2_NOT_SUPPORTED 3
#define CANN_CRYPTO_SM2_ALLOCATION_FAILURE 4
#define CANN_CRYPTO_SM2_RUNTIME_FAILURE 5
#define CANN_CRYPTO_SM2_BATCH_TOO_LARGE 6

/* Common per-record results. A rejected row never prevents other rows from
 * executing. A failed signing/encryption/decryption row has length=0 and
 * preserves its output slot. Verification always has length=0. */
#define CANN_CRYPTO_SM2_STATUS_OK 0U
#define CANN_CRYPTO_SM2_STATUS_INVALID_KEY 1U
#define CANN_CRYPTO_SM2_STATUS_INVALID_PUBLIC_KEY 2U
#define CANN_CRYPTO_SM2_STATUS_INVALID_INPUT 3U
#define CANN_CRYPTO_SM2_STATUS_ID_TOO_LONG 4U
#define CANN_CRYPTO_SM2_STATUS_INPUT_TOO_LONG 5U
#define CANN_CRYPTO_SM2_STATUS_BUFFER_TOO_SMALL 6U
#define CANN_CRYPTO_SM2_STATUS_AUTHENTICATION_FAILED 7U
#define CANN_CRYPTO_SM2_STATUS_CRYPTO_FAILURE 8U
#define CANN_CRYPTO_SM2_STATUS_INVALID_SIGNATURE 9U

/* All integer byte arrays are big endian; metadata uses the little-endian
 * 64-bit host/device ABI. Initialize records to zero before filling them.
 * DIGEST is e=SM3(ZA||M), used directly without hashing again. MESSAGE uses
 * explicit ID/message slices in the blob; empty ID differs from the standard
 * default ID (16 bytes "1234567812345678"). ID limit=8191 bytes.
 * Empty messages are allowed; plaintext for encryption must be nonempty.
 * Only the mode-selected union member is read. MESSAGE reserved words must be
 * zero; DIGEST has no reserved words. No backend selector or initializer. */
typedef struct CannCryptoSm2Slice {
    uint32_t offset, length;
} CannCryptoSm2Slice;
typedef struct CannCryptoSm2MessageInput {
    CannCryptoSm2Slice id, message;
    uint32_t reserved[4];
} CannCryptoSm2MessageInput;
typedef union CannCryptoSm2Data {
    uint8_t digest[32];
    CannCryptoSm2MessageInput message;
} CannCryptoSm2Data;
typedef struct CannCryptoSm2VerifyInput {
    uint8_t publicKey[64]; /* x||y, no 04 prefix */
    uint8_t signature[64]; /* r||s, no DER */
    CannCryptoSm2Data input;
} CannCryptoSm2VerifyInput;
typedef struct CannCryptoSm2SignInput {
    uint8_t privateKey[32]; /* 1..n-2; MESSAGE derives the public key on NPU */
    CannCryptoSm2Data input;
} CannCryptoSm2SignInput;
typedef struct CannCryptoSm2EncryptInput {
    uint8_t publicKey[64];
    CannCryptoSm2Slice plaintext;
    uint32_t reserved[6]; /* zero */
} CannCryptoSm2EncryptInput;
typedef struct CannCryptoSm2DecryptInput {
    uint8_t privateKey[32]; /* 1..n-1 */
    CannCryptoSm2Slice ciphertext;
    uint32_t reserved[6]; /* zero */
} CannCryptoSm2DecryptInput;

/* These three descriptors are ALWAYS HOST memory; data locations are below.
 * Sizes are byte capacities; Results.capacity counts records. const descriptor
 * pointers do not make the pointed-to output storage read-only. */
typedef struct CannCryptoSm2Blob {
    const uint8_t* data;
    uint64_t size;
} CannCryptoSm2Blob;
typedef struct CannCryptoSm2Output {
    uint8_t* data;
    uint64_t size, stride;
} CannCryptoSm2Output;
typedef struct CannCryptoSm2Result {
    uint32_t status, length;
    uint32_t reserved[6];
} CannCryptoSm2Result;
typedef struct CannCryptoSm2Results {
    CannCryptoSm2Result* data;
    uint64_t capacity;
} CannCryptoSm2Results;

/* Device entry points: inputs, blob->data, output->data and results->data are
 * DEVICE storage. CPU-assisted verification uses HOST inputs/blob/results,
 * CPU ZA/SM3, NPU full public-key validation ([n]P included) and curve work,
 * then CPU batch inverse/final decision. Both return only final row status.
 * Device verification hashes, validates and finishes on NPU. Internal scratch,
 * public G tables and nonce/status transfers remain library-owned.
 *
 * mode is DIGEST/MESSAGE for sign/verify; ciphers have no mode parameter.
 * A nonempty call needs inputs, results and results->data, capacity>=count,
 * and a stream. MESSAGE/ciphers require a blob descriptor (data may be NULL
 * only when size=0); DIGEST permits blob=NULL. Supplied descriptors are checked.
 * Private operations also need output, size>=count*stride, stride>0 and a
 * multiple of 32. Device input/result/output bases must be 32-byte aligned;
 * blob data is byte aligned; CPU-assisted arrays need ordinary C alignment.
 * Each input/blob/output/active result range must fit UINT32_MAX bytes and
 * count<=MAX_BATCH_COUNT; internal workspace limits may be smaller.
 *
 * Slot i is output->data+i*stride. Sign emits 64-byte r||s; encryption emits
 * 04||C1.x||C1.y||C3||C2 (97+M bytes); decryption checks C1 and C3 BEFORE any
 * plaintext write. Successful writes may zero-pad the final 32-byte block.
 * Failed rows have length=0 and preserve their slots. Verify length is always
 * zero. Result reserved words are zero. No DER or in-place operation.
 *
 * All calls are synchronous. Caller owns ACL/current device/context/stream and
 * supplied buffers. Concurrent calls need independent streams and disjoint
 * writable ranges. Writable ranges must not overlap inputs/blob/each other/
 * HOST descriptors; inputs may share read-only data and remain immutable until
 * return. Caller ensures readable/writable memory and correct address spaces.
 * OS nonces are generated on host, uploaded and owned scratch is wiped; caller
 * clears its keys/plaintext. On runtime failure cleanup is best effort; no
 * device isolation or register-erasure guarantee is made. Error semantics above.
 *
 * count=0 checks mode (where present), then accepts NULL pointers/stream without
 * reading descriptors. CPU-only builds otherwise return NOT_SUPPORTED.
 * ABI v3 replaces v2: recompile against the matching header/library (SONAME 3).
 * There is no per-call version/size field, legacy alias or runtime ABI query. */
CANN_CRYPTO_SM2_API int32_t CannCryptoSm2VerifyDevice(
    const CannCryptoSm2VerifyInput* inputs, uint32_t count, uint32_t mode, const CannCryptoSm2Blob* blob,
    const CannCryptoSm2Results* results, void* stream);
CANN_CRYPTO_SM2_API int32_t CannCryptoSm2VerifyCpuAssisted(
    const CannCryptoSm2VerifyInput* inputs, uint32_t count, uint32_t mode, const CannCryptoSm2Blob* blob,
    const CannCryptoSm2Results* results, void* stream);
CANN_CRYPTO_SM2_API int32_t CannCryptoSm2SignBatchDevice(
    const CannCryptoSm2SignInput* inputs, uint32_t count, uint32_t mode, const CannCryptoSm2Blob* blob,
    const CannCryptoSm2Output* output, const CannCryptoSm2Results* results, void* stream);
CANN_CRYPTO_SM2_API int32_t CannCryptoSm2EncryptBatchDevice(
    const CannCryptoSm2EncryptInput* inputs, uint32_t count, const CannCryptoSm2Blob* blob,
    const CannCryptoSm2Output* output, const CannCryptoSm2Results* results, void* stream);
CANN_CRYPTO_SM2_API int32_t CannCryptoSm2DecryptBatchDevice(
    const CannCryptoSm2DecryptInput* inputs, uint32_t count, const CannCryptoSm2Blob* blob,
    const CannCryptoSm2Output* output, const CannCryptoSm2Results* results, void* stream);
#ifdef __cplusplus
}
#endif
#endif
