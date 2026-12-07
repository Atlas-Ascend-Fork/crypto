/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cann_crypto/sm2.h>
#include <stdio.h>
#include <string.h>

_Static_assert(sizeof(CannCryptoSm2VerifyInput) == 160, "C verify ABI");
_Static_assert(sizeof(CannCryptoSm2SignInput) == 64, "C sign ABI");
_Static_assert(sizeof(CannCryptoSm2EncryptInput) == 96, "C encrypt ABI");
_Static_assert(sizeof(CannCryptoSm2DecryptInput) == 64, "C decrypt ABI");
_Static_assert(
    sizeof(CannCryptoSm2Result) == 32 && sizeof(CannCryptoSm2Blob) == 16 && sizeof(CannCryptoSm2Output) == 24 &&
        sizeof(CannCryptoSm2Results) == 16,
    "C buffer ABI");
#if defined(SM2_EXAMPLE_NPU)
#include <securec.h>
#include <acl/acl_rt.h>
/* Public demonstration key d=1, P=G. Never use this key for real data. */
static const uint8_t PUBLIC_KEY[64] = {0x32, 0xc4, 0xae, 0x2c, 0x1f, 0x19, 0x81, 0x19, 0x5f, 0x99, 0x04, 0x46, 0x6a,
                                       0x39, 0xc9, 0x94, 0x8f, 0xe3, 0x0b, 0xbf, 0xf2, 0x66, 0x0b, 0xe1, 0x71, 0x5a,
                                       0x45, 0x89, 0x33, 0x4c, 0x74, 0xc7, 0xbc, 0x37, 0x36, 0xa2, 0xf4, 0xf6, 0x77,
                                       0x9c, 0x59, 0xbd, 0xce, 0xe3, 0x6b, 0x69, 0x21, 0x53, 0xd0, 0xa9, 0x87, 0x7c,
                                       0xc6, 0x2a, 0x47, 0x40, 0x02, 0xdf, 0x32, 0xe5, 0x21, 0x39, 0xf0, 0xa0};
enum Operation { SIGN, VERIFY, ENCRYPT, DECRYPT };
/* Application transport only: not an installed library convenience API. */
static int DeviceCall(
    enum Operation op, const void* input, size_t inputBytes, const uint8_t* blob, size_t blobBytes, uint32_t mode,
    void* stream, uint8_t output[192], CannCryptoSm2Result* result)
{
    void *records = NULL, *bytes = NULL, *payload = NULL, *results = NULL;
    int error = 1;
    if (aclrtMalloc(&records, inputBytes, ACL_MEM_MALLOC_NORMAL_ONLY) ||
        aclrtMalloc(&bytes, blobBytes ? blobBytes : 32, ACL_MEM_MALLOC_NORMAL_ONLY) ||
        (op != VERIFY && aclrtMalloc(&payload, 192, ACL_MEM_MALLOC_NORMAL_ONLY)) ||
        aclrtMalloc(&results, sizeof(*result), ACL_MEM_MALLOC_NORMAL_ONLY))
        goto done;
    if (aclrtMemcpy(records, inputBytes, input, inputBytes, ACL_MEMCPY_HOST_TO_DEVICE) ||
        (blobBytes && aclrtMemcpy(bytes, blobBytes, blob, blobBytes, ACL_MEMCPY_HOST_TO_DEVICE)))
        goto done;
    {
        CannCryptoSm2Blob source = {(const uint8_t*)bytes, blobBytes};
        CannCryptoSm2Output sink = {(uint8_t*)payload, 192, 192};
        CannCryptoSm2Results answer = {(CannCryptoSm2Result*)results, 1};
        int32_t rc;
        switch (op) {
            case SIGN:
                rc = CannCryptoSm2SignBatchDevice(
                    (const CannCryptoSm2SignInput*)records, 1, mode, &source, &sink, &answer, stream);
                break;
            case VERIFY:
                rc = CannCryptoSm2VerifyDevice(
                    (const CannCryptoSm2VerifyInput*)records, 1, mode, &source, &answer, stream);
                break;
            case ENCRYPT:
                rc = CannCryptoSm2EncryptBatchDevice(
                    (const CannCryptoSm2EncryptInput*)records, 1, &source, &sink, &answer, stream);
                break;
            default:
                rc = CannCryptoSm2DecryptBatchDevice(
                    (const CannCryptoSm2DecryptInput*)records, 1, &source, &sink, &answer, stream);
                break;
        }
        if (rc || aclrtMemcpy(result, sizeof(*result), results, sizeof(*result), ACL_MEMCPY_DEVICE_TO_HOST))
            goto done;
        if (result->status || result->length > 192)
            goto done;
        if (op != VERIFY && aclrtMemcpy(output, 192, payload, result->length, ACL_MEMCPY_DEVICE_TO_HOST))
            goto done;
    }
    error = 0;
done:
    if (records) {
        if (aclrtMemset(records, inputBytes, 0, inputBytes))
            error = 1;
        if (aclrtFree(records))
            error = 1;
    }
    if (bytes) {
        if (aclrtMemset(bytes, blobBytes ? blobBytes : 32, 0, blobBytes ? blobBytes : 32))
            error = 1;
        if (aclrtFree(bytes))
            error = 1;
    }
    if (payload) {
        if (aclrtMemset(payload, 192, 0, 192))
            error = 1;
        if (aclrtFree(payload))
            error = 1;
    }
    if (results && aclrtFree(results))
        error = 1;
    return error;
}
static int RoundTrip(void* stream)
{
    const uint8_t blob[] = "1234567812345678message digest";
    CannCryptoSm2SignInput sign = {0};
    CannCryptoSm2VerifyInput verify = {0};
    CannCryptoSm2EncryptInput encrypt = {0};
    CannCryptoSm2DecryptInput decrypt = {0};
    CannCryptoSm2Result result = {0};
    uint8_t output[192] = {0}, ciphertext[192] = {0};
    size_t cipherBytes;
    int error = 1;
    sign.privateKey[31] = 1;
    sign.input.message.id.length = 16;
    sign.input.message.message.offset = 16;
    sign.input.message.message.length = sizeof(blob) - 1 - 16;
    if (DeviceCall(
            SIGN, &sign, sizeof(sign), blob, sizeof(blob) - 1, CANN_CRYPTO_SM2_MESSAGE, stream, output, &result) ||
        result.length != 64)
        goto cleanup;
    if (memset_s(sign.privateKey, sizeof(sign.privateKey), 0, sizeof(sign.privateKey)) != EOK)
        goto cleanup;
    if (memcpy_s(verify.publicKey, sizeof(verify.publicKey), PUBLIC_KEY, 64) != EOK)
        goto cleanup;
    if (memcpy_s(verify.signature, sizeof(verify.signature), output, 64) != EOK)
        goto cleanup;
    verify.input = sign.input;
    if (DeviceCall(
            VERIFY, &verify, sizeof(verify), blob, sizeof(blob) - 1, CANN_CRYPTO_SM2_MESSAGE, stream, output, &result))
        goto cleanup;
    {
        CannCryptoSm2Blob source = {blob, sizeof(blob) - 1};
        CannCryptoSm2Results answer = {&result, 1};
        if (CannCryptoSm2VerifyCpuAssisted(&verify, 1, CANN_CRYPTO_SM2_MESSAGE, &source, &answer, stream) ||
            result.status)
            goto cleanup;
    }
    if (memcpy_s(encrypt.publicKey, sizeof(encrypt.publicKey), PUBLIC_KEY, 64) != EOK)
        goto cleanup;
    encrypt.plaintext = sign.input.message.message;
    if (DeviceCall(ENCRYPT, &encrypt, sizeof(encrypt), blob, sizeof(blob) - 1, 0, stream, ciphertext, &result))
        goto cleanup;
    cipherBytes = result.length;
    decrypt.privateKey[31] = 1;
    decrypt.ciphertext.length = (uint32_t)cipherBytes;
    if (DeviceCall(DECRYPT, &decrypt, sizeof(decrypt), ciphertext, cipherBytes, 0, stream, output, &result))
        goto cleanup;
    if (memset_s(decrypt.privateKey, sizeof(decrypt.privateKey), 0, sizeof(decrypt.privateKey)) != EOK)
        goto cleanup;
    if (result.length != sizeof(blob) - 1 - 16 || memcmp(output, blob + 16, result.length))
        goto cleanup;
    if (memset_s(output, sizeof(output), 0, sizeof(output)) != EOK)
        goto cleanup;
    puts("SM2 ABI v3 five typed APIs: device sign/verify, CPU-assisted verify, device encrypt/decrypt");
    error = 0;
cleanup:
    if (memset_s(sign.privateKey, sizeof(sign.privateKey), 0, sizeof(sign.privateKey)) != EOK)
        error = 1;
    if (memset_s(decrypt.privateKey, sizeof(decrypt.privateKey), 0, sizeof(decrypt.privateKey)) != EOK)
        error = 1;
    if (memset_s(output, sizeof(output), 0, sizeof(output)) != EOK)
        error = 1;
    return error;
}
#endif
int main(int argc, char** argv)
{
    if (CannCryptoSm2VerifyDevice(NULL, 0, 0, NULL, NULL, NULL) ||
        CannCryptoSm2VerifyCpuAssisted(NULL, 0, 0, NULL, NULL, NULL) ||
        CannCryptoSm2SignBatchDevice(NULL, 0, 0, NULL, NULL, NULL, NULL) ||
        CannCryptoSm2EncryptBatchDevice(NULL, 0, NULL, NULL, NULL, NULL) ||
        CannCryptoSm2DecryptBatchDevice(NULL, 0, NULL, NULL, NULL, NULL))
        return 1;
    if (argc == 1) {
        puts("SM2 v3 installed C consumer: five empty calls accepted");
        return 0;
    }
#if defined(SM2_EXAMPLE_NPU)
    if (argc == 2 && strcmp(argv[1], "--npu") == 0) {
        int error = 1, set = 0;
        aclrtStream stream = NULL;
        if (aclInit(NULL))
            return 1;
        if (aclrtSetDevice(0) == ACL_SUCCESS) {
            set = 1;
            if (aclrtCreateStream(&stream) == ACL_SUCCESS)
                error = RoundTrip(stream);
        }
        if (stream && aclrtDestroyStream(stream))
            error = 1;
        if (set && aclrtResetDevice(0))
            error = 1;
        if (aclFinalize())
            error = 1;
        return error;
    }
#else
    (void)argv;
#endif
    fputs("usage: sm2_example [--npu]\n", stderr);
    return 1;
}
