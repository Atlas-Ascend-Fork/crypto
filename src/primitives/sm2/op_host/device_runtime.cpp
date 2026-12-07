/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <exception>
#include "../batch_internal.h"
#include <acl/acl.h>
#include <algorithm>
#include <cstring>
#include <new>
#include <vector>
namespace cann_crypto::sm2::private_batch {
namespace {
constexpr uint32_t RETRY = 0x80000000U;
template <class T>
struct SecretVector {
    std::vector<T> value;
    explicit SecretVector(size_t count = 0) : value(count) {}
    ~SecretVector() { Wipe(value.data(), value.size() * sizeof(T)); }
};
struct Buffer {
    void* data = nullptr;
    size_t bytes = 0;
    bool secret = false;
    bool Allocate(size_t size, bool sensitive)
    {
        bytes = std::max(size_t(32), size);
        secret = sensitive;
        return aclrtMalloc(&data, bytes, ACL_MEM_MALLOC_NORMAL_ONLY) == ACL_SUCCESS;
    }
    bool Release()
    {
        if (!data)
            return true;
        bool ok = true;
        if (secret)
            ok = aclrtMemset(data, bytes, 0, bytes) == ACL_SUCCESS;
        if (aclrtFree(data) != ACL_SUCCESS)
            ok = false;
        data = nullptr;
        return ok;
    }
    ~Buffer() { Release(); }
};
bool Copy(void* out, size_t capacity, const void* in, size_t bytes, aclrtMemcpyKind kind)
{
    return bytes == 0 || aclrtMemcpy(out, capacity, in, bytes, kind) == ACL_SUCCESS;
}
bool ValidSuccessLength(Operation operation, uint32_t length)
{
    if (operation == Operation::SignDigest || operation == Operation::SignMessage)
        return length == 64;
    if (operation == Operation::Encrypt)
        return length >= 98;
    return length != 0;
}

bool CheckRoundResults(
    const std::vector<CannCryptoSm2Result>& results, Operation operation, bool needsEntropy, uint64_t stride,
    bool& retry)
{
    retry = false;
    for (const auto& result : results) {
        for (uint32_t word : result.reserved)
            if (word)
                return false;
        if (result.status == RETRY) {
            if (!needsEntropy)
                return false;
            retry = true;
        } else if (
            result.status > CANN_CRYPTO_SM2_STATUS_CRYPTO_FAILURE || result.length > stride ||
            (result.status && result.length))
            return false;
        else if (result.status == CANN_CRYPTO_SM2_STATUS_OK && !ValidSuccessLength(operation, result.length))
            return false;
    }
    return true;
}

int32_t RunRounds(
    const BatchRequest& request, Operation operation, const Buffer& nonceBuffer, const Buffer& statusBuffer,
    SecretVector<uint8_t>& nonces, std::vector<CannCryptoSm2Result>& results)
{
    const auto count = results.size();
    const bool needsEntropy = operation != Operation::Decrypt;
    bool retry = true;
    for (uint32_t round = 0; round < 8 && retry; ++round) {
        if (needsEntropy && !FillNonces(nonces.value.data(), count))
            return CANN_CRYPTO_SM2_RUNTIME_FAILURE;
        if (!Copy(
                nonceBuffer.data, nonceBuffer.bytes, nonces.value.data(), nonces.value.size(),
                ACL_MEMCPY_HOST_TO_DEVICE))
            return CANN_CRYPTO_SM2_RUNTIME_FAILURE;
        Wipe(nonces.value.data(), nonces.value.size());
        const auto error = Launch(
            static_cast<uint32_t>(operation), request.records, request.bytes, request.output, statusBuffer.data,
            nonceBuffer.data, static_cast<uint32_t>(count), static_cast<uint32_t>(request.blobBytes),
            static_cast<uint32_t>(request.outputStride), round, request.stream);
        if (error != 0)
            return error;
        if (!Copy(
                results.data(), count * sizeof(results[0]), statusBuffer.data, count * sizeof(results[0]),
                ACL_MEMCPY_DEVICE_TO_HOST))
            return CANN_CRYPTO_SM2_RUNTIME_FAILURE;
        if (!CheckRoundResults(results, operation, needsEntropy, request.outputStride, retry))
            return CANN_CRYPTO_SM2_RUNTIME_FAILURE;
    }
    return CANN_CRYPTO_SM2_SUCCESS;
}
} // namespace
int32_t RunDevice(const cann_crypto::sm2::private_batch::BatchRequest& request, Operation operation) noexcept
{
    try {
        const size_t count = static_cast<size_t>(request.count);
        const bool needsEntropy = operation != Operation::Decrypt;
        Buffer nonceBuffer, statusBuffer;
        if (!nonceBuffer.Allocate(needsEntropy ? count * 32 : 32, true) ||
            !statusBuffer.Allocate(count * sizeof(CannCryptoSm2Result), false))
            return CANN_CRYPTO_SM2_ALLOCATION_FAILURE;
        SecretVector<uint8_t> nonces(needsEntropy ? count * 32 : 0);
        std::vector<CannCryptoSm2Result> results(count);
        for (auto& result : results)
            result.status = 0xA5A5A5A5U;
        if (!Copy(
                statusBuffer.data, statusBuffer.bytes, results.data(), count * sizeof(results[0]),
                ACL_MEMCPY_HOST_TO_DEVICE))
            return CANN_CRYPTO_SM2_RUNTIME_FAILURE;
        const auto dispatched = RunRounds(request, operation, nonceBuffer, statusBuffer, nonces, results);
        if (dispatched != CANN_CRYPTO_SM2_SUCCESS)
            return dispatched;
        for (auto& result : results)
            if (result.status == RETRY) {
                result.status = CANN_CRYPTO_SM2_STATUS_CRYPTO_FAILURE;
                result.length = 0;
            }
        if (!nonceBuffer.Release() || !statusBuffer.Release())
            return CANN_CRYPTO_SM2_RUNTIME_FAILURE;
        return Copy(
                   request.results, count * sizeof(results[0]), results.data(), count * sizeof(results[0]),
                   ACL_MEMCPY_HOST_TO_DEVICE) ?
                   0 :
                   CANN_CRYPTO_SM2_RUNTIME_FAILURE;
    } catch (const std::bad_alloc&) {
        return CANN_CRYPTO_SM2_ALLOCATION_FAILURE;
    } catch (const std::exception&) {
        return CANN_CRYPTO_SM2_RUNTIME_FAILURE;
    }
}
} // namespace cann_crypto::sm2::private_batch
