/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef CANN_SM2_BATCH_TEST_BUFFERS_H
#define CANN_SM2_BATCH_TEST_BUFFERS_H
#include <acl/acl.h>
#include <algorithm>
#include <exception>
#include <thread>
#include <vector>
struct DeviceBuffer {
    void* p = nullptr;
    size_t size = 0;
    explicit DeviceBuffer(size_t n) : size(std::max(size_t(32), n))
    {
        private_oracle::Check(aclrtMalloc(&p, size, ACL_MEM_MALLOC_NORMAL_ONLY) == 0, "device allocation");
    }
    ~DeviceBuffer()
    {
        if (p)
            aclrtFree(p);
    }
    void Put(const void* data, size_t n)
    {
        private_oracle::Check(n <= size && aclrtMemcpy(p, size, data, n, ACL_MEMCPY_HOST_TO_DEVICE) == 0, "H2D");
    }
    void Get(void* data, size_t n)
    {
        private_oracle::Check(n <= size && aclrtMemcpy(data, n, p, n, ACL_MEMCPY_DEVICE_TO_HOST) == 0, "D2H");
    }
};
#if defined(SM2_BATCH_MODEL)
// The failure is injected before submission. This does not promise output
// preservation after an arbitrary device runtime failure.
template <class Call>
inline void FailFirstCopyPreserves(Call call, DeviceBuffer& output, DeviceBuffer& results)
{
    const std::vector<uint8_t> beforeOutput(output.size, 0xA5), beforeResults(results.size, 0xA5);
    output.Put(beforeOutput.data(), beforeOutput.size());
    results.Put(beforeResults.data(), beforeResults.size());
    sm2ModelFailCopy = true;
    private_oracle::Check(
        call() == CANN_CRYPTO_SM2_RUNTIME_FAILURE && !sm2ModelFailCopy, "injected pre-submission transfer failure");
    std::vector<uint8_t> afterOutput(output.size), afterResults(results.size);
    output.Get(afterOutput.data(), afterOutput.size());
    results.Get(afterResults.data(), afterResults.size());
    private_oracle::Check(
        afterOutput == beforeOutput && afterResults == beforeResults,
        "pre-submission failure publishes no device output");
}
#endif
inline void TwoStreams(void (*job)(void*))
{
    std::exception_ptr errors[2]{};
    std::thread threads[2];
    for (unsigned i = 0; i < 2; ++i)
        threads[i] = std::thread([&, i] {
            try {
#if defined(SM2_BATCH_MODEL)
                job(reinterpret_cast<void*>(uintptr_t(i + 1)));
#else
                private_oracle::Check(aclrtSetDevice(0) == 0, "thread device");
                aclrtStream stream = nullptr;
                private_oracle::Check(aclrtCreateStream(&stream) == 0, "thread stream");
                try {
                    job(stream);
                } catch (const std::exception&) {
                    aclrtDestroyStream(stream);
                    throw;
                }
                private_oracle::Check(aclrtDestroyStream(stream) == 0, "thread stream cleanup");
#endif
            } catch (const std::exception&) {
                errors[i] = std::current_exception();
            }
        });
    for (auto& thread : threads)
        thread.join();
    for (const auto& error : errors)
        if (error)
            std::rethrow_exception(error);
}
#endif
