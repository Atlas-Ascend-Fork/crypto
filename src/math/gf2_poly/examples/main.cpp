/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdio>
#include <vector>
#include "acl/acl.h"
#include "op_host/gf2_poly_internal.h"

namespace {
using namespace cann_crypto::gf2_poly;

struct DeviceMemGuard {
    void* ptr = nullptr;
    ~DeviceMemGuard()
    {
        if (ptr != nullptr) {
            (void)aclrtFree(ptr);
        }
    }
};

bool AllocAndUpload(DeviceMemGuard& dst, const std::vector<uint8_t>& hostData, size_t minAllocBytes = 0)
{
    const size_t allocBytes = hostData.size() > minAllocBytes ? hostData.size() : minAllocBytes;
    if (aclrtMalloc(&dst.ptr, allocBytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        return false;
    }
    if (hostData.empty()) {
        return true;
    }
    return aclrtMemcpy(dst.ptr, hostData.size(), hostData.data(), hostData.size(), ACL_MEMCPY_HOST_TO_DEVICE) ==
           ACL_SUCCESS;
}

int RunGhashBatchExample(aclrtStream stream)
{
    // Batch GF(2^128) GHASH polynomial multiplication modulo x^128 + x^7 + x^2 + x + 1.
    constexpr int64_t kBatch = 256;
    constexpr size_t kWidth = 16;
    std::vector<uint8_t> hostA(kBatch * kWidth);
    std::vector<uint8_t> hostB(kBatch * kWidth);
    std::vector<uint8_t> hostMod(kWidth + 1, 0U);
    hostMod[0] = 0x87U;
    hostMod[kWidth] = 1U;
    for (size_t i = 0; i < hostA.size(); ++i) {
        hostA[i] = static_cast<uint8_t>((i * 73U + 19U) & 0xFFU);
        hostB[i] = static_cast<uint8_t>((i * 131U + 57U) & 0xFFU);
    }

    std::vector<uint8_t> expected(kBatch * kWidth, 0U);
    std::vector<uint8_t> actual(kBatch * kWidth, 0U);
    Gf2PolyParams params{kBatch, 128, Gf2PolyMode::MulReduce, 0, hostMod.data(), hostMod.size()};
    if (ComputeGf2PolyReference(params, hostA.data(), hostB.data(), nullptr, hostMod.data(), expected.data()) !=
        Gf2PolyStatus::Success) {
        std::fprintf(stderr, "ComputeGf2PolyReference failed\n");
        return 1;
    }

    DeviceMemGuard devA;
    DeviceMemGuard devB;
    DeviceMemGuard devMod;
    DeviceMemGuard devY;
    if (!AllocAndUpload(devA, hostA) || !AllocAndUpload(devB, hostB) || !AllocAndUpload(devMod, hostMod, 32) ||
        !AllocAndUpload(devY, {}, actual.size())) {
        std::fprintf(stderr, "Device buffer setup failed\n");
        return 1;
    }

    Gf2PolyBuffers buffers{};
    buffers.a = Gf2PolyBuffer::ReadOnly(devA.ptr, hostA.size());
    buffers.b = Gf2PolyBuffer::ReadOnly(devB.ptr, hostB.size());
    buffers.modPoly = Gf2PolyBuffer::ReadOnly(devMod.ptr, hostMod.size());
    buffers.y = Gf2PolyBuffer::ReadWrite(devY.ptr, actual.size());

    const char* err = nullptr;
    if (LaunchGf2Poly(params, buffers, stream, &err) != Gf2PolyStatus::Success ||
        aclrtSynchronizeStream(stream) != ACL_SUCCESS ||
        aclrtMemcpy(actual.data(), actual.size(), devY.ptr, actual.size(), ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS ||
        actual != expected) {
        std::fprintf(stderr, "LaunchGf2Poly or verification failed: %s\n", err ? err : "mismatch");
        return 1;
    }
    std::printf(
        "[PASS] gf2_poly_kernellaunch_example verified %lld x GF(2^128) products.\n", static_cast<long long>(kBatch));
    return 0;
}

} // namespace

int main()
{
    if (aclInit(nullptr) != ACL_SUCCESS) {
        std::fprintf(stderr, "aclInit failed\n");
        return 1;
    }
    if (aclrtSetDevice(0) != ACL_SUCCESS) {
        std::fprintf(stderr, "aclrtSetDevice(0) failed\n");
        (void)aclFinalize();
        return 1;
    }
    aclrtStream stream = nullptr;
    if (aclrtCreateStream(&stream) != ACL_SUCCESS) {
        (void)aclrtResetDevice(0);
        (void)aclFinalize();
        return 1;
    }
    const int rc = RunGhashBatchExample(stream);
    (void)aclrtDestroyStream(stream);
    (void)aclrtResetDevice(0);
    (void)aclFinalize();
    return rc;
}
