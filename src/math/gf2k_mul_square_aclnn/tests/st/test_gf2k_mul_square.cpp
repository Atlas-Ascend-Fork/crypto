/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "aclnn_gf2k_mul_square.h"
#include "reference.h"

namespace {

using Gf2kMulSquareRef::Bytes;
using Gf2kMulSquareRef::Gf2kBatchEval;

struct DeviceTensor {
    void* devPtr = nullptr;
    aclTensor* tensor = nullptr;
};

void DestroyDeviceTensor(DeviceTensor& dt)
{
    if (dt.tensor != nullptr) {
        (void)aclDestroyTensor(dt.tensor);
        dt.tensor = nullptr;
    }
    if (dt.devPtr != nullptr) {
        (void)aclrtFree(dt.devPtr);
        dt.devPtr = nullptr;
    }
}

bool CreateDeviceTensor(const Bytes& hostData, int64_t rows, int64_t cols, DeviceTensor& out)
{
    const size_t nBytes = hostData.size();
    if (aclrtMalloc(&out.devPtr, nBytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        return false;
    }
    if (aclrtMemcpy(out.devPtr, nBytes, hostData.data(), nBytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
        DestroyDeviceTensor(out);
        return false;
    }
    const std::vector<int64_t> shape{rows, cols};
    const std::vector<int64_t> strides{cols, 1};
    out.tensor = aclCreateTensor(
        shape.data(), shape.size(), ACL_UINT8, strides.data(), 0, ACL_FORMAT_ND, shape.data(), shape.size(),
        out.devPtr);
    if (out.tensor == nullptr) {
        DestroyDeviceTensor(out);
        return false;
    }
    return true;
}

Bytes FillPattern(size_t nBytes, uint32_t seed)
{
    Bytes buf(nBytes, 0U);
    uint32_t s = seed;
    for (size_t i = 0U; i < nBytes; ++i) {
        s = s * 1664525U + 1013904223U;
        buf[i] = static_cast<uint8_t>((s >> 16U) ^ i);
    }
    return buf;
}

bool LaunchAclnnOp(
    aclrtStream stream, const DeviceTensor& devA, const DeviceTensor& devB, const DeviceTensor& devC, int64_t kBits,
    std::string opName, Bytes& hostC)
{
    uint64_t wsSize = 0ULL;
    aclOpExecutor* executor = nullptr;
    if (aclnnGf2kMulSquareGetWorkspaceSize(
            devA.tensor, devB.tensor, kBits, opName.data(), devC.tensor, &wsSize, &executor) != ACL_SUCCESS) {
        return false;
    }
    void* workspace = nullptr;
    if (wsSize > 0ULL && aclrtMalloc(&workspace, wsSize, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        return false;
    }
    bool ok =
        (aclnnGf2kMulSquare(workspace, wsSize, executor, stream) == ACL_SUCCESS) &&
        (aclrtSynchronizeStream(stream) == ACL_SUCCESS) &&
        (aclrtMemcpy(hostC.data(), hostC.size(), devC.devPtr, hostC.size(), ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS);
    if (workspace != nullptr) {
        (void)aclrtFree(workspace);
    }
    return ok;
}

bool ExecuteAndCompare(
    aclrtStream stream, const Bytes& hostA, const Bytes& hostB, const Bytes& expected, int64_t rows, int64_t kBits,
    const char* opName)
{
    const int64_t cols = kBits >> 3;
    DeviceTensor devA{};
    DeviceTensor devB{};
    DeviceTensor devC{};
    Bytes hostC(expected.size(), 0U);
    bool ok = CreateDeviceTensor(hostA, rows, cols, devA) && CreateDeviceTensor(hostB, rows, cols, devB) &&
              CreateDeviceTensor(hostC, rows, cols, devC);
    if (ok) {
        ok = LaunchAclnnOp(stream, devA, devB, devC, kBits, opName, hostC);
    }
    DestroyDeviceTensor(devA);
    DestroyDeviceTensor(devB);
    DestroyDeviceTensor(devC);
    return ok && (hostC == expected);
}

bool RunModeCases(aclrtStream stream, int64_t kBits, const char* opName, uint32_t& passed)
{
    const int64_t rowList[4] = {1, 33, 192, 4096};
    const bool isSq = (opName[0] == 's');
    for (int64_t rows : rowList) {
        const size_t nBytes = static_cast<size_t>(rows) * static_cast<size_t>(kBits >> 3);
        const Bytes hostA = FillPattern(nBytes, 0x12345U + passed);
        const Bytes hostB = FillPattern(nBytes, 0x6789AU + passed);
        const Bytes expected = Gf2kBatchEval(hostA, hostB, static_cast<size_t>(rows), kBits, isSq);
        if (!ExecuteAndCompare(stream, hostA, hostB, expected, rows, kBits, opName)) {
            std::cerr << "Device ST failed: k=" << kBits << " op=" << opName << " rows=" << rows << '\n';
            return false;
        }
        ++passed;
    }
    return true;
}

bool RunAllCases(aclrtStream stream)
{
    const int64_t kList[2] = {8, 128};
    const char* opList[2] = {"mul", "square"};
    uint32_t passed = 0U;

    for (int64_t kBits : kList) {
        for (const char* opName : opList) {
            if (!RunModeCases(stream, kBits, opName, passed)) {
                return false;
            }
        }
    }
    std::cout << "Device ST passed " << passed << " cases.\n";
    return true;
}

} // namespace

int main()
{
    if (aclInit(nullptr) != ACL_SUCCESS || aclrtSetDevice(0) != ACL_SUCCESS) {
        std::cerr << "Failed to initialize Ascend runtime.\n";
        return 1;
    }
    aclrtStream stream = nullptr;
    bool ok = (aclrtCreateStream(&stream) == ACL_SUCCESS) && RunAllCases(stream);
    if (stream != nullptr) {
        (void)aclrtDestroyStream(stream);
    }
    (void)aclrtResetDevice(0);
    (void)aclFinalize();
    return ok ? 0 : 1;
}
