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
#include "aclnn_bit_plane_transform.h"
#include "reference.h"

namespace {

using BitPlaneTransformTest::Bytes;
using BitPlaneTransformTest::Inverse;
using BitPlaneTransformTest::MakePattern;
using BitPlaneTransformTest::Transpose;

struct DeviceBuffer {
    void* ptr = nullptr;
    aclTensor* tensor = nullptr;

    ~DeviceBuffer()
    {
        if (tensor != nullptr) {
            aclDestroyTensor(tensor);
        }
        if (ptr != nullptr) {
            aclrtFree(ptr);
        }
    }
};

bool CheckAcl(aclError status, const char* step)
{
    if (status == ACL_SUCCESS) {
        return true;
    }
    std::cerr << step << " failed with code " << status << '\n';
    return false;
}

bool CreateDeviceTensor(const std::vector<int64_t>& shape, const Bytes* initData, DeviceBuffer& buf)
{
    std::vector<int64_t> strides(shape.size(), 1);
    int64_t totalElems = 1;
    for (int i = static_cast<int>(shape.size()) - 1; i >= 0; --i) {
        strides[i] = totalElems;
        totalElems *= shape[i];
    }
    const size_t byteSize = static_cast<size_t>(totalElems);
    if (!CheckAcl(aclrtMalloc(&buf.ptr, byteSize, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc")) {
        return false;
    }
    if (initData != nullptr) {
        if (!CheckAcl(
                aclrtMemcpy(buf.ptr, byteSize, initData->data(), byteSize, ACL_MEMCPY_HOST_TO_DEVICE),
                "aclrtMemcpy H2D")) {
            return false;
        }
    }
    buf.tensor = aclCreateTensor(
        shape.data(), shape.size(), ACL_UINT8, strides.data(), 0, ACL_FORMAT_ND, shape.data(), shape.size(), buf.ptr);
    if (buf.tensor == nullptr) {
        std::cerr << "aclCreateTensor returned null\n";
        return false;
    }
    return true;
}

bool RunAclnnCall(
    aclrtStream stream, const DeviceBuffer& xBuf, const DeviceBuffer& yBuf, const std::string& direction, int64_t nAttr)
{
    std::vector<char> dirBuf(direction.begin(), direction.end());
    dirBuf.push_back('\0');
    uint64_t workspaceSize = 0U;
    aclOpExecutor* executor = nullptr;
    if (!CheckAcl(
            aclnnBitPlaneTransformGetWorkspaceSize(
                xBuf.tensor, dirBuf.data(), nAttr, yBuf.tensor, &workspaceSize, &executor),
            "aclnnBitPlaneTransformGetWorkspaceSize")) {
        return false;
    }
    void* workspace = nullptr;
    if (workspaceSize > 0U &&
        !CheckAcl(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc workspace")) {
        return false;
    }
    const aclError execStatus = aclnnBitPlaneTransform(workspace, workspaceSize, executor, stream);
    const aclError syncStatus = (execStatus == ACL_SUCCESS) ? aclrtSynchronizeStream(stream) : execStatus;
    if (workspace != nullptr) {
        aclrtFree(workspace);
    }
    return CheckAcl(execStatus, "aclnnBitPlaneTransform") && CheckAcl(syncStatus, "aclrtSynchronizeStream");
}

void InjectInverseTailNoise(Bytes& input, uint32_t nRows, uint32_t channels, uint32_t groups)
{
    if ((nRows & 31U) == 0U) {
        return;
    }
    const size_t lastGroupBase = static_cast<size_t>(groups - 1U) * channels * 32U;
    for (uint32_t q = 0U; q < 8U * channels; ++q) {
        for (uint32_t lane = nRows & 31U; lane < 32U; ++lane) {
            input[lastGroupBase + q * 4U + (lane >> 3U)] ^= static_cast<uint8_t>(1U << (lane & 7U));
        }
    }
}

struct CasePayload {
    Bytes input;
    Bytes expected;
    std::vector<int64_t> xShape;
    std::vector<int64_t> yShape;
};

CasePayload BuildCasePayload(uint32_t nRows, uint32_t channels, bool isInverse)
{
    const uint32_t groups = (nRows + 31U) / 32U;
    const Bytes rawRows = MakePattern(static_cast<size_t>(nRows) * channels, nRows * 17U + channels * 3U);
    CasePayload payload;
    if (isInverse) {
        payload.input = Transpose(rawRows, nRows, channels);
        InjectInverseTailNoise(payload.input, nRows, channels, groups);
        payload.expected = Inverse(payload.input, nRows, channels);
        payload.xShape = {groups, 8 * channels, 4};
        payload.yShape = {nRows, channels};
        return payload;
    }
    payload.input = rawRows;
    payload.expected = Transpose(rawRows, nRows, channels);
    payload.xShape = {nRows, channels};
    payload.yShape = {groups, 8 * channels, 4};
    return payload;
}

bool VerifyCase(aclrtStream stream, uint32_t nRows, uint32_t channels, bool isInverse)
{
    const CasePayload payload = BuildCasePayload(nRows, channels, isInverse);
    DeviceBuffer xBuf;
    DeviceBuffer yBuf;
    if (!CreateDeviceTensor(payload.xShape, &payload.input, xBuf) ||
        !CreateDeviceTensor(payload.yShape, nullptr, yBuf)) {
        return false;
    }
    const std::string dir = isInverse ? "inverse" : "transpose";
    const int64_t nAttr = isInverse ? static_cast<int64_t>(nRows) : -1;
    if (!RunAclnnCall(stream, xBuf, yBuf, dir, nAttr)) {
        return false;
    }

    Bytes actual(payload.expected.size(), 0U);
    if (!CheckAcl(
            aclrtMemcpy(actual.data(), actual.size(), yBuf.ptr, actual.size(), ACL_MEMCPY_DEVICE_TO_HOST),
            "aclrtMemcpy D2H")) {
        return false;
    }
    if (actual != payload.expected) {
        std::cerr << "Mismatch for dir=" << dir << " N=" << nRows << " C=" << channels << '\n';
        return false;
    }
    return true;
}

bool RunAllCases(aclrtStream stream)
{
    constexpr uint32_t kChannels[] = {1U, 4U, 8U, 16U, 32U};
    constexpr uint32_t kRows[] = {1U, 33U, 129U, 4096U, 65537U};
    uint32_t passed = 0U;
    for (uint32_t c : kChannels) {
        for (uint32_t n : kRows) {
            if (!VerifyCase(stream, n, c, false) || !VerifyCase(stream, n, c, true)) {
                return false;
            }
            passed += 2U;
        }
    }
    for (uint32_t n : {65535U, 168961U, 281601U, 1048576U}) {
        if (!VerifyCase(stream, n, 8U, false) || !VerifyCase(stream, n, 8U, true)) {
            return false;
        }
        passed += 2U;
    }
    std::cout << passed << " BitPlaneTransform device differential cases passed.\n";
    return true;
}

} // namespace

int main()
{
    if (!CheckAcl(aclInit(nullptr), "aclInit")) {
        return 1;
    }
    int rc = 1;
    aclrtStream stream = nullptr;
    if (CheckAcl(aclrtSetDevice(0), "aclrtSetDevice") && CheckAcl(aclrtCreateStream(&stream), "aclrtCreateStream")) {
        rc = RunAllCases(stream) ? 0 : 1;
    }
    if (stream != nullptr) {
        aclrtDestroyStream(stream);
    }
    aclrtResetDevice(0);
    aclFinalize();
    return rc;
}
