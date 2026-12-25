/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_PQC_TEST_ACL_HPP
#define CANN_CRYPTO_PQC_TEST_ACL_HPP

#include "acl/acl.h"
#include "pqc_test_expect.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

/* 设备侧测试共用的 ACL 分配与搬运。bytes==0 时仍申请 32 字节，避免空指针分配失败。 */
inline bool PqcTestAclAlloc(void** ptr, size_t bytes)
{
    const size_t request = bytes == 0 ? 32 : bytes;
    return aclrtMalloc(ptr, request, ACL_MEM_MALLOC_NORMAL_ONLY) == ACL_SUCCESS;
}

inline bool PqcTestAclUpload(void* dst, const std::vector<uint8_t>& src)
{
    if (src.empty()) {
        return true;
    }
    return aclrtMemcpy(dst, src.size(), src.data(), src.size(), ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS;
}

inline bool PqcTestAclDownload(std::vector<uint8_t>& dst, void* src)
{
    if (dst.empty()) {
        return true;
    }
    return aclrtMemcpy(dst.data(), dst.size(), src, dst.size(), ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS;
}

/* 初始化 ACL 设备 0 并创建流。失败时返回非 0，调用方直接作为进程退出码。 */
inline int PqcTestAclBegin(aclrtStream* stream)
{
    if (aclInit(nullptr) != ACL_SUCCESS || aclrtSetDevice(0) != ACL_SUCCESS) {
        std::fprintf(stderr, "ACL init failed\n");
        return 2;
    }
    if (aclrtCreateStream(stream) != ACL_SUCCESS) {
        std::fprintf(stderr, "stream create failed\n");
        return 2;
    }
    return 0;
}

inline void PqcTestAclEnd(aclrtStream stream)
{
    if (stream != nullptr) {
        (void)aclrtDestroyStream(stream);
    }
    (void)aclrtResetDevice(0);
    (void)aclFinalize();
}

inline void PqcTestAclFree(void* ptr)
{
    if (ptr != nullptr) {
        (void)aclrtFree(ptr);
    }
}

#endif /* CANN_CRYPTO_PQC_TEST_ACL_HPP */
