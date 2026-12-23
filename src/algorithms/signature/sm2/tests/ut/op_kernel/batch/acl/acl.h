/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once
// Functional test-only ACL adapter. Never linked into production.
#include <stdexcept>
#include <securec.h>
#include <exception>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
using aclError = int;
constexpr int ACL_SUCCESS = 0;
constexpr int ACL_MEM_MALLOC_NORMAL_ONLY = 0;
enum aclrtMemcpyKind { ACL_MEMCPY_HOST_TO_DEVICE, ACL_MEMCPY_DEVICE_TO_HOST };
inline thread_local bool sm2ModelFailCopy = false;
inline int aclrtMalloc(void** p, size_t n, int)
{
    try {
        *p = ::operator new(n, std::align_val_t(32));
        return 0;
    } catch (const std::bad_alloc&) {
        return 1;
    }
}
inline int aclrtFree(void* p)
{
    ::operator delete(p, std::align_val_t(32));
    return 0;
}
inline int aclrtMemcpy(void* dst, size_t cap, const void* src, size_t n, aclrtMemcpyKind)
{
    if (sm2ModelFailCopy) {
        sm2ModelFailCopy = false;
        return 1;
    }
    if (n > cap)
        return 1;
    return memcpy_s(dst, cap, src, n) == EOK ? 0 : 1;
}
inline int aclrtMemset(void* p, size_t cap, int v, size_t n)
{
    if (n > cap)
        return 1;
    return memset_s(p, cap, v, n) == EOK ? 0 : 1;
}
