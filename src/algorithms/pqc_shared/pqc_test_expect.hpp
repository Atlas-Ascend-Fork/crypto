/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_PQC_TEST_EXPECT_HPP
#define CANN_CRYPTO_PQC_TEST_EXPECT_HPP

#include <cstdio>
#include <string>

/* 主机/设备测试共用的失败计数与断言。失败只累加，不立刻退出，便于一次跑完所有检查。 */
inline int g_pqcTestFailures = 0;

inline void PqcTestExpect(bool cond, const char* msg)
{
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        g_pqcTestFailures += 1;
    }
}

inline void PqcTestExpect(bool cond, const std::string& msg) { PqcTestExpect(cond, msg.c_str()); }

inline int PqcTestFailureCount() { return g_pqcTestFailures; }

inline void PqcTestResetFailures() { g_pqcTestFailures = 0; }

#endif /* CANN_CRYPTO_PQC_TEST_EXPECT_HPP */
