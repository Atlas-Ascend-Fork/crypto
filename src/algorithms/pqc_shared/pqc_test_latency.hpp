/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_PQC_TEST_LATENCY_HPP
#define CANN_CRYPTO_PQC_TEST_LATENCY_HPP

#include <algorithm>
#include <cstddef>
#include <vector>

/* 延迟样本的分位数。fraction 取 0.50/0.90/0.95，对应 median/p90/p95。 */
inline double PqcTestPercentileMs(std::vector<double> samples, double fraction)
{
    if (samples.empty()) {
        return -1.0;
    }
    std::sort(samples.begin(), samples.end());
    const size_t last = samples.size() - 1;
    const size_t index = static_cast<size_t>(fraction * static_cast<double>(last));
    return samples[index];
}

#endif /* CANN_CRYPTO_PQC_TEST_LATENCY_HPP */
