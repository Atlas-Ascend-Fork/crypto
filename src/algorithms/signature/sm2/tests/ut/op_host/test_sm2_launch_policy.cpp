/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "op_host/sm2_launch_policy.h"
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>
namespace l = cann_crypto::sm2::layout;
void check(bool value)
{
    if (!value)
        std::abort();
}
int main()
{
    for (const char* text : {"auto", "0", "", "0000"}) {
        const auto r = l::ParseBlockRequest(text);
        check(r.valid && r.blocks == 0);
    }
    check(l::ParseBlockRequest(nullptr).valid);
    for (const char* text :
         {"a", "au", "aut", "Auto", "auto1", "-1", "+1", " 8", "8 ", "1x", "4294967296", "9999999999999999999999999"})
        check(!l::ParseBlockRequest(text).valid);
    check(l::ParseBlockRequest("4294967295").blocks == UINT32_MAX);
    std::mt19937 rng(910308);
    size_t cases = 0, visits = 0;
    // This checks the data-partition invariant, including tails, not just policy outputs.
    for (size_t trial = 0; trial < 1200; ++trial) {
        const uint32_t n = trial < 600 ? uint32_t(trial) : rng() % 65537;
        const uint32_t capacity = trial % 11 == 0 ? 0 : 1 + rng() % 512;
        const uint32_t requested = trial % 3 == 0 ? 0 : 1 + rng() % 1024;
        const uint32_t blocks = l::SelectBlockCount(n, capacity, requested);
        check(blocks <= n && blocks <= (capacity == 0 ? 8 : capacity));
        check((blocks == 0) == (n == 0));
        std::vector<unsigned char> seen(n, 0);
        for (uint32_t block = 0; block < blocks; ++block)
            for (uint32_t row = block; row < n; row += blocks) {
                check(seen[row] == 0);
                ++seen[row];
                ++visits;
            }
        for (const auto value : seen)
            check(value == 1);
        ++cases;
    }
    check(l::SelectBlockCount(SIZE_MAX, UINT32_MAX) == UINT32_MAX);
    check(l::SelectBlockCount(33, 40, 8) == 8);
    check(l::SelectBlockCount(33, 40) == 33);
    std::cout << "PASS seed=910308 partition_cases=" << cases << " exact_row_visits=" << visits << '\n';
}
