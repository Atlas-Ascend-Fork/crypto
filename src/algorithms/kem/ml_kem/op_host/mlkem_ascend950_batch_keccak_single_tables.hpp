/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * Keccak/SHAKE device helpers reused by the batch path.
 *
 * Provides permutation/sponge primitives for matrix sampling, noise PRF, and DSA hashes; may include single, dual-mask,
 * or vector-pipeline forms. This file is a building block and is not launched alone; matrix_batch / noise / flow
 * kernels call it.
 */
#pragma once
#include <array>
#include <cstdint>
namespace pqc_keccak_tables {
inline std::array<int32_t, 38 * 64> single()
{
    std::array<int32_t, 38 * 64> out{};
    constexpr uint32_t rho[25] = {0,  1,  62, 28, 27, 36, 44, 6,  55, 20, 3,  10, 43,
                                  25, 39, 41, 45, 15, 21, 8,  18, 2,  61, 56, 14};
    for (uint32_t lane = 0; lane < 25; ++lane) {
        uint32_t x = lane % 5, y = lane / 5, destination = y + 5 * ((2 * x + 3 * y) % 5), rotation = rho[lane];
        for (uint32_t half = 0; half < 2; ++half) {
            uint32_t i = 2 * lane + half, d = 2 * destination + half,
                     source = 2 * lane + (half ^ (rotation >= 32 ? 1U : 0U));
            for (uint32_t row = 1; row <= 4; ++row)
                out[(row - 1) * 64 + i] = int32_t((i + row * 10) % 50);
            out[4 * 64 + i] = int32_t(2 * ((x + 4) % 5) + half);
            out[5 * 64 + i] = int32_t(2 * ((x + 1) % 5) + half);
            out[6 * 64 + i] = int32_t(2 * ((x + 1) % 5) + (half ^ 1U));
            out[7 * 64 + d] = int32_t(source);
            out[8 * 64 + d] = int32_t(source ^ 1U);
            out[9 * 64 + d] = int32_t(rotation & 31U);
            out[10 * 64 + d] = int32_t(32 - (rotation & 31U));
            out[11 * 64 + d] = (rotation & 31U) ? -1 : 0;
            out[12 * 64 + i] = int32_t(2 * (5 * y + (x + 1) % 5) + half);
            out[13 * 64 + i] = int32_t(2 * (5 * y + (x + 2) % 5) + half);
        }
    }
    uint8_t lfsr = 1;
    for (uint32_t round = 0; round < 24; ++round) {
        uint64_t rc = 0;
        for (uint32_t j = 0; j < 7; ++j) {
            if (lfsr & 1)
                rc ^= uint64_t(1) << ((1U << j) - 1);
            lfsr = uint8_t((uint32_t(lfsr) << 1) ^ ((lfsr & 128) ? 0x71U : 0U));
        }
        out[(14 + round) * 64] = int32_t(uint32_t(rc));
        out[(14 + round) * 64 + 1] = int32_t(uint32_t(rc >> 32));
    }
    return out;
}
} // namespace pqc_keccak_tables
