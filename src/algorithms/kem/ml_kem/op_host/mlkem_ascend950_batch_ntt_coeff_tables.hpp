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
 * ML-KEM coefficient tables / constants (NTT roots, codec tables).
 */
#pragma once
#include "mlkem_ascend950_batch_math_constants.hpp"
#include <array>
#include <cstdint>
#include "mlkem_ascend950_batch_keccak_single_tables.hpp"
namespace pqc_mlkem_coeff {
constexpr int kStageWords = 640; // 256 gather-in, 256 restore, 128 twiddles
constexpr int kNttWords = 14 * kStageWords;
constexpr int kBaseOffset = kNttWords;
constexpr int kKeccakOffset = kBaseOffset + 640;
constexpr int kWords = kKeccakOffset + 38 * 64;
inline int ReverseSeven(int n)
{
    int reversed = 0;
    for (int bit = 0; bit < 7; ++bit) {
        reversed = (reversed << 1) | (n & 1);
        n >>= 1;
    }
    return reversed;
}

inline int MontRoot(int n)
{
    const int reversed = ReverseSeven(n);
    int value = 1;
    for (int i = 0; i < reversed; ++i)
        value = value * 17 % kMlKemModulus;
    return value * kMlKemMontgomeryR % kMlKemModulus;
}

inline void FillNttStage(std::array<int32_t, kWords>& out, int inverse, int stage, int& z)
{
    const int len = inverse ? (2 << stage) : (128 >> stage);
    auto* p = out.data() + (inverse * 7 + stage) * kStageWords;
    int pair = 0;
    for (int start = 0; start < 256; start += 2 * len) {
        const int twiddle = MontRoot(z);
        z += inverse ? -1 : 1;
        for (int j = 0; j < len; ++j, ++pair) {
            const int a = start + j, b = a + len;
            p[pair] = a * 4;
            p[128 + pair] = b * 4;
            p[256 + a] = pair * 4;
            p[256 + b] = (128 + pair) * 4;
            p[512 + pair] = twiddle;
        }
    }
}

inline void FillNttTables(std::array<int32_t, kWords>& out)
{
    for (int inverse = 0; inverse < 2; ++inverse) {
        int z = inverse ? 127 : 1;
        for (int stage = 0; stage < 7; ++stage) {
            FillNttStage(out, inverse, stage, z);
        }
    }
}

inline void FillBaseTables(std::array<int32_t, kWords>& out)
{
    for (int i = 0; i < 128; ++i) {
        out[kBaseOffset + i] = 8 * i;
        out[kBaseOffset + 128 + i] = 8 * i + 4;
        out[kBaseOffset + 256 + 2 * i] = 4 * i;
        out[kBaseOffset + 257 + 2 * i] = 4 * (128 + i);
        const int reversed = ReverseSeven(i / 2);
        int value = 1;
        for (int j = 0; j < reversed + 1; ++j)
            value = value * 17 % kMlKemModulus;
        value = value * kMlKemMontgomeryR % kMlKemModulus;
        out[kBaseOffset + 512 + i] = (i & 1) ? (kMlKemModulus - value) % kMlKemModulus : value;
    }
}

inline std::array<int32_t, kWords> tables()
{
    std::array<int32_t, kWords> out{};
    FillNttTables(out);
    FillBaseTables(out);
    const auto keccak = pqc_keccak_tables::single();
    for (std::size_t i = 0; i < keccak.size(); ++i)
        out[kKeccakOffset + i] = keccak[i];
    return out;
}
} // namespace pqc_mlkem_coeff
