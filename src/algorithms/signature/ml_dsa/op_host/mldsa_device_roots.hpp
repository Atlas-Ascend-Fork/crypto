/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_MLDSA_DEVICE_ROOTS_HPP
#define CANN_CRYPTO_MLDSA_DEVICE_ROOTS_HPP

#include "mldsa_ascend950_batch_math_constants.hpp"
#include "mldsa_batch_tiling.hpp"

#include <cstdint>
#include <vector>

/* Host 生成 Sign/Verify 所需的 NTT 根、Gather LUT 与 Keccak 排列表。 */
inline uint32_t ReverseEightBits(uint32_t value)
{
    uint32_t result = 0;
    for (int bit = 0; bit < 8; ++bit) {
        result = (result << 1) | ((value >> bit) & 1U);
    }
    return result;
}

inline int32_t ModularPower(int32_t base, uint32_t exponent)
{
    int64_t result = 1;
    int64_t factor = base;
    while (exponent != 0) {
        if ((exponent & 1U) != 0) {
            result = (result * factor) % kMlDsaModulus;
        }
        factor = (factor * factor) % kMlDsaModulus;
        exponent >>= 1;
    }
    return static_cast<int32_t>(result);
}

inline void FillBaseRoots(std::vector<int32_t>& roots)
{
    for (uint32_t i = 1; i < static_cast<uint32_t>(ascend_pqc::kMldsaBaseRootCount); ++i) {
        roots[i] = ModularPower(1753, ReverseEightBits(i));
    }
}

inline void FillForwardSmallRoots(std::vector<int32_t>& roots)
{
    constexpr int32_t kN = 256;
    int output = ascend_pqc::kMldsaForwardSmallRootOffset;
    for (int len = 8; len >= 1; len >>= 1) {
        const int stageBase = 128 / len;
        int block = 0;
        for (int start = 0; start < kN; start += 2 * len, ++block) {
            for (int local = 0; local < len; ++local) {
                roots[static_cast<size_t>(output++)] = roots[static_cast<size_t>(stageBase + block)];
            }
        }
    }
}

inline void FillInverseSmallRoots(std::vector<int32_t>& roots)
{
    constexpr int32_t kN = 256;
    int output = ascend_pqc::kMldsaInverseSmallRootOffset;
    for (int len = 1; len <= 8; len <<= 1) {
        const int stageHigh = 256 / len - 1;
        int block = 0;
        for (int start = 0; start < kN; start += 2 * len, ++block) {
            for (int local = 0; local < len; ++local) {
                const int32_t root = roots[static_cast<size_t>(stageHigh - block)];
                roots[static_cast<size_t>(output++)] = root == 0 ? 0 : kMlDsaModulus - root;
            }
        }
    }
}

inline void FillWideRoots(std::vector<int32_t>& roots)
{
    constexpr int32_t kN = 256;
    int output = ascend_pqc::kMldsaForwardWideRootOffset;
    int rootIndex = 1;
    for (int len = 128; len >= 16; len >>= 1) {
        for (int start = 0; start < kN; start += 2 * len) {
            const int32_t root = roots[static_cast<size_t>(rootIndex++)];
            for (int local = 0; local < len; ++local) {
                roots[static_cast<size_t>(output++)] = root;
            }
        }
    }
    output = ascend_pqc::kMldsaInverseWideRootOffset;
    rootIndex = 15;
    for (int len = 16; len <= 128; len <<= 1) {
        for (int start = 0; start < kN; start += 2 * len) {
            const int32_t root = roots[static_cast<size_t>(rootIndex--)];
            const int32_t inverseRoot = root == 0 ? 0 : kMlDsaModulus - root;
            for (int local = 0; local < len; ++local) {
                roots[static_cast<size_t>(output++)] = inverseRoot;
            }
        }
    }
}

inline void FillBalancedRoots(std::vector<int32_t>& roots)
{
    for (int index = 0; index < ascend_pqc::kMldsaRootValueCount; ++index) {
        int32_t value = roots[static_cast<size_t>(index)];
        int32_t digits[4] = {};
        for (int digit = 3; digit >= 1; --digit) {
            const int32_t quotient = (value + 64) >> 7;
            digits[digit] = value - (quotient << 7);
            value = quotient;
        }
        digits[0] = value;
        for (int digit = 0; digit < 4; ++digit) {
            roots[static_cast<size_t>(
                ascend_pqc::kMldsaBalancedRootOffset + digit * ascend_pqc::kMldsaRootValueCount + index)] =
                digits[digit];
        }
    }
}

inline void FillGatherLut(std::vector<int32_t>& roots)
{
    constexpr int32_t kN = 256;
    int stage = 0;
    for (int len = 8; len >= 1; len >>= 1, ++stage) {
        const int gatherBase = ascend_pqc::kMldsaGatherLutOffset + stage * ascend_pqc::kMldsaStagePackedElements;
        const int restoreBase = ascend_pqc::kMldsaGatherLutOffset + ascend_pqc::kMldsaRestoreLutLocalOffset +
                                stage * ascend_pqc::kMldsaStagePackedElements;
        int pair = 0;
        for (int start = 0; start < kN; start += 2 * len) {
            for (int local = 0; local < len; ++local, ++pair) {
                const int a = start + local;
                const int b = start + len + local;
                roots[static_cast<size_t>(gatherBase + pair)] = a * 4;
                roots[static_cast<size_t>(gatherBase + ascend_pqc::kMldsaSmallStageElements + pair)] = b * 4;
                roots[static_cast<size_t>(restoreBase + a)] = pair * 4;
                roots[static_cast<size_t>(restoreBase + b)] = (ascend_pqc::kMldsaSmallStageElements + pair) * 4;
            }
        }
    }
}

inline void FillRejectLut(std::vector<int32_t>& roots)
{
    constexpr int32_t kN = 256;
    for (int position = 0; position < kN; ++position) {
        for (int coefficient = 0; coefficient < kN; ++coefficient) {
            const bool wraps = coefficient < position;
            const int source = (coefficient - position) & 255;
            const int localIndex = source + (wraps ? kN : 0);
            roots[static_cast<size_t>(ascend_pqc::kMldsaRejectRotationLutOffset + position * kN + coefficient)] =
                localIndex * 4;
        }
    }
}

inline void FillKeccakLane(std::vector<int32_t>& roots, int base, uint32_t lane, const uint32_t rho[25])
{
    const uint32_t x = lane % 5, y = lane / 5, destination = y + 5 * ((2 * x + 3 * y) % 5), rotation = rho[lane];
    for (uint32_t half = 0; half < 2; ++half) {
        const uint32_t i = 2 * lane + half, d = 2 * destination + half;
        for (uint32_t row = 1; row <= 4; ++row) {
            roots[static_cast<size_t>(base + static_cast<int>((row - 1) * 64 + i))] =
                static_cast<int32_t>((i + row * 10) % 50);
        }
        roots[static_cast<size_t>(base + 4 * 64 + static_cast<int>(i))] =
            static_cast<int32_t>(2 * ((x + 4) % 5) + half);
        roots[static_cast<size_t>(base + 5 * 64 + static_cast<int>(i))] =
            static_cast<int32_t>(2 * ((x + 1) % 5) + half);
        roots[static_cast<size_t>(base + 6 * 64 + static_cast<int>(i))] =
            static_cast<int32_t>(2 * ((x + 1) % 5) + (half ^ 1U));
        const uint32_t source = 2 * lane + (half ^ (rotation >= 32 ? 1U : 0U));
        roots[static_cast<size_t>(base + 7 * 64 + static_cast<int>(d))] = static_cast<int32_t>(source);
        roots[static_cast<size_t>(base + 8 * 64 + static_cast<int>(d))] = static_cast<int32_t>(source ^ 1U);
        roots[static_cast<size_t>(base + 9 * 64 + static_cast<int>(d))] = static_cast<int32_t>(rotation & 31U);
        roots[static_cast<size_t>(base + 10 * 64 + static_cast<int>(d))] = static_cast<int32_t>(32U - (rotation & 31U));
        roots[static_cast<size_t>(base + 11 * 64 + static_cast<int>(d))] =
            (rotation & 31U) == 0 ? 0 : static_cast<int32_t>(0xffffffffU);
        roots[static_cast<size_t>(base + 12 * 64 + static_cast<int>(i))] =
            static_cast<int32_t>(2 * (5 * y + (x + 1) % 5) + half);
        roots[static_cast<size_t>(base + 13 * 64 + static_cast<int>(i))] =
            static_cast<int32_t>(2 * (5 * y + (x + 2) % 5) + half);
    }
}

inline void FillKeccakTables(std::vector<int32_t>& roots)
{
    constexpr uint32_t rho[25] = {0,  1,  62, 28, 27, 36, 44, 6,  55, 20, 3,  10, 43,
                                  25, 39, 41, 45, 15, 21, 8,  18, 2,  61, 56, 14};
    constexpr uint32_t rcLo[24] = {0x00000001U, 0x00008082U, 0x0000808aU, 0x80008000U, 0x0000808bU, 0x80000001U,
                                   0x80008081U, 0x00008009U, 0x0000008aU, 0x00000088U, 0x80008009U, 0x8000000aU,
                                   0x8000808bU, 0x0000008bU, 0x00008089U, 0x00008003U, 0x00008002U, 0x00000080U,
                                   0x0000800aU, 0x8000000aU, 0x80008081U, 0x80008080U, 0x80000001U, 0x80008008U};
    constexpr uint32_t rcHi[24] = {0x00000000U, 0x00000000U, 0x80000000U, 0x80000000U, 0x00000000U, 0x00000000U,
                                   0x80000000U, 0x80000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U,
                                   0x00000000U, 0x80000000U, 0x80000000U, 0x80000000U, 0x80000000U, 0x80000000U,
                                   0x00000000U, 0x80000000U, 0x80000000U, 0x80000000U, 0x00000000U, 0x80000000U};
    const int base = ascend_pqc::kMldsaKeccakTableOffset;
    for (uint32_t lane = 0; lane < 25; ++lane) {
        FillKeccakLane(roots, base, lane, rho);
    }
    for (uint32_t round = 0; round < 24; ++round) {
        roots[static_cast<size_t>(base + static_cast<int>((14 + round) * 64))] = static_cast<int32_t>(rcLo[round]);
        roots[static_cast<size_t>(base + static_cast<int>((14 + round) * 64 + 1))] = static_cast<int32_t>(rcHi[round]);
    }
}

inline std::vector<int32_t> BuildRoots()
{
    std::vector<int32_t> roots(static_cast<size_t>(ascend_pqc::kMldsaRootPayloadElements), 0);
    FillBaseRoots(roots);
    FillForwardSmallRoots(roots);
    FillInverseSmallRoots(roots);
    FillWideRoots(roots);
    FillBalancedRoots(roots);
    FillGatherLut(roots);
    FillRejectLut(roots);
    FillKeccakTables(roots);
    return roots;
}

#endif
