/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BIT_PLANE_TRANSFORM_TILING_DATA_H
#define BIT_PLANE_TRANSFORM_TILING_DATA_H

#include <cstdint>

struct BitPlaneTransformTilingData {
    uint64_t packed0;       // [0..19]=groupsPerCore, [20..27]=remGroups, [28..31]=chunkLog2,
                            // [32..51]=totalGroups, [52..56]=remRows(validRows&31), [63]=useFallback
    uint32_t validRows;     // N (transpose) or n (inverse)
    uint32_t totalGroups;   // G = ceil(validRows / 32)
    uint32_t groupsPerCore; // base groups assigned per core (multiple of chunkGroups)
    uint32_t remGroups;     // first remGroups cores get +chunkGroups groups
    uint32_t chunkGroups;   // alignment quantum in groups (1, or 4KB/1KB aligned)
};

namespace BitPlaneHostUtil {

constexpr uint32_t SafeDivU32(uint32_t num, uint32_t den) { return (den == 0U) ? 0U : (num / den); }

constexpr uint32_t SafeModU32(uint32_t num, uint32_t den) { return (den == 0U) ? 0U : (num % den); }

constexpr uint32_t SafeCeilDivU32(uint32_t num, uint32_t den) { return (den == 0U) ? 0U : ((num + den - 1U) / den); }

constexpr int64_t SafeDivI64(int64_t num, int64_t den) { return (den == 0) ? 0 : (num / den); }

constexpr int64_t SafeModI64(int64_t num, int64_t den) { return (den == 0) ? 0 : (num % den); }

inline uint32_t CountTrailingZerosU32(uint32_t val)
{
    if (val == 0U) {
        return 32U;
    }
    uint32_t tz = 0U;
    while ((val & 1U) == 0U) {
        val >>= 1U;
        ++tz;
    }
    return tz;
}

inline int64_t SelectTargetCores(int64_t totalBytes, int64_t coreNum)
{
    struct CoreTier {
        int64_t maxBytes;
        int64_t cores;
    };
    static constexpr CoreTier kTiers[] = {
        {2048, 1},    {4096, 1},     {32768, 4},    {65536, 4},    {262144, 20},
        {524288, 20}, {1048576, 20}, {4194304, 24}, {8388608, 32},
    };
    for (const auto& tier : kTiers) {
        if (totalBytes <= tier.maxBytes) {
            return tier.cores;
        }
    }
    return (40 < coreNum) ? 40 : coreNum;
}

constexpr uint32_t kC8ForwardTileGroups = 220U;

inline int64_t SelectUsedCores(int64_t totalGroups, int64_t channels, bool isInverse, int64_t coreNum)
{
    const int64_t totalBytes = totalGroups * 32 * channels;
    int64_t targetCores = SelectTargetCores(totalBytes, coreNum);
    // Use the full AIV grid for large C8 streams or when the forward slice exceeds one UB tile.
    if (channels == 8 &&
        (totalBytes > 4 * 1024 * 1024 || (!isInverse && totalGroups > targetCores * kC8ForwardTileGroups))) {
        targetCores = 40;
    }
    int64_t usedCores = (targetCores < coreNum) ? targetCores : coreNum;
    if (usedCores > totalGroups) {
        usedCores = totalGroups;
    }
    return (usedCores < 1) ? 1 : usedCores;
}

inline int64_t SelectChunkGroups(int64_t totalBytes, int64_t totalGroups, int64_t channels, int64_t usedCores)
{
    const int64_t groupBytes = 32 * channels;
    if (groupBytes <= 0) {
        return 1;
    }
    int64_t want = 1;
    if (totalBytes >= 16777216) {
        want = SafeDivI64(4096, groupBytes);
    } else if (totalBytes >= 524288) {
        want = SafeDivI64(1024, groupBytes);
    }
    if (want > 1 && SafeModI64(totalGroups, want) == 0 && SafeDivI64(totalGroups, want) >= usedCores) {
        return want;
    }
    return 1;
}

inline uint64_t PackTilingHeader(
    int64_t validRows, uint32_t uValid, uint32_t uG, uint32_t uBase, uint32_t uRem, uint32_t uCh)
{
    const uint32_t chLog2 = (uCh > 1U) ? CountTrailingZerosU32(uCh) : 0U;
    const bool chPo2 = (uCh >= 1U) && ((1U << chLog2) == uCh) && (chLog2 <= 15U);
    const uint32_t remRows = uValid & 31U;
    const uint32_t recValid = (remRows == 0U) ? (uG << 5U) : (((uG - 1U) << 5U) + remRows);
    const bool canPack =
        chPo2 && (validRows > 0) && (uValid == recValid) && (uBase <= 0xFFFFFU) && (uRem <= 0xFFU) && (uG <= 0xFFFFFU);
    if (!canPack) {
        return 1ULL << 63U;
    }
    return static_cast<uint64_t>(uBase) | (static_cast<uint64_t>(uRem) << 20U) |
           (static_cast<uint64_t>(chLog2) << 28U) | (static_cast<uint64_t>(uG) << 32U) |
           (static_cast<uint64_t>(remRows) << 52U);
}

inline void FillTilingData(
    BitPlaneTransformTilingData& td, int64_t validRows, int64_t totalGroups, int64_t usedCores, int64_t chunkG)
{
    const int64_t totalChunks = SafeDivI64(totalGroups, chunkG);
    const uint32_t uValid = static_cast<uint32_t>(validRows);
    const uint32_t uG = static_cast<uint32_t>(totalGroups);
    const uint32_t uBase = static_cast<uint32_t>(SafeDivI64(totalChunks, usedCores) * chunkG);
    const uint32_t uRem = static_cast<uint32_t>(SafeModI64(totalChunks, usedCores));
    const uint32_t uCh = static_cast<uint32_t>(chunkG);

    td.packed0 = PackTilingHeader(validRows, uValid, uG, uBase, uRem, uCh);
    td.validRows = uValid;
    td.totalGroups = uG;
    td.groupsPerCore = uBase;
    td.remGroups = uRem;
    td.chunkGroups = uCh;
}

} // namespace BitPlaneHostUtil

#endif // BIT_PLANE_TRANSFORM_TILING_DATA_H
