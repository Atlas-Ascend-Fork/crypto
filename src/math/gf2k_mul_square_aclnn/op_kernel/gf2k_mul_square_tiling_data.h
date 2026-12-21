/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GF2K_MUL_SQUARE_TILING_DATA_H
#define GF2K_MUL_SQUARE_TILING_DATA_H

#include <cstddef>
#include <cstdint>

struct Gf2kMulSquareTilingData {
    uint64_t packed0 = 0ULL;
    uint32_t totalN = 0U;
    uint32_t chunksPerCore = 0U;
    uint32_t remChunks = 0U;
    uint32_t alignRows = 1U;
};

namespace Gf2kTiling {

constexpr uint32_t kModeTinyK8Mul = 0U;
constexpr uint32_t kModeK8Mul = 1U;
constexpr uint32_t kModeK8Sq = 2U;
constexpr uint32_t kModeTinyK128Mul = 3U;
constexpr uint32_t kModeK128Mul = 4U;
constexpr uint32_t kModeTinyK128Sq = 5U;
constexpr uint32_t kModeK128Sq = 6U;
constexpr uint32_t kModeVec32K128Mul = 7U;
constexpr uint32_t kModeK8MulSingle = 8U;
constexpr uint32_t kModeK8SqSingle = 9U;
constexpr uint32_t kModeK128SqSingle = 10U;

constexpr int64_t kCapK128MulTiny = 1;
constexpr int64_t kCapK128SqTiny = 4;
constexpr int64_t kCapK8MulSmall = 4;
constexpr int64_t kCapK8SqSmall = 4;
constexpr int64_t kCapK128MulMid = 24;
constexpr int64_t kCapK128SqSmall = 20;
constexpr int64_t kCapK8MulMid = 20;
constexpr int64_t kCapK8MulLarge = 28;
constexpr int64_t kCapK8SqMid = 20;
constexpr int64_t kCapK8SqLarge = 24;
constexpr int64_t kCapK128SqMid = 24;

constexpr inline uint32_t SafeDivU32(uint32_t num, uint32_t den) { return (den == 0U) ? 0U : (num / den); }

constexpr inline uint32_t SafeModU32(uint32_t num, uint32_t den) { return (den == 0U) ? 0U : (num % den); }

constexpr inline uint32_t SafeCeilDivU32(uint32_t num, uint32_t den)
{
    return (den == 0U) ? 0U : ((num + den - 1U) / den);
}

constexpr inline uint64_t SafeDivU64(uint64_t num, uint64_t den) { return (den == 0ULL) ? 0ULL : (num / den); }

constexpr inline uint64_t SafeModU64(uint64_t num, uint64_t den) { return (den == 0ULL) ? 0ULL : (num % den); }

constexpr inline uint64_t SafeCeilDivU64(uint64_t num, uint64_t den)
{
    return (den == 0ULL) ? 0ULL : ((num + den - 1ULL) / den);
}

constexpr inline int64_t SafeDivI64(int64_t num, int64_t den) { return (den == 0 || den < 0) ? 0 : (num / den); }

constexpr inline int64_t SafeModI64(int64_t num, int64_t den) { return (den == 0 || den < 0) ? 0 : (num % den); }

constexpr inline int64_t SafeCeilDivI64(int64_t num, int64_t den)
{
    return (den == 0 || den < 0) ? 0 : ((num + den - 1) / den);
}

struct SchedulePlan {
    uint32_t schMode = 0U;
    uint32_t blockDim = 1U;
    Gf2kMulSquareTilingData data{};
};

struct RawDispatch {
    uint32_t alignRows = 32U;
    int64_t usedCores = 1;
    uint32_t schMode = 0U;
    uint32_t resolveMode = 0U;
};

constexpr inline int64_t CapCores(int64_t coreNum, int64_t limit) { return (coreNum > limit) ? limit : coreNum; }

inline RawDispatch SelectK8Dispatch(int64_t totalRows, bool isSquare, int64_t coreNum)
{
    RawDispatch d{};
    d.alignRows = 32U;
    if (totalRows <= 32) {
        d.usedCores = 1;
        d.schMode = isSquare ? kModeK8Sq : kModeTinyK8Mul;
        return d;
    }
    if (!isSquare) {
        d.resolveMode = 2U;
        const int64_t limit =
            (totalRows <= 8192) ? kCapK8MulSmall : ((totalRows <= 65536) ? kCapK8MulMid : kCapK8MulLarge);
        d.usedCores = CapCores(coreNum, limit);
        return d;
    }
    d.resolveMode = 3U;
    const int64_t limit = (totalRows <= 32768) ? kCapK8SqSmall : ((totalRows <= 262144) ? kCapK8SqMid : kCapK8SqLarge);
    d.usedCores = CapCores(coreNum, limit);
    return d;
}

inline RawDispatch SelectK128SquareDispatch(int64_t totalRows, int64_t coreNum)
{
    RawDispatch d{};
    if (totalRows <= 64) {
        d.alignRows = 2U;
        const int64_t halfN = (totalRows + 1) / 2;
        const int64_t cMax = (totalRows <= 16) ? 1 : CapCores(coreNum, kCapK128SqTiny);
        d.usedCores = (halfN < cMax) ? halfN : cMax;
        d.schMode = kModeTinyK128Sq;
        return d;
    }
    d.alignRows = 32U;
    d.resolveMode = 4U;
    if (totalRows <= 16384) {
        d.usedCores = CapCores(coreNum, kCapK128SqSmall);
    } else if (totalRows <= 131072) {
        d.usedCores = CapCores(coreNum, kCapK128SqMid);
    } else {
        d.usedCores = coreNum;
    }
    return d;
}

inline RawDispatch SelectK128MulDispatch(int64_t totalRows, int64_t coreNum)
{
    RawDispatch d{};
    d.alignRows = 2U;
    if (totalRows <= 64) {
        const int64_t halfN = (totalRows + 1) / 2;
        const int64_t cMax = CapCores(coreNum, kCapK128MulTiny);
        d.usedCores = (halfN < cMax) ? halfN : cMax;
        d.schMode = kModeTinyK128Mul;
        return d;
    }
    if (totalRows <= 10240) {
        const int64_t halfN = (totalRows + 1) / 2;
        const int64_t cMax = CapCores(coreNum, kCapK128MulMid);
        d.usedCores = (halfN < cMax) ? halfN : cMax;
        d.resolveMode = 1U;
        return d;
    }
    d.usedCores = coreNum;
    d.schMode = kModeK128Mul;
    return d;
}

inline uint32_t ResolveTierMode(uint32_t resolveMode, int64_t totalRows, int64_t maxRowsPerCore)
{
    if (resolveMode == 1U) {
        return (maxRowsPerCore <= 256) ? kModeVec32K128Mul : kModeK128Mul;
    }
    if (resolveMode == 2U) {
        return (maxRowsPerCore <= 3584) ? kModeK8MulSingle : kModeK8Mul;
    }
    if (resolveMode == 3U) {
        return (maxRowsPerCore <= 15360 && ((totalRows & 31) == 0)) ? kModeK8SqSingle : kModeK8Sq;
    }
    return (maxRowsPerCore <= 1664 && ((totalRows & 1) == 0)) ? kModeK128SqSingle : kModeK128Sq;
}

inline uint64_t PackTilingWord(int64_t totalRows, uint32_t uCp, uint32_t uRm, uint32_t alignRows)
{
    const bool alignPo2 = (alignRows != 0U) && ((alignRows & (alignRows - 1U)) == 0U);
    if (!alignPo2 || totalRows < 0 || totalRows >= (1LL << 24) || uCp >= (1U << 20) || uRm >= 64U) {
        return 0ULL;
    }
    uint32_t alignLog2 = 0U;
    uint32_t tmp = alignRows;
    while (tmp > 1U) {
        tmp >>= 1U;
        ++alignLog2;
    }
    if (alignLog2 >= 32U) {
        return 0ULL;
    }
    return (1ULL << 63U) | static_cast<uint64_t>(static_cast<uint32_t>(totalRows)) |
           (static_cast<uint64_t>(uCp) << 24U) | (static_cast<uint64_t>(uRm) << 44U) |
           (static_cast<uint64_t>(alignLog2) << 50U);
}

inline void UnpackTilingWord(
    const Gf2kMulSquareTilingData& td, uint32_t& totalN, uint32_t& chunksPerCore, uint32_t& remChunks,
    uint32_t& alignRows)
{
    if ((td.packed0 >> 63U) != 0ULL) {
        totalN = static_cast<uint32_t>(td.packed0 & 0xFFFFFFULL);
        chunksPerCore = static_cast<uint32_t>((td.packed0 >> 24U) & 0xFFFFFULL);
        remChunks = static_cast<uint32_t>((td.packed0 >> 44U) & 0x3FULL);
        alignRows = 1U << static_cast<uint32_t>((td.packed0 >> 50U) & 0x1FULL);
    } else {
        totalN = td.totalN;
        chunksPerCore = td.chunksPerCore;
        remChunks = td.remChunks;
        alignRows = td.alignRows;
    }
}

inline bool BuildSchedulePlan(int64_t totalRows, int64_t k, bool isSquare, int64_t coreNum, SchedulePlan& out)
{
    if (totalRows <= 0 || coreNum <= 0 || (k != 8 && k != 128)) {
        return false;
    }
    RawDispatch d = (k == 8) ? SelectK8Dispatch(totalRows, isSquare, coreNum) :
                               (isSquare ? SelectK128SquareDispatch(totalRows, coreNum) :
                                           SelectK128MulDispatch(totalRows, coreNum));
    const int64_t totalChunks = SafeCeilDivI64(totalRows, static_cast<int64_t>(d.alignRows));
    int64_t usedCores = (d.usedCores > totalChunks) ? totalChunks : d.usedCores;
    if (usedCores < 1) {
        usedCores = 1;
    }
    uint32_t mode = d.schMode;
    if (d.resolveMode != 0U) {
        const int64_t maxRowsPerCore = SafeCeilDivI64(totalChunks, usedCores) * static_cast<int64_t>(d.alignRows);
        mode = ResolveTierMode(d.resolveMode, totalRows, maxRowsPerCore);
    }
    const uint32_t uN = static_cast<uint32_t>(totalRows);
    const uint32_t uCp = static_cast<uint32_t>(SafeDivI64(totalChunks, usedCores));
    const uint32_t uRm = static_cast<uint32_t>(SafeModI64(totalChunks, usedCores));
    out.schMode = mode;
    out.blockDim = static_cast<uint32_t>(usedCores);
    out.data.packed0 = PackTilingWord(totalRows, uCp, uRm, d.alignRows);
    out.data.totalN = uN;
    out.data.chunksPerCore = uCp;
    out.data.remChunks = uRm;
    out.data.alignRows = d.alignRows;
    return true;
}

} // namespace Gf2kTiling

#endif
