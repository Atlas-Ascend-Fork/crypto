/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gf2_poly_internal.h"

#include <algorithm>
#include <limits>

namespace cann_crypto::gf2_poly {
namespace {

constexpr int64_t kMaxTensorBytes = (1LL << 31) - 1LL;

inline int64_t CeilDiv(int64_t a, int64_t b)
{
    if (b == 0) {
        return 0;
    }
    if (b < 0) {
        return 0;
    }
    return (a + b - 1) / b;
}

inline bool IsValidDegree(int32_t mBits)
{
    return mBits == 8 || mBits == 32 || mBits == 64 || mBits == 128 || mBits == 256;
}

inline bool IsValidMode(Gf2PolyMode mode)
{
    return mode == Gf2PolyMode::Mul || mode == Gf2PolyMode::MulReduce || mode == Gf2PolyMode::Reduce;
}

int64_t ComputeMaxUbTileRows(int32_t mBits, int32_t opMode)
{
    if (mBits == 8) {
        if (opMode == 0) {
            return 4608;
        }
        return (opMode == 2) ? 8192 : 4096;
    }
    if (mBits == 32) {
        return (opMode == 2) ? 1408 : 960;
    }
    if (mBits == 64) {
        return (opMode == 2) ? 768 : 320;
    }
    if (mBits == 128) {
        return (opMode == 2) ? 512 : 448;
    }
    return (opMode == 2) ? 512 : 192;
}

int64_t ComputeReduceCoreCap(int64_t mVal, int64_t totalRows, int64_t ioBytes, int64_t hwCores)
{
    if (mVal == 8) {
        if (totalRows <= 8192) {
            return hwCores;
        }
        if (totalRows <= 65536) {
            return std::min<int64_t>(8, 2 * CeilDiv(ioBytes, static_cast<int64_t>(48 * 1024)));
        }
        const int64_t byVol = 2 * CeilDiv(ioBytes, static_cast<int64_t>(260 * 1024));
        const int64_t hbmCap = (ioBytes <= 8LL * 1024 * 1024) ? 24 : hwCores;
        return std::min<int64_t>(hbmCap, std::max<int64_t>(12, byVol));
    }
    if (mVal == 32) {
        const int64_t byVol = 2 * CeilDiv(ioBytes, static_cast<int64_t>(48 * 1024));
        const int64_t hbmCap = (ioBytes <= 12LL * 1024 * 1024) ? 18 : hwCores;
        int64_t maxCores = std::min<int64_t>(hbmCap, byVol);
        if (totalRows > 16384) {
            const int64_t units128 = CeilDiv(totalRows, static_cast<int64_t>(128));
            if (units128 <= hwCores * 16) {
                const int64_t minBurst = 2 * CeilDiv(CeilDiv(units128, static_cast<int64_t>(16)), 2);
                maxCores = std::max<int64_t>(maxCores, minBurst);
            }
        }
        return maxCores;
    }
    if (mVal == 64) {
        const int64_t byVol = 2 * CeilDiv(ioBytes, static_cast<int64_t>(560 * 1024));
        const int64_t hbmCap = (ioBytes <= 2LL * 1024 * 1024) ? 16 : ((ioBytes <= 12LL * 1024 * 1024) ? 22 : hwCores);
        return std::min<int64_t>(hbmCap, std::max<int64_t>(8, byVol));
    }
    const int64_t byVol = 2 * CeilDiv(ioBytes, static_cast<int64_t>(128 * 1024));
    const int64_t hbmCap = (ioBytes <= 6LL * 1024 * 1024) ? 16 : ((ioBytes <= 16LL * 1024 * 1024) ? 24 : hwCores);
    return std::min<int64_t>(hbmCap, byVol);
}

int64_t ComputeMulCoreCap(int64_t mVal, int64_t totalRows, int64_t ioBytes, int64_t hwCores)
{
    if (mVal == 8 && totalRows > 8192) {
        const int64_t byVol = 2 * CeilDiv(ioBytes, static_cast<int64_t>(340 * 1024));
        const int64_t icCap = (ioBytes <= 4LL * 1024 * 1024) ? 24 : hwCores;
        return std::min<int64_t>(icCap, std::max<int64_t>(12, byVol));
    }
    if (mVal == 32 && totalRows > 8192) {
        const int64_t byVol = 2 * CeilDiv(ioBytes, static_cast<int64_t>(148 * 1024));
        const int64_t icCap = (ioBytes <= 6LL * 1024 * 1024) ? 28 : hwCores;
        return std::min<int64_t>(icCap, byVol);
    }
    if (mVal == 64 && totalRows > 8192) {
        return std::min<int64_t>(hwCores, 2 * CeilDiv(ioBytes, static_cast<int64_t>(148 * 1024)));
    }
    if (mVal == 128 && totalRows > 64) {
        return std::min<int64_t>(hwCores, 2 * CeilDiv(ioBytes, static_cast<int64_t>(76 * 1024)));
    }
    return hwCores;
}

int64_t ComputeActiveCoreCap(int64_t mVal, int32_t opMode, int64_t totalRows, int64_t hwCores)
{
    const int64_t wBytes = mVal >> 3;
    const int64_t ioBytesPerRow = (opMode == 0) ? (4 * wBytes) : (3 * wBytes);
    const int64_t ioBytes = totalRows * ioBytesPerRow;

    int64_t maxCores = hwCores;
    if (opMode == 2) {
        maxCores = ComputeReduceCoreCap(mVal, totalRows, ioBytes, hwCores);
    } else if (opMode == 0) {
        maxCores = ComputeMulCoreCap(mVal, totalRows, ioBytes, hwCores);
    } else if (opMode == 1 && mVal == 64) {
        if (totalRows <= 16384) {
            maxCores = std::min<int64_t>(hwCores, 16);
        } else if (ioBytes <= 8LL * 1024 * 1024) {
            maxCores = std::min<int64_t>(hwCores, 36);
        }
    }
    return std::max<int64_t>(1, std::min<int64_t>(hwCores, maxCores));
}

uint32_t SelectRouteKeyM8(int32_t opMode, int64_t totalRows, int64_t maxCoreRows)
{
    if (totalRows <= 64) {
        if (opMode == 0) {
            return GF2POLY_TPL_M8_TINY_MUL;
        }
        return (opMode == 1) ? GF2POLY_TPL_M8_TINY_MR : GF2POLY_TPL_M8_TINY_RED;
    }
    if (opMode == 0) {
        return (totalRows <= 8192 && maxCoreRows <= 4096) ? GF2POLY_TPL_M8_SINGLE_MUL : GF2POLY_TPL_M8_MUL;
    }
    if (opMode == 1) {
        return GF2POLY_TPL_M8_SINGLE_MR;
    }
    return (totalRows <= 65536 && maxCoreRows <= 8192) ? GF2POLY_TPL_M8_SINGLE_RED : GF2POLY_TPL_M8_RED;
}

uint32_t SelectRouteKeyWide(int64_t mVal, int32_t opMode, int64_t totalRows, int64_t maxCoreRows)
{
    if (mVal == 128) {
        if (opMode == 0) {
            return GF2POLY_TPL_M128_MUL_WIDE32;
        }
        if (opMode == 1) {
            return GF2POLY_TPL_M128_MR_WIDE32;
        }
        return (totalRows <= 64 && maxCoreRows <= 64) ? GF2POLY_TPL_M128_TINY_RED : GF2POLY_TPL_M128_RED;
    }
    if (opMode == 0) {
        return (totalRows <= 64 && maxCoreRows <= 8) ? GF2POLY_TPL_M256_TINY_MUL : GF2POLY_TPL_M256_MUL_WIDE32;
    }
    if (opMode == 1) {
        return GF2POLY_TPL_M256_MR_WIDE32;
    }
    return (totalRows <= 64 && maxCoreRows <= 64) ? GF2POLY_TPL_M256_TINY_RED : GF2POLY_TPL_M256_RED;
}

uint32_t SelectRouteKey(int64_t mVal, int32_t opMode, int64_t totalRows, int64_t maxCoreRows)
{
    if (mVal == 8) {
        return SelectRouteKeyM8(opMode, totalRows, maxCoreRows);
    }
    if (mVal == 32) {
        if (opMode == 0) {
            return GF2POLY_TPL_M32_MUL;
        }
        return (opMode == 1) ? GF2POLY_TPL_M32_MR : GF2POLY_TPL_M32_RED;
    }
    if (mVal == 64) {
        if (opMode == 0) {
            return GF2POLY_TPL_M64_MUL;
        }
        if (opMode == 1) {
            return (totalRows <= 16384 && maxCoreRows <= 1024) ? GF2POLY_TPL_M64_MR_SW : GF2POLY_TPL_M64_MR;
        }
        return GF2POLY_TPL_M64_RED;
    }
    return SelectRouteKeyWide(mVal, opMode, totalRows, maxCoreRows);
}

int64_t ChooseCoreAlignNarrow(int64_t mVal, int32_t opMode, int64_t totalRows, int64_t hwCores, int64_t maxCores)
{
    if (mVal == 8) {
        if (totalRows <= 64) {
            return 64;
        }
        if (opMode == 2) {
            return (totalRows <= 8192) ? 1024 : 256;
        }
        if (totalRows <= 512) {
            return 256;
        }
        if (totalRows <= 8192) {
            return 1024;
        }
        return (totalRows >= hwCores * 2048) ? 256 : 2048;
    }
    if (mVal == 32) {
        if (opMode == 2) {
            return (totalRows <= 16384) ? 2048 : 128;
        }
        return (totalRows <= 8192) ? 256 : 64;
    }
    if (opMode == 2) {
        return (totalRows <= 8192) ? 1024 : 128;
    }
    if (opMode == 1 && totalRows <= std::min<int64_t>(16384, maxCores * 1024)) {
        return 256;
    }
    return (totalRows <= 8192) ? 256 : 64;
}

int64_t ChooseCoreAlign(
    int64_t mVal, int32_t opMode, int64_t totalRows, int64_t hwCores, int64_t maxCores, int64_t minRows32B)
{
    if (mVal <= 64) {
        return ChooseCoreAlignNarrow(mVal, opMode, totalRows, hwCores, maxCores);
    }
    if (mVal == 128) {
        if (opMode == 2) {
            return (totalRows <= 64) ? 64 : ((totalRows <= 8192) ? 1024 : 128);
        }
        return (totalRows <= 4096) ? 32 : 64;
    }
    if (opMode == 2) {
        return (totalRows <= 8192) ? 64 : 128;
    }
    if (totalRows <= 64) {
        if (opMode == 0) {
            return 8;
        }
        return CeilDiv(CeilDiv(totalRows, 2), minRows32B) * minRows32B;
    }
    return (totalRows <= maxCores * 32) ? 32 : 128;
}

Gf2PolyStatus ValidateGf2PolyParams(const Gf2PolyParams& params, const char** error)
{
    const auto fail = [&](Gf2PolyStatus code, const char* msg) {
        if (error != nullptr) {
            *error = msg;
        }
        return code;
    };
    if (!IsValidDegree(params.mBits)) {
        return fail(Gf2PolyStatus::InvalidArgument, "mBits must be one of {8, 32, 64, 128, 256}");
    }
    if (!IsValidMode(params.mode)) {
        return fail(Gf2PolyStatus::InvalidArgument, "mode must be Mul, MulReduce, or Reduce");
    }
    if (params.n < 1 || params.n > kMaxGf2PolyBatch) {
        return fail(Gf2PolyStatus::InvalidShape, "batch size n must be in [1, 1048576]");
    }
    if (params.hwCores < 1 || params.hwCores > 1024) {
        return fail(Gf2PolyStatus::InvalidArgument, "hwCores must be in [1, 1024]");
    }

    const int64_t wBytes = static_cast<int64_t>(params.mBits) >> 3;
    const int32_t opMode = static_cast<int32_t>(params.mode);
    if (params.mode != Gf2PolyMode::Mul && params.hostModPoly != nullptr) {
        if (params.hostModPolyBytes != static_cast<size_t>(wBytes + 1)) {
            return fail(Gf2PolyStatus::InvalidModPoly, "hostModPolyBytes must equal mBits / 8 + 1");
        }
        if (params.hostModPoly[wBytes] != 1U) {
            return fail(Gf2PolyStatus::InvalidModPoly, "modPoly must encode a monic degree-m polynomial");
        }
    }

    const int64_t outBytesPerRow = (opMode == 0) ? (2 * wBytes) : wBytes;
    const int64_t totalOutBytes = params.n * outBytesPerRow;
    const int64_t totalInBytes = (opMode == 2) ? (params.n * 2 * wBytes + (wBytes + 1)) :
                                 (opMode == 0) ? (2 * params.n * wBytes) :
                                                 (2 * params.n * wBytes + (wBytes + 1));
    if (totalOutBytes > kMaxTensorBytes || totalInBytes > kMaxTensorBytes) {
        return fail(Gf2PolyStatus::InvalidShape, "operand byte footprint exceeds 2 GiB - 1 limit");
    }
    return Gf2PolyStatus::Success;
}

bool TryBuildTinySingleCoreTiling(const Gf2PolyParams& params, Gf2PolyTilingData& tiling, uint32_t& routeKey)
{
    const int64_t mVal = params.mBits;
    const int32_t opMode = static_cast<int32_t>(params.mode);
    if (params.n > 64 || !(mVal == 8 || (opMode == 2 && (mVal == 128 || mVal == 256)))) {
        return false;
    }
    if (mVal == 8) {
        routeKey = (opMode == 0) ? GF2POLY_TPL_M8_TINY_MUL :
                   (opMode == 1) ? GF2POLY_TPL_M8_TINY_MR :
                                   GF2POLY_TPL_M8_TINY_RED;
    } else {
        routeKey = (mVal == 128) ? GF2POLY_TPL_M128_TINY_RED : GF2POLY_TPL_M256_TINY_RED;
    }
    tiling.totalRows = params.n;
    tiling.coreAlign = 64;
    tiling.ubTileRows = 128;
    tiling.mBits = params.mBits;
    tiling.opMode = opMode;
    tiling.usedCores = 1;
    tiling.reserved = 0;
    return true;
}

int64_t ResolveUbTileRows(int32_t mBits, int32_t opMode, uint32_t routeKey, int64_t maxCoreRows)
{
    int64_t ubTileRows = ComputeMaxUbTileRows(mBits, opMode);
    if (routeKey == GF2POLY_TPL_M64_MR_SW) {
        return 256;
    }
    if (mBits == 128 && opMode != 2) {
        return (opMode == 1) ? 256 : 192;
    }
    if (mBits == 256 && opMode != 2) {
        return 192;
    }
    if (mBits != 32 && mBits != 64 && maxCoreRows < ubTileRows) {
        ubTileRows = std::max<int64_t>(128, CeilDiv(maxCoreRows, 128) * 128);
    }
    return ubTileRows;
}

} // namespace

Gf2PolyStatus BuildGf2PolyTiling(
    const Gf2PolyParams& params, Gf2PolyTilingData& tiling, uint32_t& routeKey, const char** error)
{
    tiling = {};
    routeKey = 0;
    const auto validStatus = ValidateGf2PolyParams(params, error);
    if (validStatus != Gf2PolyStatus::Success) {
        return validStatus;
    }
    if (TryBuildTinySingleCoreTiling(params, tiling, routeKey)) {
        return Gf2PolyStatus::Success;
    }

    const int64_t mVal = params.mBits;
    const int64_t wBytes = mVal >> 3;
    const int32_t opMode = static_cast<int32_t>(params.mode);
    const int64_t outBytesPerRow = (opMode == 0) ? (2 * wBytes) : wBytes;
    const int64_t totalRows = params.n;

    const int64_t maxCores = ComputeActiveCoreCap(mVal, opMode, totalRows, params.hwCores);
    const int64_t minRows32B =
        (outBytesPerRow == 0 || outBytesPerRow < 0) ? 1 : std::max<int64_t>(1, 32 / outBytesPerRow);
    const int64_t coreAlign = ChooseCoreAlign(mVal, opMode, totalRows, params.hwCores, maxCores, minRows32B);

    const int64_t totalUnits = CeilDiv(totalRows, coreAlign);
    const int64_t usedCores = std::max<int64_t>(1, std::min<int64_t>(maxCores, totalUnits));
    const int64_t maxCoreRows = CeilDiv(totalUnits, usedCores) * coreAlign;
    routeKey = SelectRouteKey(mVal, opMode, totalRows, maxCoreRows);

    tiling.totalRows = totalRows;
    tiling.coreAlign = coreAlign;
    tiling.ubTileRows = ResolveUbTileRows(params.mBits, opMode, routeKey, maxCoreRows);
    tiling.mBits = params.mBits;
    tiling.opMode = opMode;
    tiling.usedCores = static_cast<int32_t>(usedCores);
    tiling.reserved = 0;
    return Gf2PolyStatus::Success;
}

} // namespace cann_crypto::gf2_poly
