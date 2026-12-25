/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "npu_platform.h"
#ifndef TURBOFHE_NPU_EXECUTION_FAST_PATHS
#if __has_include("layered_options.h")
#include "layered_options.h"
#else
#define TURBOFHE_NPU_EXECUTION_FAST_PATHS 1
#endif
#endif
#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"

namespace litefhe_npu {

struct BatTiling {
    std::vector<uint8_t> bytes;
    uint64_t workspace_size, blocks;
    uint32_t aiv, aic;
    int32_t single_m, single_n;
};

inline int32_t validate_bat_cores(
    const platform_ascendc::PlatformAscendC& platform, int32_t m, int32_t k, int32_t n, int32_t column_tile,
    int32_t core_limit, int32_t strategy)
{
    if (m <= 0 || k <= 0 || n <= 0 || k % 16 != 0 || n % 32 != 0) {
        throw std::invalid_argument("BAT requires positive M, 16-aligned K and 32-aligned N");
    }
#if TURBOFHE_NPU_EXECUTION_FAST_PATHS
    if (strategy < 0 || strategy > 4 || (strategy != 0 && core_limit == 0)) {
        throw std::invalid_argument("invalid pure Cube NTT tiling strategy");
    }
#else
    (void)strategy;
#endif
    if (core_limit < 0 || core_limit > static_cast<int32_t>(platform.GetCoreNumAiv())) {
        throw std::invalid_argument("invalid Cube tile core limit");
    }
    const int32_t aic = static_cast<int32_t>(platform.GetCoreNumAic());
    const int32_t cores = core_limit ? std::min(core_limit, aic) : aic;
    if (column_tile < 0 || column_tile % 32 != 0 || (column_tile != 0 && (n + column_tile - 1) / column_tile > cores)) {
        throw std::invalid_argument("BAT column tile must be 32-aligned and fit the core grid");
    }
    return cores;
}

inline void apply_bat_strategy(
    matmul_tiling::MultiCoreMatmulTiling& api, int32_t single_m, int32_t single_n, int32_t strategy)
{
#if TURBOFHE_NPU_EXECUTION_FAST_PATHS
    if (strategy == 0) {
        return;
    }
    api.SetMatmulConfigParams(0);
    if (strategy == 2) {
        api.SetFixSplit(std::min(256, single_m), std::min(256, single_n), -1);
    } else if (strategy == 3) {
        api.SetFixSplit(std::min(256, single_m), std::min(128, single_n), -1);
    } else if (strategy == 4) {
        api.SetDoubleBuffer(false, false, false, false);
        api.SetFixSplit(std::min(128, single_m), std::min(256, single_n), 256);
    }
#else
    (void)api;
    (void)single_m;
    (void)single_n;
    (void)strategy;
#endif
}

inline BatTiling pack_bat_tiling_result(
    const platform_ascendc::PlatformAscendC& platform, optiling::TCubeTiling& tiling)
{
    BatTiling out;
    out.bytes.resize(tiling.GetDataSize());
    tiling.SaveToBuffer(out.bytes.data(), out.bytes.size());
    out.workspace_size = platform.GetLibApiWorkSpaceSize();
    out.blocks = tiling.get_usedCoreNum();
    out.aiv = platform.GetCoreNumAiv();
    out.aic = platform.GetCoreNumAic();
    out.single_m = tiling.get_singleCoreM();
    out.single_n = tiling.get_singleCoreN();
    return out;
}

inline BatTiling make_bat_tiling(
    int32_t m, int32_t k, int32_t n, int32_t column_tile = 0, int32_t core_limit = 0, int32_t strategy = 0)
{
    auto platform = turbofhe_npu::platform::device();
    if (platform == nullptr) {
        throw std::runtime_error(TURBOFHE_NPU_SOC_NAME " platform is unavailable");
    }
    const int32_t cores = validate_bat_cores(*platform, m, k, n, column_tile, core_limit, strategy);
    matmul_tiling::MultiCoreMatmulTiling api(*platform);
    api.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_INT8, true);
    api.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::NZ, matmul_tiling::DataType::DT_INT8, false);
    api.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_INT32);
    api.SetOrgShape(m, n, k);
    api.SetShape(m, n, k);
    const int32_t single_n = column_tile ? column_tile : ((n + cores * 32 - 1) / (cores * 32)) * 32;
    const int32_t n_tiles = (n + single_n - 1) / single_n;
    const int32_t m_tiles = std::max(1, cores / n_tiles);
    const int32_t single_m = ((m + m_tiles * 16 - 1) / (m_tiles * 16)) * 16;
    api.SetDim(((m + single_m - 1) / single_m) * n_tiles);
    api.SetSingleShape(single_m, single_n, k);
    apply_bat_strategy(api, single_m, single_n, strategy);
    api.SetBias(false);
    api.SetBufferSpace(-1, -1, -1);
    optiling::TCubeTiling tiling;
    if (api.GetTiling(tiling) == -1) {
        throw std::runtime_error("Failed to generate BAT Cube tiling");
    }
    return pack_bat_tiling_result(*platform, tiling);
}

} // namespace litefhe_npu
