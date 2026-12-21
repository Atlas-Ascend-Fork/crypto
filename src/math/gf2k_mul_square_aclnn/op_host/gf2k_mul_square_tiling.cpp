/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <atomic>
#include <cstring>

#include "../op_kernel/gf2k_mul_square_tiling_data.h"
#include "../op_kernel/gf2k_mul_square_tiling_key.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

static std::atomic<int64_t> g_gf2kAivNum{0};

static inline int64_t GetFastCoreNumAiv(gert::TilingContext* context)
{
    int64_t cached = g_gf2kAivNum.load(std::memory_order_relaxed);
    if (cached > 0) {
        return cached;
    }
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    if (platformInfoPtr != nullptr) {
        auto platform = platform_ascendc::PlatformAscendC(platformInfoPtr);
        int64_t coreCount = platform.GetCoreNumAiv();
        if (coreCount > 0) {
            g_gf2kAivNum.store(coreCount, std::memory_order_relaxed);
            return coreCount;
        }
    }
    return 1;
}

static inline uint64_t MapModeToTilingKey(uint32_t schMode)
{
    const uint64_t kTable[11] = {
        GET_TPL_TILING_KEY(GF2K_TPL_TINY_K8_MUL),    GET_TPL_TILING_KEY(GF2K_TPL_K8_MUL),
        GET_TPL_TILING_KEY(GF2K_TPL_K8_SQ),          GET_TPL_TILING_KEY(GF2K_TPL_TINY_K128_MUL),
        GET_TPL_TILING_KEY(GF2K_TPL_K128_MUL),       GET_TPL_TILING_KEY(GF2K_TPL_TINY_K128_SQ),
        GET_TPL_TILING_KEY(GF2K_TPL_K128_SQ),        GET_TPL_TILING_KEY(GF2K_TPL_VEC32_K128_MUL),
        GET_TPL_TILING_KEY(GF2K_TPL_K8_MUL_SINGLE),  GET_TPL_TILING_KEY(GF2K_TPL_K8_SQ_SINGLE),
        GET_TPL_TILING_KEY(GF2K_TPL_K128_SQ_SINGLE),
    };
    return (schMode < 11U) ? kTable[schMode] : kTable[0];
}

static bool ParseTilingInputs(gert::TilingContext* context, int64_t& totalRows, int64_t& kBits, bool& isSquare)
{
    const gert::StorageShape* aStorage = context->GetInputShape(0);
    if (aStorage == nullptr) {
        return false;
    }
    const gert::Shape& aShape = aStorage->GetOriginShape();
    if (aShape.GetDimNum() != 2) {
        return false;
    }
    totalRows = aShape.GetDim(0);
    if (totalRows <= 0) {
        return false;
    }
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs == nullptr || attrs->GetInt(0) == nullptr) {
        return false;
    }
    kBits = *(attrs->GetInt(0));
    const char* opStr = attrs->GetStr(1);
    isSquare = (opStr != nullptr && std::strcmp(opStr, "square") == 0);
    return (kBits == 8 || kBits == 128);
}

static ge::graphStatus Gf2kMulSquareTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const int64_t coreNum = GetFastCoreNumAiv(context);
    size_t* ws = context->GetWorkspaceSizes(1);
    if (coreNum <= 0 || ws == nullptr) {
        return ge::GRAPH_FAILED;
    }
    ws[0] = 0U;

    int64_t totalRows = 0;
    int64_t kBits = 0;
    bool isSquare = false;
    if (!ParseTilingInputs(context, totalRows, kBits, isSquare)) {
        return ge::GRAPH_FAILED;
    }

    Gf2kTiling::SchedulePlan plan{};
    if (!Gf2kTiling::BuildSchedulePlan(totalRows, kBits, isSquare, coreNum, plan)) {
        return ge::GRAPH_FAILED;
    }

    Gf2kMulSquareTilingData* tiling = context->GetTilingData<Gf2kMulSquareTilingData>();
    if (tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *tiling = plan.data;
    if (context->GetRawTilingData() != nullptr) {
        context->GetRawTilingData()->SetDataSize(sizeof(Gf2kMulSquareTilingData));
    }

    (void)context->SetScheduleMode(0U);
    context->SetBlockDim(plan.blockDim);
    context->SetTilingKey(MapModeToTilingKey(plan.schMode));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForGf2kMulSquare([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct Gf2kMulSquareCompileInfo {};

IMPL_OP_OPTILING(Gf2kMulSquare)
    .Tiling(Gf2kMulSquareTilingFunc)
    .TilingParse<Gf2kMulSquareCompileInfo>(TilingParseForGf2kMulSquare);

} // namespace optiling
