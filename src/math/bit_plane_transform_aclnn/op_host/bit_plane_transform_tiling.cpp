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
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "register/op_def_registry.h"
#include "../op_kernel/bit_plane_transform_tiling_data.h"
#include "../op_kernel/bit_plane_transform_tiling_key.h"

namespace optiling {

struct ParsedShape {
    int64_t validRows = 0;
    int64_t channels = 0;
    int64_t groups = 0;
    uint32_t channelIdx = 0U;
    bool isInverse = false;
};

static std::atomic<int64_t> g_cachedCoreNum{0};

static inline int64_t GetFastCoreNumAiv(gert::TilingContext* context)
{
    const int64_t cached = g_cachedCoreNum.load(std::memory_order_relaxed);
    if (cached > 0) {
        return cached;
    }
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    if (platformInfoPtr != nullptr) {
        auto platform = platform_ascendc::PlatformAscendC(platformInfoPtr);
        const int64_t n = platform.GetCoreNumAiv();
        if (n > 0) {
            g_cachedCoreNum.store(n, std::memory_order_relaxed);
        }
        return n;
    }
    return 1;
}

static bool MapChannelToIndex(int64_t channels, uint32_t& cIdx)
{
    switch (channels) {
        case 1:
            cIdx = 0U;
            return true;
        case 4:
            cIdx = 1U;
            return true;
        case 8:
            cIdx = 2U;
            return true;
        case 16:
            cIdx = 3U;
            return true;
        case 32:
            cIdx = 4U;
            return true;
        default:
            return false;
    }
}

static bool ParseBitPlaneShape(gert::TilingContext* context, ParsedShape& out)
{
    const gert::StorageShape* xStorage = context->GetInputShape(0);
    if (xStorage == nullptr) {
        return false;
    }
    const gert::Shape& xShape = xStorage->GetOriginShape();
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    const char* dirStr = (attrs != nullptr) ? attrs->GetStr(0) : nullptr;
    const int64_t* nPtr = (attrs != nullptr) ? attrs->GetInt(1) : nullptr;
    out.isInverse = (dirStr != nullptr && std::strcmp(dirStr, "inverse") == 0);

    if (!out.isInverse) {
        if (xShape.GetDimNum() != 2) {
            return false;
        }
        out.validRows = xShape.GetDim(0);
        out.channels = xShape.GetDim(1);
        out.groups = (out.validRows + 31) / 32;
    } else {
        if (xShape.GetDimNum() != 3 || nPtr == nullptr) {
            return false;
        }
        out.groups = xShape.GetDim(0);
        out.channels = xShape.GetDim(1) / 8;
        out.validRows = *nPtr;
    }
    return MapChannelToIndex(out.channels, out.channelIdx);
}

static uint64_t SelectTilingKey(const ParsedShape& shape, int64_t totalBytes)
{
    const bool useTiny = (totalBytes <= 128) && ((shape.channels == 1) || (shape.channels == 4 && shape.isInverse)) &&
                         (shape.groups >= 1);
    if (useTiny) {
        if (shape.channels == 1) {
            return shape.isInverse ? GET_TPL_TILING_KEY(BPT_TPL_TINY_INV_C1) :
                                     GET_TPL_TILING_KEY(BPT_TPL_TINY_TRANS_C1);
        }
        return GET_TPL_TILING_KEY(BPT_TPL_TINY_INV_C4);
    }
    static const uint64_t kForwardKeys[5] = {
        GET_TPL_TILING_KEY(BPT_TPL_TRANS_C1),  GET_TPL_TILING_KEY(BPT_TPL_TRANS_C4),
        GET_TPL_TILING_KEY(BPT_TPL_TRANS_C8),  GET_TPL_TILING_KEY(BPT_TPL_TRANS_C16),
        GET_TPL_TILING_KEY(BPT_TPL_TRANS_C32),
    };
    static const uint64_t kInverseKeys[5] = {
        GET_TPL_TILING_KEY(BPT_TPL_INV_C1),  GET_TPL_TILING_KEY(BPT_TPL_INV_C4),  GET_TPL_TILING_KEY(BPT_TPL_INV_C8),
        GET_TPL_TILING_KEY(BPT_TPL_INV_C16), GET_TPL_TILING_KEY(BPT_TPL_INV_C32),
    };
    return shape.isInverse ? kInverseKeys[shape.channelIdx] : kForwardKeys[shape.channelIdx];
}

static ge::graphStatus BitPlaneTransformTilingFunc(gert::TilingContext* context)
{
    const int64_t coreNum = GetFastCoreNumAiv(context);
    size_t* ws = context->GetWorkspaceSizes(1);
    if (coreNum <= 0 || ws == nullptr) {
        return ge::GRAPH_FAILED;
    }
    ws[0] = 0U;

    ParsedShape shape;
    if (!ParseBitPlaneShape(context, shape)) {
        return ge::GRAPH_FAILED;
    }

    const int64_t totalBytes = shape.groups * 32 * shape.channels;
    const int64_t usedCores = BitPlaneHostUtil::SelectUsedCores(shape.groups, shape.channels, shape.isInverse, coreNum);
    const int64_t chunkG = BitPlaneHostUtil::SelectChunkGroups(totalBytes, shape.groups, shape.channels, usedCores);

    BitPlaneTransformTilingData* tiling = context->GetTilingData<BitPlaneTransformTilingData>();
    if (tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }
    BitPlaneHostUtil::FillTilingData(*tiling, shape.validRows, shape.groups, usedCores, chunkG);

    if (context->GetRawTilingData() != nullptr) {
        context->GetRawTilingData()->SetDataSize(sizeof(BitPlaneTransformTilingData));
    }
    context->SetBlockDim(static_cast<uint32_t>(usedCores));
    (void)context->SetScheduleMode(0U);
    context->SetTilingKey(SelectTilingKey(shape, totalBytes));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForBitPlaneTransform([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct BitPlaneTransformCompileInfo {};

IMPL_OP_OPTILING(BitPlaneTransform)
    .Tiling(BitPlaneTransformTilingFunc)
    .TilingParse<BitPlaneTransformCompileInfo>(TilingParseForBitPlaneTransform);

} // namespace optiling
