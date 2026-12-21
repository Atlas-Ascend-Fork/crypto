/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstring>
#include "exe_graph/runtime/infer_shape_context.h"
#include "register/op_impl_registry.h"

namespace ops {

static ge::graphStatus InferForwardShape(const gert::Shape& xShape, gert::Shape& yShape)
{
    if (xShape.GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    const int64_t nRows = xShape.GetDim(0);
    const int64_t channels = xShape.GetDim(1);
    const int64_t groups = (nRows + 31) / 32;
    yShape.SetDimNum(3);
    yShape.SetDim(0, groups);
    yShape.SetDim(1, 8 * channels);
    yShape.SetDim(2, 4);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferInverseShape(const gert::Shape& xShape, const int64_t* nPtr, gert::Shape& yShape)
{
    if (xShape.GetDimNum() != 3 || nPtr == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const int64_t planes = xShape.GetDim(1);
    const int64_t channels = planes / 8;
    yShape.SetDimNum(2);
    yShape.SetDim(0, *nPtr);
    yShape.SetDim(1, channels);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferShapeBitPlaneTransform(gert::InferShapeContext* context)
{
    const gert::Shape* xShape = context->GetInputShape(0);
    gert::Shape* yShape = context->GetOutputShape(0);
    if (xShape == nullptr || yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    const char* dirStr = (attrs != nullptr) ? attrs->GetStr(0) : nullptr;
    const int64_t* nPtr = (attrs != nullptr) ? attrs->GetInt(1) : nullptr;
    const bool isInverse = (dirStr != nullptr && std::strcmp(dirStr, "inverse") == 0);

    return isInverse ? InferInverseShape(*xShape, nPtr, *yShape) : InferForwardShape(*xShape, *yShape);
}

IMPL_OP_INFERSHAPE(BitPlaneTransform).InferShape(InferShapeBitPlaneTransform);

} // namespace ops
