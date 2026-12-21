/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "bit_plane_transform.h"

#if !defined(__DAV_C220_CUBE__)
namespace NsBitPlaneTransform {

template <uint32_t schMode>
__aicore__ inline void DispatchRegularKernel(GM_ADDR x, GM_ADDR y, const BitPlaneTransformTilingData* tdPtr)
{
    if constexpr (schMode == BPT_TPL_TRANS_C1) {
        BitPlaneTransformKernel<1U, false> op;
        op.Run(x, y, tdPtr);
    } else if constexpr (schMode == BPT_TPL_TRANS_C4) {
        BitPlaneTransformKernel<4U, false> op;
        op.Run(x, y, tdPtr);
    } else if constexpr (schMode == BPT_TPL_TRANS_C8) {
        BitPlaneTransformKernel<8U, false> op;
        op.Run(x, y, tdPtr);
    } else if constexpr (schMode == BPT_TPL_TRANS_C16) {
        BitPlaneTransformKernel<16U, false> op;
        op.Run(x, y, tdPtr);
    } else if constexpr (schMode == BPT_TPL_TRANS_C32) {
        BitPlaneTransformKernel<32U, false> op;
        op.Run(x, y, tdPtr);
    } else if constexpr (schMode == BPT_TPL_INV_C1) {
        BitPlaneTransformKernel<1U, true> op;
        op.Run(x, y, tdPtr);
    } else if constexpr (schMode == BPT_TPL_INV_C4) {
        BitPlaneTransformKernel<4U, true> op;
        op.Run(x, y, tdPtr);
    } else if constexpr (schMode == BPT_TPL_INV_C8) {
        BitPlaneTransformKernel<8U, true> op;
        op.Run(x, y, tdPtr);
    } else if constexpr (schMode == BPT_TPL_INV_C16) {
        BitPlaneTransformKernel<16U, true> op;
        op.Run(x, y, tdPtr);
    } else if constexpr (schMode == BPT_TPL_INV_C32) {
        BitPlaneTransformKernel<32U, true> op;
        op.Run(x, y, tdPtr);
    }
}

} // namespace NsBitPlaneTransform
#endif

template <uint32_t schMode>
__global__ __aicore__ void bit_plane_transform(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
#if !defined(__DAV_C220_CUBE__)
    REGISTER_TILING_DEFAULT(BitPlaneTransformTilingData);

    if constexpr (schMode == BPT_TPL_TINY_TRANS_C1) {
        const bool c0Safe = NsBitPlaneTransform::StartTinyTransC1(x);
        GET_TILING_DATA_WITH_STRUCT(BitPlaneTransformTilingData, tilingData, tiling);
        uint32_t vRows = 0U;
        uint32_t tGrps = 0U;
        NsBitPlaneTransform::UnpackTinyTiling(&tilingData, vRows, tGrps);
        NsBitPlaneTransform::FinishTinyTransC1(x, y, c0Safe, vRows, tGrps);
    } else if constexpr (schMode == BPT_TPL_TINY_INV_C1) {
        const __gm__ BitPlaneTransformTilingData* td =
            reinterpret_cast<const __gm__ BitPlaneTransformTilingData*>(tiling);
        NsBitPlaneTransform::RunTinyInvC1Overlap(x, y, td);
    } else if constexpr (schMode == BPT_TPL_TINY_INV_C4) {
        const __gm__ BitPlaneTransformTilingData* td =
            reinterpret_cast<const __gm__ BitPlaneTransformTilingData*>(tiling);
        NsBitPlaneTransform::RunTinyInvC4Overlap(x, y, td);
    } else {
        GET_TILING_DATA_WITH_STRUCT(BitPlaneTransformTilingData, tilingData, tiling);
        NsBitPlaneTransform::DispatchRegularKernel<schMode>(x, y, &tilingData);
    }
#else
    (void)x;
    (void)y;
    (void)tiling;
#endif
}
