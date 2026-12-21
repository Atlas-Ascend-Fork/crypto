/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BIT_PLANE_TRANSFORM_H
#define BIT_PLANE_TRANSFORM_H

#include "bit_plane_transform_common.h"
#include "bit_plane_transform_tiny.hpp"
#include "bit_plane_transform_pipe.hpp"

#if !defined(__DAV_C220_CUBE__)

namespace NsBitPlaneTransform {

namespace {

template <uint32_t C_VAL, bool IS_INVERSE>
class BitPlaneTransformKernel : public BitPlanePipeEngine<C_VAL, IS_INVERSE> {
public:
    using Cfg = BitPlaneArenaConfig<C_VAL, IS_INVERSE>;

    __aicore__ inline BitPlaneTransformKernel() {}

    template <typename TilingPtr>
    __aicore__ inline void Run(GM_ADDR x, GM_ADDR y, TilingPtr td)
    {
        const uint32_t blockIdx = GetBlockIdx();
        uint32_t validRows = 0U;
        uint32_t totalGroups = 0U;
        uint32_t myGroups = 0U;
        uint32_t gBegin = 0U;
        if (!DecodeCoreSlice(td, blockIdx, validRows, totalGroups, myGroups, gBegin)) {
            return;
        }

        this->xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(x));
        this->yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(y));

        if constexpr (Cfg::kUseC8Fwd64B) {
            while (myGroups > Cfg::kSingleLimit) {
                this->RunSingleTile(gBegin, Cfg::kSingleLimit, validRows, totalGroups);
                // The next tile reuses the same input, work and output buffers.
                PipeBarrier<PIPE_ALL>();
                gBegin += Cfg::kSingleLimit;
                myGroups -= Cfg::kSingleLimit;
            }
            this->RunSingleTile(gBegin, myGroups, validRows, totalGroups);
        } else if constexpr (Cfg::kSingleOnlyKey) {
            if (__builtin_expect(myGroups <= Cfg::kSingleLimit, 1)) {
                this->RunSingleTile(gBegin, myGroups, validRows, totalGroups);
            } else {
                RunColdScalarGeneral(x, y, gBegin, myGroups, validRows, totalGroups, C_VAL, IS_INVERSE);
            }
        } else if constexpr (Cfg::kDualHotKey) {
            if (myGroups <= Cfg::kSingleLimit) {
                this->RunSingleTile(gBegin, myGroups, validRows, totalGroups);
            } else {
                this->RunPipelined(gBegin, myGroups, validRows, totalGroups);
            }
        } else {
            this->RunPipelined(gBegin, myGroups, validRows, totalGroups);
        }
    }

private:
    template <typename TilingPtr>
    __attribute__((always_inline)) __aicore__ inline bool DecodeCoreSlice(
        TilingPtr td, uint32_t blockIdx, uint32_t& validRows, uint32_t& totalGroups, uint32_t& myGroups,
        uint32_t& gBegin) const
    {
        const uint64_t pk = td->packed0;
        if (__builtin_expect(static_cast<int64_t>(pk) >= 0, 1)) {
            DecodePackedCoreSlice(pk, blockIdx, validRows, totalGroups, myGroups, gBegin);
        } else {
            DecodeFallbackCoreSlice(*td, blockIdx, validRows, totalGroups, myGroups, gBegin);
        }
        return myGroups > 0U;
    }
};

} // namespace

} // namespace NsBitPlaneTransform

#endif // !defined(__DAV_C220_CUBE__)

#endif // BIT_PLANE_TRANSFORM_H
