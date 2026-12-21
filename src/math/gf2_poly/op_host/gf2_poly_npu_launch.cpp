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
#include "acl/acl.h"
#include "tiling/platform/platform_ascendc.h"

extern "C" aclError CannCryptoGf2PolyLaunch(
    uint32_t blockDim, uint32_t routeKey, void* stream, const void* a, const void* b, const void* t,
    const void* modPoly, void* y, Gf2PolyTilingData tiling);

namespace cann_crypto::gf2_poly {
namespace {

Gf2PolyStatus EnqueueDirect(void*, const Gf2PolyPlan& plan, const Gf2PolyBuffers& buffers, void* stream)
{
    if (stream == nullptr) {
        return Gf2PolyStatus::InvalidArgument;
    }
    const auto status = CannCryptoGf2PolyLaunch(
        plan.launchBlockDim, plan.routeKey, stream, buffers.a.readData, buffers.b.readData, buffers.t.readData,
        buffers.modPoly.readData, buffers.y.writeData, plan.tiling);
    return status == ACL_SUCCESS ? Gf2PolyStatus::Success : Gf2PolyStatus::LaunchFailed;
}

} // namespace

Gf2PolyStatus LaunchGf2Poly(
    const Gf2PolyParams& params, const Gf2PolyBuffers& buffers, void* stream, const char** error)
{
    if (stream == nullptr) {
        if (error != nullptr) {
            *error = "ACL stream must not be null";
        }
        return Gf2PolyStatus::InvalidArgument;
    }
    Gf2PolyParams resolved = params;
    if (resolved.hwCores <= 0) {
        auto* platform = platform_ascendc::PlatformAscendCManager::GetInstance();
        const uint32_t detected = platform != nullptr ? platform->GetCoreNumAiv() : 0U;
        resolved.hwCores = detected > 0U ? static_cast<int64_t>(detected) : 40;
    }
    return LaunchGf2Poly(resolved, buffers, EnqueueDirect, nullptr, stream, error);
}

} // namespace cann_crypto::gf2_poly
