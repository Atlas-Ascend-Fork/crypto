/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

} // namespace ascend_pqc

// Independent-request scheduling needs no cross-AIV barriers. Logical blocks
// beyond the physical AIV count are scheduled as earlier requests complete.
//
// Batch main entry: mldsa_flow_independent_batch
// - one AIV corresponds to one independent request in tiling (SignIndependent / VerifyIndependent).
// - Host: PqcMldsaBatchRuntime::Run -> aclrtlaunch_*_independent_batch.
// - no cross-AIV barrier; logical blocks may exceed physical AIVs and are scheduled round-robin.
extern "C" __global__ __aicore__ void mldsa_flow_independent_batch(
    GM_ADDR message, GM_ADDR context, GM_ADDR key, GM_ADDR signature, GM_ADDR randomness, GM_ADDR workspace,
    GM_ADDR roots, GM_ADDR status, PqcMldsaFlowTiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int request = AscendC::GetBlockIdx();
    if (request >= tiling.coreCount)
        return;
    const bool sign = tiling.operation == static_cast<int>(ascend_pqc::MldsaFlowOperation::SignIndependent);
    const int keyStride = sign ? tiling.secretKeyBytes : tiling.publicKeyBytes;
    const int signatureStride = (tiling.signatureBytes + 31) & ~31;
    const int messageStride = (tiling.messageBytes + 31) & ~31;
    const int contextStride = (tiling.contextBytes + 31) & ~31;
    const uint64_t index = static_cast<uint64_t>(request);
    tiling.profile = 0;
    tiling.coreCount = 1;
    ascend_pqc::MlDsaFlowKernel kernel;
    kernel.Init(
        message + index * messageStride, context + index * contextStride, key + index * keyStride,
        signature + index * signatureStride, randomness + index * 32,
        workspace + index * ascend_pqc::kMldsaFlowWorkspaceBytes, roots, status + index * 512, tiling);
    kernel.ProcessIndependent();
    kernel.EraseHashScratch();
}
