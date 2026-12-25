/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * ML-DSA batch device/host component (950).
 * Cross-request batch throughput path.
 */
#include "kernel_operator.h"
#include "mldsa_batch_tiling.hpp"
#include "pqc_sha3_tiling.hpp"
#include "mldsa_ascend950_batch_keccak_permutation.hpp"
#include "pqc_matrix_seed_init.hpp"
#include "mldsa_noise_eta17.hpp"
#pragma clang optimize off
// Device entry: mldsa_keygen_noise_s2_batch; core mapping and parameters are in the file header and tiling.
/** S2 批采样：初始化一组 SHAKE 状态。 */
__aicore__ inline void MldsaS2InitGroup(
    GM_ADDR workspace, uint32_t first, uint32_t active, uint32_t per, uint32_t l, AscendC::LocalTensor<uint32_t> state,
    AscendC::LocalTensor<uint32_t> seed, AscendC::LocalTensor<uint32_t> cursors)
{
    using namespace AscendC;
    using namespace ascend_pqc;
    if (per == 0U)
        return;
    Duplicate(state, 0U, 3200);
    Duplicate(cursors, 0U, 64);
    PipeBarrier<PIPE_ALL>();
    const uint32_t firstReq = first / per, reqCount = (first % per + active + per - 1) / per;
#pragma nounroll
    for (uint32_t r = 0; r < reqCount; ++r) {
        GlobalTensor<uint32_t> rho;
        rho.SetGlobalBuffer((__gm__ uint32_t*)(workspace + uint64_t(firstReq + r) * kMldsaKeygenWorkspaceBytes +
                                               kMldsaKeygenSeedOffset + 32));
        DataCopy(seed[r * 16], rho, 16);
    }
    PipeBarrier<PIPE_ALL>();
    asc_vf_call<PqcNoiseSeedInit>(
        (__ubuf__ uint32_t*)state.GetPhyAddr(), (__ubuf__ uint32_t*)seed.GetPhyAddr(), first % per, per, active, true);
    PipeBarrier<PIPE_ALL>();
    EtaNonceBase((__ubuf__ uint32_t*)state.GetPhyAddr(), active, l);
    PipeBarrier<PIPE_ALL>();
    PipeBarrier<PIPE_ALL>();
}

/** S2 批采样：拒绝采样直到填满。 */
__aicore__ inline void MldsaS2Reject(
    uint32_t active, uint32_t eta, AscendC::LocalTensor<uint32_t> state, AscendC::LocalTensor<uint32_t> temp,
    AscendC::LocalTensor<uint32_t> rc, AscendC::LocalTensor<int32_t> poly, AscendC::LocalTensor<uint32_t> cursors)
{
    using namespace AscendC;
    using namespace ascend_pqc;
    uint32_t remaining = active;
    auto* a = (__ubuf__ uint32_t*)state.GetPhyAddr();
    auto* b = (__ubuf__ uint32_t*)temp.GetPhyAddr();
    auto* c = (__ubuf__ uint32_t*)rc.GetPhyAddr();
    while (remaining) {
        PqcBatchPermutation(a, b, c);
        EtaReject(
            a, (__ubuf__ int32_t*)poly.GetPhyAddr(), (__ubuf__ uint32_t*)cursors.GetPhyAddr(), active, eta, nullptr);
        PipeBarrier<PIPE_ALL>();
        remaining = 0;
#pragma nounroll
        for (uint32_t s = 0; s < active; ++s)
            if (cursors.GetValue(s) < 256)
                ++remaining;
    }
}

/** S2 批采样：写出稠密多项式与 SK 打包字节。 */
__aicore__ inline void MldsaS2StoreGroup(
    GM_ADDR workspace, GM_ADDR secretKey, PqcMldsaKeygenTiling t, uint32_t first, uint32_t active, uint32_t per,
    AscendC::LocalTensor<int32_t> poly, AscendC::LocalTensor<int32_t> dense, AscendC::LocalTensor<uint32_t> packed)
{
    using namespace AscendC;
    using namespace ascend_pqc;
    if (per == 0U)
        return;
#pragma nounroll
    for (uint32_t s = 0; s < active; ++s) {
        uint32_t req = (first + s) / per, nonce = (first + s) % per + t.l;
        EtaGatherPolynomial((__ubuf__ int32_t*)dense.GetPhyAddr(), (__ubuf__ int32_t*)poly.GetPhyAddr(), s);
        PipeBarrier<PIPE_ALL>();
        GlobalTensor<int32_t> out;
        out.SetGlobalBuffer(
            (__gm__ int32_t*)(workspace + uint64_t(req) * kMldsaKeygenWorkspaceBytes + kMldsaKeygenS2Offset) +
            (nonce - t.l) * 256);
        DataCopy(out, dense, 256);
        EtaPack((__ubuf__ uint32_t*)packed.GetPhyAddr(), (__ubuf__ int32_t*)dense.GetPhyAddr(), t.eta);
        PipeBarrier<PIPE_ALL>();
        GlobalTensor<uint32_t> sk;
        sk.SetGlobalBuffer(
            (__gm__ uint32_t*)(secretKey + uint64_t(req) * t.secretKeyBytes + 128 + nonce * t.etaPackedBytes));
        DataCopy(sk, packed, t.etaPackedBytes / 4);
        PipeBarrier<PIPE_ALL>();
    }
}

extern "C" __global__ __aicore__ void mldsa_keygen_noise_s2_batch(
    GM_ADDR workspace, GM_ADDR secretKey, PqcMldsaKeygenTiling t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    if ASCEND_IS_AIC {
        return;
    }
    using namespace AscendC;
    using namespace ascend_pqc;
    TPipe pipe;
    TBuf<TPosition::VECCALC> stateB, tempB, rcB, seedB, polyB, denseB, countB, packedB, lutB;
    pipe.InitBuffer(stateB, 12800);
    pipe.InitBuffer(tempB, 3840 * 4);
    pipe.InitBuffer(rcB, 512);
    pipe.InitBuffer(seedB, 1 ? 1088 : 64);
    pipe.InitBuffer(polyB, 65536);
    pipe.InitBuffer(denseB, 1024);
    pipe.InitBuffer(countB, 256);
    pipe.InitBuffer(packedB, 128);
    auto state = stateB.Get<uint32_t>(), temp = tempB.Get<uint32_t>(), rc = rcB.Get<uint32_t>(),
         cursors = countB.Get<uint32_t>();
#pragma nounroll
    for (uint32_t r = 0; r < 24; ++r) {
        rc.SetValue(2 * r, uint32_t(sha3::RoundConstants[r]));
        rc.SetValue(2 * r + 1, uint32_t(sha3::RoundConstants[r] >> 32));
    }
    const uint32_t per = t.k, tasks = t.batch * per, groups = (tasks + 63) / 64;
#pragma nounroll
    for (uint32_t group = GetBlockIdx(); group < groups; group += t.coreCount) {
        uint32_t first = group * 64, active = tasks - first < 64 ? tasks - first : 64;
        MldsaS2InitGroup(workspace, first, active, per, t.l, state, seedB.Get<uint32_t>(), cursors);
        MldsaS2Reject(active, t.eta, state, temp, rc, polyB.Get<int32_t>(), cursors);
        MldsaS2StoreGroup(
            workspace, secretKey, t, first, active, per, polyB.Get<int32_t>(), denseB.Get<int32_t>(),
            packedB.Get<uint32_t>());
    }
    Duplicate(state, 0U, 3200);
    Duplicate(temp, 0U, 3840);
    Duplicate(seedB.Get<uint32_t>(), 0U, 1 ? 272 : 16);
    Duplicate(polyB.Get<int32_t>(), 0, 16384);
    Duplicate(denseB.Get<int32_t>(), 0, 256);
    Duplicate(cursors, 0U, 64);
    Duplicate(packedB.Get<uint32_t>(), 0U, 32);
    PipeBarrier<PIPE_ALL>();
#endif
}
