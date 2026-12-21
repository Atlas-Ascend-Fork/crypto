/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_operator.h"
#define PQC_MLKEM_TILING_FN __aicore__ inline
#include "../op_host/mlkem_flow_tiling.hpp"
#include "mlkem_difference.hpp"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace {
__aicore__ inline uint32_t RejectionMask(
    GM_ADDR ciphertext, GM_ADDR candidate, uint32_t ct, AscendC::TBuf<AscendC::TPosition::VECCALC>& ab,
    AscendC::TBuf<AscendC::TPosition::VECCALC>& bb, AscendC::TBuf<AscendC::TPosition::VECCALC>& mb)
{
    using namespace AscendC;
    GlobalTensor<uint32_t> a, b;
    a.SetGlobalBuffer((__gm__ uint32_t*)ciphertext);
    b.SetGlobalBuffer((__gm__ uint32_t*)candidate);
    DataCopy(ab.Get<uint32_t>(), a, ct / 4);
    DataCopy(bb.Get<uint32_t>(), b, ct / 4);
    PipeBarrier<PIPE_ALL>();
    ascend_pqc::MlKemDifferentVF(
        (__ubuf__ uint32_t*)ab.Get<uint32_t>().GetPhyAddr(), (__ubuf__ uint32_t*)bb.Get<uint32_t>().GetPhyAddr(),
        (__ubuf__ uint32_t*)mb.Get<uint32_t>().GetPhyAddr(), ct / 4);
    PipeBarrier<PIPE_ALL>();
    const uint32_t difference = mb.Get<uint32_t>().GetValue(0);
    return 0U - ((difference | (0U - difference)) >> 31);
}
__simd_vf__ inline void SelectSecret(
    __ubuf__ uint32_t* out, __ubuf__ uint32_t* good, __ubuf__ uint32_t* fallback, uint32_t reject)
{
    using namespace AscendC::Reg;
    uint32_t count = 8;
    MaskReg mask = UpdateMask<uint32_t>(count);
    RegTensor<uint32_t> a, b, c, t;
    LoadAlign(a, good);
    LoadAlign(b, fallback);
    Duplicate(c, reject);
    Xor(t, a, b, mask);
    And(t, t, c, mask);
    Xor(a, a, t, mask);
    StoreAlign(out, a, mask);
}
} // namespace
#endif
extern "C" __global__ __aicore__ void mlkem_decaps_select(
    GM_ADDR input, GM_ADDR reencrypted, GM_ADDR preStatus, GM_ADDR status, GM_ADDR output, GM_ADDR matrix,
    PqcMlkemFlowTiling t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    if ASCEND_IS_AIC {
        return;
    }
    using namespace AscendC;
    using namespace pqc_mlkem_flow;
    TPipe pipe;
    TBuf<TPosition::VECCALC> ab, bb, mb, kb, sb;
    pipe.InitBuffer(ab, 2048);
    pipe.InitBuffer(bb, 2048);
    pipe.InitBuffer(mb, 256);
    pipe.InitBuffer(kb, 512);
    pipe.InitBuffer(sb, 32);
    const uint32_t ct = CiphertextBytes(t.parameterSet), sk = SecretKeyBytes(t.parameterSet);
    for (uint32_t r = GetBlockIdx(); r < uint32_t(t.batch); r += t.blocks) {
        GlobalTensor<uint32_t> src, dst;
        GlobalTensor<int32_t> code, finalStatus;
        const uint32_t reject =
            RejectionMask(input + uint64_t(r) * (sk + ct) + sk, reencrypted + uint64_t(r) * (ct + 32), ct, ab, bb, mb);
        src.SetGlobalBuffer((__gm__ uint32_t*)(reencrypted + uint64_t(r) * (ct + 32) + ct));
        DataCopy(kb.Get<uint32_t>(), src, 8);
        src.SetGlobalBuffer(
            (__gm__ uint32_t*)(matrix + uint64_t(t.batch) * (MatrixStride(t.parameterSet) + 32) + uint64_t(r) * 32));
        DataCopy(kb.Get<uint32_t>()[64 - 8], src, 8);
        PipeBarrier<PIPE_ALL>();
        SelectSecret(
            (__ubuf__ uint32_t*)kb.Get<uint32_t>()[8].GetPhyAddr(), (__ubuf__ uint32_t*)kb.Get<uint32_t>().GetPhyAddr(),
            (__ubuf__ uint32_t*)kb.Get<uint32_t>()[56].GetPhyAddr(), reject);
        PipeBarrier<PIPE_ALL>();
        dst.SetGlobalBuffer((__gm__ uint32_t*)(output + uint64_t(r) * 32));
        DataCopy(dst, kb.Get<uint32_t>()[8], 8);
        code.SetGlobalBuffer((__gm__ int32_t*)(preStatus + uint64_t(r) * 32));
        DataCopy(sb.Get<int32_t>(), code, 8);
        PipeBarrier<PIPE_ALL>();
        finalStatus.SetGlobalBuffer((__gm__ int32_t*)(status + uint64_t(r) * 32));
        DataCopy(finalStatus, sb.Get<int32_t>(), 8);
        PipeBarrier<PIPE_ALL>();
    }
    Duplicate(ab.Get<uint32_t>(), 0U, 512);
    Duplicate(bb.Get<uint32_t>(), 0U, 512);
    Duplicate(kb.Get<uint32_t>(), 0U, 128);
    Duplicate(mb.Get<uint32_t>(), 0U, 64);
    PipeBarrier<PIPE_ALL>();
#endif
}
