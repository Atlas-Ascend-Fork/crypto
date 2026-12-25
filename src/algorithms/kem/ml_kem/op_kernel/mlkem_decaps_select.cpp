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
 * ML-KEM batch Decaps CCA constant-time select kernel.
 *
 * Compare the original ct with the re-encrypted ct; emit the real ss on match, otherwise the PRF fallback.
 * Kept separate from decrypt / re-encaps so selection is not mixed into the decrypt loop.
 */
/* 本翻译单元是设备 kernel，tiling 辅助函数需要 __aicore__。 */
#define MLKEM_KERNEL_TU 1
#include "kernel_operator.h"
#include "mlkem_ascend950_batch_math_constants.hpp"
#include "mlkem_flow_tiling.hpp"
#include "mlkem_device_core.hpp"
#include "mlkem_codec_vf.hpp"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace {
__simd_vf__ inline void SelectSecret(__ubuf__ uint32_t* out,
                                     __ubuf__ uint32_t* good,
                                     __ubuf__ uint32_t* fallback,
                                     uint32_t reject) {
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
__aicore__ inline void DecapsSelectRequest(
    GM_ADDR input, GM_ADDR reencrypted, GM_ADDR preStatus, GM_ADDR status, GM_ADDR output, uint32_t r, uint32_t ct,
    uint32_t sk, AscendC::LocalTensor<uint32_t> ab, AscendC::LocalTensor<uint32_t> bb, AscendC::LocalTensor<uint32_t> mb,
    AscendC::LocalTensor<uint32_t> kb, AscendC::LocalTensor<int32_t> sb, AscendC::LocalTensor<uint32_t> fallbackIn,
    AscendC::LocalTensor<uint32_t> fallbackOut)
{
    using namespace AscendC;
    GlobalTensor<uint32_t> a, b, src, dst;
    GlobalTensor<int32_t> code, finalStatus;
    a.SetGlobalBuffer((__gm__ uint32_t*)(input + uint64_t(r) * (sk + ct) + sk));
    b.SetGlobalBuffer((__gm__ uint32_t*)(reencrypted + uint64_t(r) * (ct + 32)));
    DataCopy(ab, a, ct / 4);
    DataCopy(bb, b, ct / 4);
    PipeBarrier<PIPE_ALL>();
    ascend_pqc::MlKemDifferentVF(
        (__ubuf__ uint32_t*)ab.GetPhyAddr(), (__ubuf__ uint32_t*)bb.GetPhyAddr(), (__ubuf__ uint32_t*)mb.GetPhyAddr(),
        ct / 4);
    PipeBarrier<PIPE_ALL>();
    const uint32_t difference = mb.GetValue(0);
    const uint32_t reject = 0U - ((difference | (0U - difference)) >> 31);
    src.SetGlobalBuffer((__gm__ uint32_t*)(reencrypted + uint64_t(r) * (ct + 32) + ct));
    DataCopy(kb, src, 8);
    /* Implicit rejection is J(z || c). The hash-cache kernel that used to
     * publish this value is not in this component, so compute it here. */
    GlobalTensor<uint32_t> skGm;
    skGm.SetGlobalBuffer((__gm__ uint32_t*)(input + uint64_t(r) * (sk + ct)));
    DataCopy(fallbackIn, skGm[(sk - 32) / 4], 8);
    DataCopy(fallbackIn[8], a, ct / 4);
    PipeBarrier<PIPE_ALL>();
    // fallbackIn 按 uint32 计下标。z 占前 8 个元素，密文从元素 8 开始；写成 32 会从错误字节起算 J(z||c)。
    pqc_mlkem_device::hash2(
        (__ubuf__ uint8_t*)fallbackOut.GetPhyAddr(), 32, (__ubuf__ uint8_t*)fallbackIn.GetPhyAddr(), 32,
        (__ubuf__ uint8_t*)fallbackIn[8].GetPhyAddr(), int(ct), 136, 31);
    PipeBarrier<PIPE_ALL>();
    for (int i = 0; i < 8; ++i)
        kb.SetValue(56 + i, fallbackOut.GetValue(i));
    PipeBarrier<PIPE_ALL>();
    SelectSecret(
        (__ubuf__ uint32_t*)kb[8].GetPhyAddr(), (__ubuf__ uint32_t*)kb.GetPhyAddr(),
        (__ubuf__ uint32_t*)kb[56].GetPhyAddr(), reject);
    PipeBarrier<PIPE_ALL>();
    dst.SetGlobalBuffer((__gm__ uint32_t*)(output + uint64_t(r) * 32));
    DataCopy(dst, kb[8], 8);
    // Keep the Section 7.3 hash-check code. Ciphertext mismatch does not
    // change this status; the shared secret was already selected by mask.
    code.SetGlobalBuffer((__gm__ int32_t*)(preStatus + uint64_t(r) * 32));
    DataCopy(sb, code, 8);
    PipeBarrier<PIPE_ALL>();
    finalStatus.SetGlobalBuffer((__gm__ int32_t*)(status + uint64_t(r) * 32));
    DataCopy(finalStatus, sb, 8);
    PipeBarrier<PIPE_ALL>();
}
} // namespace
#endif
// Device entry: batch Decaps CCA select; compare CT with re-encrypted CT and emit ss.
extern "C" __global__ __aicore__ void mlkem_decaps_select(GM_ADDR input,
                                                          GM_ADDR reencrypted,
                                                          GM_ADDR preStatus,
                                                          GM_ADDR status,
                                                          GM_ADDR output,
                                                          GM_ADDR matrix,
                                                          PqcMlkemFlowTiling t) {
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
    TBuf<TPosition::VECCALC> fallbackIn, fallbackOut;
    pipe.InitBuffer(fallbackIn, 2048);
    pipe.InitBuffer(fallbackOut, 32);
    const uint32_t ct = CiphertextBytes(t.parameterSet), sk = SecretKeyBytes(t.parameterSet);
    (void)matrix;
    for (uint32_t r = GetBlockIdx(); r < uint32_t(t.batch); r += t.blocks)
        DecapsSelectRequest(
            input, reencrypted, preStatus, status, output, r, ct, sk, ab.Get<uint32_t>(), bb.Get<uint32_t>(),
            mb.Get<uint32_t>(), kb.Get<uint32_t>(), sb.Get<int32_t>(), fallbackIn.Get<uint32_t>(),
            fallbackOut.Get<uint32_t>());
    Duplicate(ab.Get<uint32_t>(), 0U, 512);
    Duplicate(bb.Get<uint32_t>(), 0U, 512);
    Duplicate(kb.Get<uint32_t>(), 0U, 128);
    Duplicate(mb.Get<uint32_t>(), 0U, 64);
    PipeBarrier<PIPE_ALL>();
#endif
}
