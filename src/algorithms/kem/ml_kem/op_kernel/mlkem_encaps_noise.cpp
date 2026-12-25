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
 * ML-KEM batch device component (Ascend 950 AIV/AIC).
 * Used by encaps/decaps/keygen kernels or the host runtime; see in-file entries and macros.
 */
/* 本翻译单元是设备 kernel，tiling 辅助函数需要 __aicore__。 */
#define MLKEM_KERNEL_TU 1
#include "mlkem_ascend950_batch_math_constants.hpp"
#include "kernel_operator.h"
#include "mlkem_encaps_noise_tiling.hpp"
#include "pqc_sha3_tiling.hpp"
#include "mlkem_ascend950_batch_keccak_permutation.hpp"
#include "mlkem_encaps_noise_seed.hpp"
#include "mlkem_encnoise_kernel_gate.hpp"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace {
__simd_callee__ inline void KemNoiseCbdSums(
    AscendC::Reg::RegTensor<uint32_t>& d, __ubuf__ uint32_t* prf, uint32_t eta, uint16_t i, AscendC::Reg::MaskReg& m)
{
    using namespace AscendC::Reg;
    RegTensor<uint32_t> a, b, c, u;
    if (eta == 2) {
        LoadAlign(a, prf + i * 64);
        Duplicate(c, 0x55555555U);
        And(d, a, c, m);
        ShiftRights(a, a, int16_t(1), m);
        And(a, a, c, m);
        Add(d, d, a, m);
    } else {
        const uint16_t pos = i * 3, shift = (pos % 4) * 8;
        LoadAlign(a, prf + (pos / 4) * 64);
        ShiftRights(u, a, int16_t(shift), m);
        if (shift > 8) {
            LoadAlign(b, prf + (pos / 4 + 1) * 64);
            ShiftLefts(b, b, int16_t(32 - shift), m);
            Or(u, u, b, m);
        }
        Duplicate(c, 0x249249U);
        And(d, u, c, m);
        ShiftRights(a, u, int16_t(1), m);
        And(a, a, c, m);
        Add(d, d, a, m);
        ShiftRights(a, u, int16_t(2), m);
        And(a, a, c, m);
        Add(d, d, a, m);
    }
}
__simd_vf__ inline void KemNoiseCbd(__ubuf__ uint32_t* prf, __ubuf__ int32_t* poly, uint32_t eta)
{
    using namespace AscendC::Reg;
    MaskReg m = CreateMask<uint32_t>();
#pragma nounroll
    for (uint16_t i = 0; i < (eta == 2 ? 32 : 64); ++i) {
        RegTensor<uint32_t> c, d, u, v;
        KemNoiseCbdSums(d, prf, eta, i, m);
        // The trip count depends on runtime eta, so bisheng cannot honor unroll.
        for (uint16_t j = 0; j < (eta == 2 ? 8 : 4); ++j) {
            const uint16_t step = eta == 2 ? 4 : 6;
            ShiftRights(u, d, int16_t(step * j), m);
            ShiftRights(v, d, int16_t(step * j + eta), m);
            Duplicate(c, uint32_t((1U << eta) - 1));
            And(u, u, c, m);
            And(v, v, c, m);
            RegTensor<int32_t> x, h, q;
            Sub(x, (RegTensor<int32_t>&)u, (RegTensor<int32_t>&)v, m);
            ShiftRights(h, x, int16_t(31), m);
            Duplicate(q, kMlKemModulus);
            And(h, h, q, m);
            Add(x, x, h, m);
            StoreAlign(poly + (i * (eta == 2 ? 8 : 4) + j) * 64, x, m);
        }
    }
}
__simd_vf__ inline void KemNoiseTranspose(__ubuf__ int32_t* source, __ubuf__ int32_t* dest, uint32_t active)
{
    using namespace AscendC::Reg;
    MaskReg m = CreateMask<int32_t>();
    RegTensor<uint32_t> offsets, index;
    RegTensor<int32_t> value;
    Arange((RegTensor<int32_t>&)offsets, int32_t(0));
    ShiftLefts(offsets, offsets, int16_t(6), m);
#pragma nounroll
    for (uint16_t s = 0; s < active; ++s) {
#pragma nounroll
        for (uint16_t chunk = 0; chunk < 4; ++chunk) {
            Adds(index, offsets, uint32_t(chunk * 4096 + s), m);
            Gather(value, source, index, m);
            StoreAlign(dest + s * 256 + chunk * 64, value, m);
        }
    }
}
} // namespace
#endif
#pragma clang optimize off
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
__aicore__ inline void EncapsNoiseStoreGroup(
    GM_ADDR cache, PqcMlkemEncapsNoiseTiling t, AscendC::LocalTensor<int32_t> dense, uint32_t start, uint32_t active,
    uint32_t per, uint32_t nonceBase, uint32_t phase)
{
    using namespace AscendC;
#pragma nounroll
    for (uint32_t lane = 0; lane < active; ++lane) {
        const uint32_t request = (start + lane) / per, nonce = (start + lane) % per + nonceBase;
        GlobalTensor<int32_t> out;
        out.SetGlobalBuffer(
            (__gm__ int32_t*)(cache + t.rawOffset +
                              (uint64_t(request) * t.rawPer + nonce - (t.mode == 4 ? t.k : 0)) * 1024));
        DataCopy(out, dense[lane * 256], 256);
        if (!phase && t.mode == 2) {
            out.SetGlobalBuffer((__gm__ int32_t*)(cache + t.rhatOffset + (uint64_t(request) * t.k + nonce) * 1024));
            DataCopy(out, dense[lane * 256], 256);
        }
    }
    PipeBarrier<PIPE_ALL>();
}
__aicore__ inline void EncapsNoiseProcessGroup(
    GM_ADDR cache, PqcMlkemEncapsNoiseTiling t, AscendC::LocalTensor<uint32_t> state, AscendC::LocalTensor<uint32_t> temp,
    AscendC::LocalTensor<uint32_t> rc, AscendC::LocalTensor<uint32_t> seedB, AscendC::LocalTensor<uint32_t> prf,
    AscendC::LocalTensor<int32_t> poly, AscendC::LocalTensor<int32_t> dense, uint32_t group, uint32_t per,
    uint32_t nonceBase, uint32_t eta, uint32_t tasks, uint32_t phase)
{
    using namespace AscendC;
    const uint32_t start = group * 64, active = tasks - start < 64 ? tasks - start : 64;
    const uint32_t firstRequest = start / per, requests = (start % per + active + per - 1) / per;
    Duplicate(state, 0U, 3200);
    Duplicate(seedB, 0U, 256);
    PipeBarrier<PIPE_ALL>();
#pragma nounroll
    for (uint32_t request = 0; request < requests; ++request) {
        GlobalTensor<uint32_t> seed;
        seed.SetGlobalBuffer((__gm__ uint32_t*)(cache + t.krOffset + uint64_t(firstRequest + request) * 64 + 32));
        DataCopy(seedB[request * 8], seed, 8);
    }
    PipeBarrier<PIPE_ALL>();
    asc_vf_call<EncapsNoiseSeedInit>(
        (__ubuf__ uint32_t*)state.GetPhyAddr(), (__ubuf__ uint32_t*)seedB.GetPhyAddr(), start % per, per, active,
        nonceBase);
    PipeBarrier<PIPE_ALL>();
    PqcBatchPermutation(
        (__ubuf__ uint32_t*)state.GetPhyAddr(), (__ubuf__ uint32_t*)temp.GetPhyAddr(),
        (__ubuf__ uint32_t*)rc.GetPhyAddr());
    PipeBarrier<PIPE_ALL>();
    DataCopy(prf, state, (eta == 2 ? 32 : 34) * 64);
    PipeBarrier<PIPE_ALL>();
    if (eta == 3) {
        PqcBatchPermutation(
            (__ubuf__ uint32_t*)state.GetPhyAddr(), (__ubuf__ uint32_t*)temp.GetPhyAddr(),
            (__ubuf__ uint32_t*)rc.GetPhyAddr());
        PipeBarrier<PIPE_ALL>();
        DataCopy(prf[34 * 64], state, 14 * 64);
        PipeBarrier<PIPE_ALL>();
    }
    KemNoiseCbd((__ubuf__ uint32_t*)prf.GetPhyAddr(), (__ubuf__ int32_t*)poly.GetPhyAddr(), eta);
    PipeBarrier<PIPE_ALL>();
    KemNoiseTranspose((__ubuf__ int32_t*)poly.GetPhyAddr(), (__ubuf__ int32_t*)dense.GetPhyAddr(), active);
    PipeBarrier<PIPE_ALL>();
    EncapsNoiseStoreGroup(cache, t, dense, start, active, per, nonceBase, phase);
}
#endif
// Device entry: mlkem_encaps_noise; core mapping and parameters are in the file header and tiling.
extern "C" __global__ __aicore__ void mlkem_encaps_noise(GM_ADDR cache, PqcMlkemEncapsNoiseTiling t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    if (!MlKemEncNoiseAivReady(t))
        return;
    using namespace AscendC;
    TPipe pipe;
    TBuf<TPosition::VECCALC> sb, tb, cb, seedB, prfB, polyB, denseB;
    pipe.InitBuffer(sb, 12800);
    pipe.InitBuffer(tb, 3840 * 4); // Keccak scratch: 3200 state words plus 640 parity words
    pipe.InitBuffer(cb, 512);
    pipe.InitBuffer(seedB, 1024);
    pipe.InitBuffer(prfB, 12288);
    pipe.InitBuffer(polyB, 65536);
    pipe.InitBuffer(denseB, 65536);
    auto state = sb.Get<uint32_t>(), temp = tb.Get<uint32_t>(), rc = cb.Get<uint32_t>(), prf = prfB.Get<uint32_t>();
#pragma nounroll
    for (uint32_t r = 0; r < 24; ++r) {
        rc.SetValue(2 * r, uint32_t(ascend_pqc::sha3::RoundConstants[r]));
        rc.SetValue(2 * r + 1, uint32_t(ascend_pqc::sha3::RoundConstants[r] >> 32));
    }
    // Modes1/2 preserve both stages. Mode4 computes only E nonce k..2k,
    // all eta2; the mixed R kernel directly packs signed CBD into L1 NZ.
#pragma nounroll
    for (uint32_t phase = t.mode == 4 ? 1U : 0U; phase < 2; ++phase) {
        const uint32_t per = phase ? t.k + 1 : t.k, nonceBase = phase ? t.k : 0;
        const uint32_t eta = !phase && t.k == 2 ? 3 : 2, tasks = t.batch * per, groups = (tasks + 63) / 64;
#pragma nounroll
        for (uint32_t group = GetBlockIdx(); group < groups; group += t.blocks)
            EncapsNoiseProcessGroup(
                cache, t, state, temp, rc, seedB.Get<uint32_t>(), prf, polyB.Get<int32_t>(), denseB.Get<int32_t>(), group,
                per, nonceBase, eta, tasks, phase);
    }
    Duplicate(state, 0U, 3200);
    Duplicate(temp, 0U, 3840);
    Duplicate(rc, 0U, 128);
    Duplicate(seedB.Get<uint32_t>(), 0U, 256);
    Duplicate(prf, 0U, 3072);
    Duplicate(polyB.Get<int32_t>(), 0, 16384);
    Duplicate(denseB.Get<int32_t>(), 0, 16384);
    PipeBarrier<PIPE_ALL>();
#endif
}
