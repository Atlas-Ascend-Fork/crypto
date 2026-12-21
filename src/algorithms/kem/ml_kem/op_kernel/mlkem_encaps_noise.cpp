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
#define PQC_ENCAPS_FN __aicore__ inline
#include "../op_host/mlkem_encaps_noise_tiling.hpp"
#include "../../../../primitives/keccak/op_host/pqc/sha3_tiling.hpp"
#include "../../../../primitives/keccak/op_kernel/pqc/batch_permutation.hpp"
#include "mlkem_noise_seed.hpp"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace {
__simd_vf__ inline void KemNoiseCbd(__ubuf__ uint32_t* prf, __ubuf__ int32_t* poly, uint32_t eta)
{
    using namespace AscendC::Reg;
    MaskReg m = CreateMask<uint32_t>();
#pragma nounroll
    for (uint16_t i = 0; i < (eta == 2 ? 32 : 64); ++i) {
        RegTensor<uint32_t> a, b, c, d, u, v;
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
#pragma unroll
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
            Duplicate(q, 3329);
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
#pragma clang optimize off
using namespace AscendC;
struct KemNoiseBatch {
    GM_ADDR cache;
    PqcMlkemEncapsNoiseTiling t;
    TPipe pipe;
    TBuf<TPosition::VECCALC> sb, tb, cb, seedB, prfB, polyB, denseB;
    __aicore__ inline void Init()
    {
        pipe.InitBuffer(sb, 12800);
        pipe.InitBuffer(tb, PQC_BATCH_TEMP_WORDS * 4);
        pipe.InitBuffer(cb, 512);
        pipe.InitBuffer(seedB, 1024);
        pipe.InitBuffer(prfB, 12288);
        pipe.InitBuffer(polyB, 65536);
        pipe.InitBuffer(denseB, 65536);
        auto rc = cb.Get<uint32_t>();
        ascend_pqc::InitBatchRoundConstants(rc);
    }
    __aicore__ inline void Generate(uint32_t start, uint32_t active, uint32_t per, uint32_t nonceBase, uint32_t eta)
    {
        auto state = sb.Get<uint32_t>(), temp = tb.Get<uint32_t>(), rc = cb.Get<uint32_t>(), prf = prfB.Get<uint32_t>();
        const uint32_t firstRequest = start / per, requests = (start % per + active + per - 1) / per;
        Duplicate(state, 0U, 3200);
        Duplicate(seedB.Get<uint32_t>(), 0U, 256);
        PipeBarrier<PIPE_ALL>();
#pragma nounroll
        for (uint32_t request = 0; request < requests; ++request) {
            GlobalTensor<uint32_t> seed;
            seed.SetGlobalBuffer((__gm__ uint32_t*)(cache + t.krOffset + uint64_t(firstRequest + request) * 64 + 32));
            DataCopy(seedB.Get<uint32_t>()[request * 8], seed, 8);
        }
        PipeBarrier<PIPE_ALL>();
        asc_vf_call<ascend_pqc::EncapsNoiseSeedInit>(
            (__ubuf__ uint32_t*)state.GetPhyAddr(), (__ubuf__ uint32_t*)seedB.Get<uint32_t>().GetPhyAddr(), start % per,
            per, active, nonceBase);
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
        KemNoiseCbd((__ubuf__ uint32_t*)prf.GetPhyAddr(), (__ubuf__ int32_t*)polyB.Get<int32_t>().GetPhyAddr(), eta);
        PipeBarrier<PIPE_ALL>();
        KemNoiseTranspose(
            (__ubuf__ int32_t*)polyB.Get<int32_t>().GetPhyAddr(), (__ubuf__ int32_t*)denseB.Get<int32_t>().GetPhyAddr(),
            active);
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void Store(uint32_t start, uint32_t active, uint32_t per, uint32_t nonceBase, uint32_t phase)
    {
#pragma nounroll
        for (uint32_t lane = 0; lane < active; ++lane) {
            const uint32_t request = (start + lane) / per, nonce = (start + lane) % per + nonceBase;
            GlobalTensor<int32_t> out;
            out.SetGlobalBuffer(
                (__gm__ int32_t*)(cache + t.rawOffset +
                                  (uint64_t(request) * t.rawPer + nonce - (t.mode == 4 ? t.k : 0)) * 1024));
            DataCopy(out, denseB.Get<int32_t>()[lane * 256], 256);
            if (!phase && t.mode == 2) {
                out.SetGlobalBuffer((__gm__ int32_t*)(cache + t.rhatOffset + (uint64_t(request) * t.k + nonce) * 1024));
                DataCopy(out, denseB.Get<int32_t>()[lane * 256], 256);
            }
        }
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void Run()
    {
        Init();
        // Modes1/2 preserve both stages. Mode4 computes only E nonce k..2k,
        // all eta2; the mixed R kernel directly packs signed CBD into L1 NZ.
#pragma nounroll
        for (uint32_t phase = t.mode == 4 ? 1U : 0U; phase < 2; ++phase) {
            const uint32_t per = phase ? t.k + 1 : t.k, nonceBase = phase ? t.k : 0;
            const uint32_t eta = !phase && t.k == 2 ? 3 : 2, tasks = t.batch * per, groups = (tasks + 63) / 64;
#pragma nounroll
            for (uint32_t group = GetBlockIdx(); group < groups; group += t.blocks) {
                const uint32_t start = group * 64, active = tasks - start < 64 ? tasks - start : 64;
                Generate(start, active, per, nonceBase, eta);
                Store(start, active, per, nonceBase, phase);
            }
        }
        auto state = sb.Get<uint32_t>(), temp = tb.Get<uint32_t>(), rc = cb.Get<uint32_t>(), prf = prfB.Get<uint32_t>();
        Duplicate(state, 0U, 3200);
        Duplicate(temp, 0U, PQC_BATCH_TEMP_WORDS);
        Duplicate(rc, 0U, 128);
        Duplicate(seedB.Get<uint32_t>(), 0U, 256);
        Duplicate(prf, 0U, 3072);
        Duplicate(polyB.Get<int32_t>(), 0, 16384);
        Duplicate(denseB.Get<int32_t>(), 0, 16384);
        PipeBarrier<PIPE_ALL>();
    }
};
} // namespace
#endif
extern "C" __global__ __aicore__ void mlkem_encaps_noise(GM_ADDR cache, PqcMlkemEncapsNoiseTiling t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    if ASCEND_IS_AIV {
        if (pqc_mlkem_encnoise::Valid(t)) {
            KemNoiseBatch batch;
            batch.cache = cache;
            batch.t = t;
            batch.Run();
        }
    }
#endif
}
