/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Final Cube -> exact R8 finish ring kernel. Each AIC owns all four planes.
// ASCENDC_CUBE_ONLY selects local MatmulImpl, not the AIV KFC client/server.
#include "ring_matmul_common.h"
#include "ntt_final_ub.h"
#include "ntt_input.h"
using namespace AscendC;

namespace {

template <int Layout>
__aicore__ inline uint32_t final_input_offset(uint32_t i)
{
    return Layout == 2 ? turbofhe_npu::FinishUB<false>::input[i] : i * 2048U;
}

template <int Layout>
__aicore__ inline uint32_t final_work_offset(uint32_t i)
{
    return Layout == 2 ? turbofhe_npu::FinishUB<false>::work[i] : i * 2048U;
}

template <int Layout>
__aicore__ inline void finish_aiv_audit(
    TQue<TPosition::VECIN, 1>& iq, TQue<TPosition::VECOUT, 1>& oq, LocalTensor<int32_t>& p, GM_ADDR output,
    uint32_t output_offset)
{
    auto in = iq.AllocTensor<int32_t>();
    auto y = oq.AllocTensor<int32_t>();
    GlobalTensor<uint32_t> addresses;
    addresses.SetGlobalBuffer((__gm__ uint32_t*)output);
    const uint32_t at = GetBlockIdx() * 64U;
    addresses.SetValue(at, uint32_t(in.GetPhyAddr()));
    addresses.SetValue(at + 1U, uint32_t(y.GetPhyAddr()));
    addresses.SetValue(at + 2U, uint32_t(p.GetPhyAddr()));
    addresses.SetValue(at + 3U, GetSubBlockIdx());
    for (uint32_t i = 0U; i < 6U; ++i) {
        addresses.SetValue(at + 4U + i, uint32_t(in[final_input_offset<Layout>(i)].GetPhyAddr()));
    }
    for (uint32_t i = 0U; i < 12U; ++i) {
        addresses.SetValue(at + 10U + i, uint32_t(p[final_work_offset<Layout>(i)].GetPhyAddr()));
    }
    addresses.SetValue(at + 22U, uint32_t(y[output_offset].GetPhyAddr()));
    finish_address_audit_queues(addresses, iq, in, oq, y);
}

template <int Layout, uint32_t T>
__aicore__ inline void finish_aiv_tile(
    TQue<TPosition::VECIN, 1>& iq, TQue<TPosition::VECOUT, 1>& oq, LocalTensor<int32_t>& p, GlobalTensor<int32_t>& c,
    GlobalTensor<int32_t>& out, uint64_t slot_base, uint32_t oa, uint64_t r, uint64_t limb, uint64_t limbs, uint32_t q,
    uint64_t ratio, uint32_t tm, uint32_t output_offset, bool release_input)
{
    constexpr uint32_t D = 256U;
    constexpr uint32_t R = 8U;
    auto in = iq.AllocTensor<int32_t>();
    DataCopyParams cp{R, D / 8U, 3U * D / 8U, 0U};
    for (uint32_t byte = 0U; byte < 4U; ++byte) {
        DataCopy(in[final_input_offset<Layout>(byte)], c[slot_base + r * 1024U + byte * 256U], cp);
    }
    iq.EnQue(in);
    if (release_input && r + 2U * R >= tm) {
        CrossCoreSetFlag<2, PIPE_MTE2>(9);
    }
    in = iq.DeQue<int32_t>();
    auto y = oq.AllocTensor<int32_t>();
    auto result = y[output_offset];
    if constexpr (Layout == 2) {
        turbofhe_npu::finish_final_ub<T>(p, in, result, q, ratio);
    } else {
        turbofhe_npu::finish_ntt<T, false>(
            p, in, in, p.ReinterpretCast<uint32_t>(), p.ReinterpretCast<uint32_t>(), p, p, result, in, in, q, ratio);
    }
    iq.FreeTensor(in);
    oq.EnQue(y);
    y = oq.DeQue<int32_t>();
    const uint64_t row = oa + r;
    const uint64_t batch_index = row / 256U;
    const uint64_t poly_row = row % 256U;
    DataCopy(out[(batch_index * limbs + limb) * 65536U + poly_row * 256U], y[output_offset], T);
    oq.FreeTensor(y);
}

template <int Layout, uint32_t T>
__aicore__ inline void finish_aiv_run_tasks(
    TQue<TPosition::VECIN, 1>& iq, TQue<TPosition::VECOUT, 1>& oq, LocalTensor<int32_t>& p, const RingDispatch& rd,
    GM_ADDR output, GM_ADDR slots, GM_ADDR moduli, GM_ADDR ratios, uint64_t limbs, uint64_t groups,
    uint32_t output_offset)
{
    constexpr uint32_t R = 8U;
    GlobalTensor<int32_t> c, out;
    GlobalTensor<uint32_t> qg;
    GlobalTensor<uint64_t> mu;
    c.SetGlobalBuffer((__gm__ int32_t*)slots);
    out.SetGlobalBuffer((__gm__ int32_t*)output);
    qg.SetGlobalBuffer((__gm__ uint32_t*)moduli);
    mu.SetGlobalBuffer((__gm__ uint64_t*)ratios);
    uint64_t iteration = 0U;
    for (uint64_t task = rd.group; task < rd.total; task += groups, ++iteration) {
        const RingTaskInfo info = begin_ring_aiv_task(rd, task, iteration, groups, R, qg, mu);
        for (uint64_t r = GetSubBlockIdx() * R; r < info.tm; r += 2U * R) {
            finish_aiv_tile<Layout, T>(
                iq, oq, p, c, out, info.slot_base, info.oa, r, info.limb, limbs, info.q, info.ratio, info.tm,
                output_offset, info.release_input);
        }
        if (!info.release_input) {
            CrossCoreSetFlag<2, PIPE_MTE3>(9);
        }
    }
}

template <int Layout>
__aicore__ inline void finish_aiv_loop(
    TPipe& pipe, const RingDispatch& rd, GM_ADDR output, GM_ADDR slots, GM_ADDR moduli, GM_ADDR ratios, uint64_t limbs,
    uint64_t groups)
{
    constexpr uint32_t T = 256U * 8U;
    TQue<TPosition::VECIN, 1> iq;
    TQue<TPosition::VECOUT, 1> oq;
    TBuf<TPosition::VECCALC> scratch;
    using namespace turbofhe_npu;
    const uint32_t input_bytes = Layout ? FinishUB<false>::iq_bytes : 6U * T * 4U;
    const uint32_t output_bytes = Layout ? FinishUB<false>::oq_bytes : T * 4U;
    const uint32_t scratch_bytes = Layout ? FinishUB<false>::scratch_bytes : ntt_total_scratch_vectors * T * 4U;
    pipe.InitBuffer(iq, 1, input_bytes);
    pipe.InitBuffer(oq, 1, output_bytes);
    pipe.InitBuffer(scratch, scratch_bytes);
    const uint32_t output_offset = Layout == 2 ? FinishUB<false>::output_offset : 0U;
    auto p = scratch.Get<int32_t>();
    if (rd.address_audit) {
        finish_aiv_audit<Layout>(iq, oq, p, output, output_offset);
        return;
    }
    finish_aiv_run_tasks<Layout, T>(iq, oq, p, rd, output, slots, moduli, ratios, limbs, groups, output_offset);
}

template <int Layout>
__aicore__ inline void finish_ub_body(
    GM_ADDR packed, GM_ADDR weights, GM_ADDR output, GM_ADDR slots, GM_ADDR moduli, GM_ADDR ratios, uint64_t limbs,
    uint64_t groups, uint64_t overlap, GM_ADDR tiling_gm)
{
    RingDispatch rd = init_ring_dispatch(tiling_gm, limbs, overlap);
    if (!rd.active) {
        return;
    }
    TPipe pipe;
    if ASCEND_IS_AIC {
        run_aic_ring_producer(pipe, rd, packed, weights, slots, groups);
    } else {
        finish_aiv_loop<Layout>(pipe, rd, output, slots, moduli, ratios, limbs, groups);
    }
}

} // namespace

extern "C" __global__ __aicore__ void ef_matmul_finish_ring(
    GM_ADDR packed, GM_ADDR weights, GM_ADDR output, GM_ADDR slots, GM_ADDR moduli, GM_ADDR ratios, GM_ADDR original,
    GM_ADDR inverses, uint64_t batch, uint64_t limbs, uint64_t original_limbs, uint64_t groups, uint64_t overlap,
    GM_ADDR workspace, GM_ADDR tiling_gm)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    (void)original;
    (void)inverses;
    (void)batch;
    (void)original_limbs;
    (void)workspace;
    const uint64_t layout = (overlap >> 8) & 3U;
    if (layout == 2U) {
        finish_ub_body<2>(packed, weights, output, slots, moduli, ratios, limbs, groups, overlap, tiling_gm);
    } else if (layout == 1U) {
        finish_ub_body<1>(packed, weights, output, slots, moduli, ratios, limbs, groups, overlap, tiling_gm);
    } else {
        finish_ub_body<0>(packed, weights, output, slots, moduli, ratios, limbs, groups, overlap, tiling_gm);
    }
}
