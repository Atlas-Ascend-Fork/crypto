/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ub_budget.h"
#ifndef TURBOFHE_NPU_EXECUTION_FAST_PATHS
#if __has_include("layered_options.h")
#include "layered_options.h"
#else
#define TURBOFHE_NPU_EXECUTION_FAST_PATHS 1
#endif
#endif
// First Cube -> exact middle reconstruction/twiddle/packing ring kernel.
// Input and output packed arrays MUST be disjoint.
#include "ring_matmul_common.h"
#include "byte_pack.h"
#include "ntt_input.h"
#include "ntt_middle_policy.h"
#include "ntt_middle_raw_pack.h"
#include "ntt_middle_ub.h"
using namespace AscendC;

namespace {

template <int Layout>
__aicore__ inline uint32_t middle_input_offset(uint32_t i)
{
    constexpr uint32_t T = 256U * turbofhe_npu::ntt_tile_rows;
    return Layout == 2 ? turbofhe_npu::middle_ub_input[i] : i * T;
}

template <int Layout, int Compact>
__aicore__ inline uint32_t middle_work_offset(uint32_t i)
{
    constexpr uint32_t T = 256U * turbofhe_npu::ntt_tile_rows;
    if constexpr (Compact != 0) {
        if (i == turbofhe_npu::ntt_total_scratch_vectors) {
            return turbofhe_npu::middle_compact_result;
        }
    }
    return Layout == 2 ? turbofhe_npu::middle_ub_work[i] : i * T;
}

template <int Layout, int Depth>
__aicore__ inline void middle_fill_fragment(
    TQue<TPosition::VECIN, Depth>& iq, LocalTensor<int32_t> in, GlobalTensor<int32_t>& c, GlobalTensor<int32_t>& tg,
    GlobalTensor<int32_t>& sg, uint64_t slot_base, uint64_t limb, uint64_t oa, uint64_t r, uint64_t tm,
    bool release_input)
{
    constexpr uint32_t D = 256U;
    constexpr uint32_t R = turbofhe_npu::ntt_tile_rows;
    constexpr uint32_t T = D * R;
    DataCopyParams cp{R, D / 8U, 3U * D / 8U, 0U};
    for (uint32_t b = 0U; b < 4U; ++b) {
        DataCopy(in[middle_input_offset<Layout>(b)], c[slot_base + r * 1024U + b * D], cp);
    }
    const uint64_t tw = (limb * D + (oa + r) % D) * D;
    DataCopy(in[middle_input_offset<Layout>(turbofhe_npu::ntt_extra_input_slot)], tg[tw], T);
    DataCopy(in[middle_input_offset<Layout>(turbofhe_npu::ntt_extra_input_slot + 1U)], sg[tw], T);
    iq.EnQue(in);
    if (release_input && r + 2U * R >= tm) {
        CrossCoreSetFlag<2, PIPE_MTE2>(9);
    }
}

template <int Layout, int Compact>
__aicore__ inline void middle_compute_tile(
    LocalTensor<int32_t>& p, LocalTensor<int32_t>& in, uint32_t q, uint64_t ratio, bool raw_pack)
{
    constexpr uint32_t T = 256U * turbofhe_npu::ntt_tile_rows;
    auto y = p[middle_work_offset<Layout, Compact>(turbofhe_npu::ntt_total_scratch_vectors)];
    if constexpr (Layout == 2) {
        auto tw = in[middle_input_offset<Layout>(5U)];
        auto sh = in[middle_input_offset<Layout>(6U)];
        if (raw_pack) {
            turbofhe_npu::finish_middle_raw_ub<T>(p, in, y, tw, sh, q, ratio);
        } else {
            turbofhe_npu::finish_middle_ub<T>(p, in, y, tw, sh, q, ratio);
        }
    } else {
        auto tw = in[middle_input_offset<Layout>(turbofhe_npu::ntt_extra_input_slot)];
        auto sh = in[middle_input_offset<Layout>(turbofhe_npu::ntt_extra_input_slot + 1U)];
        turbofhe_npu::finish_ntt<T, true>(
            p, in, in, p.ReinterpretCast<uint32_t>(), p.ReinterpretCast<uint32_t>(), p, p, y, tw, sh, q, ratio);
    }
}

template <int Layout, int Compact>
__aicore__ inline void middle_pack_and_store(
    TQue<TPosition::VECOUT, 1>& oq, LocalTensor<int32_t>& p, GlobalTensor<int8_t>& out, uint64_t limb, uint64_t row,
    uint64_t m, uint32_t q, bool raw_pack)
{
    constexpr uint32_t D = 256U;
    constexpr uint32_t R = turbofhe_npu::ntt_tile_rows;
    constexpr uint32_t T = D * R;
    auto y = p[middle_work_offset<Layout, Compact>(turbofhe_npu::ntt_total_scratch_vectors)];
    auto bytes = oq.AllocTensor<int8_t>();
    auto w0 = p[middle_work_offset<Layout, Compact>(0U)];
    auto w5 = p[middle_work_offset<Layout, Compact>(5U)].template ReinterpretCast<half>();
    auto w4 = p[middle_work_offset<Layout, Compact>(4U)];
    if (raw_pack) {
        litefhe_u32_vec::pack_middle_raw_bytes<T>(bytes, y, q, w0, w5, w4);
    } else {
        litefhe_u32_vec::pack_balanced_bytes<T>(bytes, y, q, w0, w5, w4);
    }
    oq.EnQue(bytes);
    bytes = oq.DeQue<int8_t>();
    DataCopyParams store{uint16_t(R), uint16_t(D / 32U), 0U, uint16_t((4U * m - D) / 32U)};
    for (uint32_t byte = 0U; byte < 4U; ++byte) {
        const uint64_t offset = (limb * 4U * D + (row % D) * 4U + byte) * m + (row / D) * D;
        DataCopy(out[offset], bytes[byte * T], store);
    }
    oq.FreeTensor(bytes);
}

template <int Layout, int Compact, int InputDepth>
__aicore__ inline void middle_aiv_audit(
    TQue<TPosition::VECIN, InputDepth>& iq, TQue<TPosition::VECOUT, 1>& oq, LocalTensor<int32_t>& p, GM_ADDR output)
{
    constexpr uint32_t T = 256U * turbofhe_npu::ntt_tile_rows;
    auto in = iq.template AllocTensor<int32_t>();
    auto bytes = oq.AllocTensor<int8_t>();
    GlobalTensor<uint32_t> addresses;
    addresses.SetGlobalBuffer((__gm__ uint32_t*)output);
    const uint32_t at = GetBlockIdx() * 64U;
    addresses.SetValue(at, uint32_t(in.GetPhyAddr()));
    addresses.SetValue(at + 1U, uint32_t(bytes.GetPhyAddr()));
    addresses.SetValue(at + 2U, uint32_t(p.GetPhyAddr()));
    addresses.SetValue(at + 3U, GetSubBlockIdx());
    for (uint32_t i = 0U; i < 7U; ++i) {
        addresses.SetValue(at + 4U + i, uint32_t(in[middle_input_offset<Layout>(i)].GetPhyAddr()));
    }
    for (uint32_t i = 0U; i < 13U; ++i) {
        addresses.SetValue(at + 11U + i, uint32_t(p[middle_work_offset<Layout, Compact>(i)].GetPhyAddr()));
    }
    for (uint32_t i = 0U; i < 4U; ++i) {
        addresses.SetValue(at + 24U + i, uint32_t(bytes[i * T].GetPhyAddr()));
    }
    finish_address_audit_queues(addresses, iq, in, oq, bytes);
}

template <int Layout, int Compact>
__aicore__ inline void middle_run_compact_task(
    TQue<TPosition::VECIN, 2>& iq, TQue<TPosition::VECOUT, 1>& oq, LocalTensor<int32_t>& p, GlobalTensor<int32_t>& c,
    GlobalTensor<int32_t>& tg, GlobalTensor<int32_t>& sg, GlobalTensor<int8_t>& out, uint64_t slot_base, uint64_t limb,
    uint32_t oa, uint32_t tm, uint64_t m, uint32_t q, uint64_t ratio, bool raw_pack, bool release_input)
{
    constexpr uint32_t R = turbofhe_npu::ntt_tile_rows;
    const uint64_t first_r = GetSubBlockIdx() * R;
    if (first_r < tm) {
        auto first = iq.template AllocTensor<int32_t>();
        middle_fill_fragment<Layout>(iq, first, c, tg, sg, slot_base, limb, oa, first_r, tm, release_input);
    }
    for (uint64_t r = first_r; r < tm; r += 2U * R) {
        auto in = iq.template DeQue<int32_t>();
        const bool has_next = r + 2U * R < tm;
        LocalTensor<int32_t> next;
        if (has_next) {
            next = iq.template AllocTensor<int32_t>();
        }
        middle_compute_tile<Layout, Compact>(p, in, q, ratio, raw_pack);
        if (has_next) {
            middle_fill_fragment<Layout>(iq, next, c, tg, sg, slot_base, limb, oa, r + 2U * R, tm, release_input);
        }
        iq.FreeTensor(in);
        middle_pack_and_store<Layout, Compact>(oq, p, out, limb, oa + r, m, q, raw_pack);
    }
}

template <int Layout, bool PackPrefetch, int Compact>
__aicore__ inline void middle_run_standard_task(
    TQue<TPosition::VECIN, 1>& iq, TQue<TPosition::VECOUT, 1>& oq, LocalTensor<int32_t>& p, GlobalTensor<int32_t>& c,
    GlobalTensor<int32_t>& tg, GlobalTensor<int32_t>& sg, GlobalTensor<int8_t>& out, uint64_t slot_base, uint64_t limb,
    uint32_t oa, uint32_t tm, uint64_t m, uint32_t q, uint64_t ratio, bool raw_pack, bool release_input)
{
    constexpr uint32_t R = turbofhe_npu::ntt_tile_rows;
    const uint64_t first_r = GetSubBlockIdx() * R;
    if constexpr (PackPrefetch) {
        if (first_r < tm) {
            auto first = iq.template AllocTensor<int32_t>();
            middle_fill_fragment<Layout>(iq, first, c, tg, sg, slot_base, limb, oa, first_r, tm, release_input);
        }
    }
    for (uint64_t r = first_r; r < tm; r += 2U * R) {
        if constexpr (!PackPrefetch) {
            auto cur = iq.template AllocTensor<int32_t>();
            middle_fill_fragment<Layout>(iq, cur, c, tg, sg, slot_base, limb, oa, r, tm, release_input);
        }
        auto in = iq.template DeQue<int32_t>();
        middle_compute_tile<Layout, Compact>(p, in, q, ratio, raw_pack);
        iq.FreeTensor(in);
        if constexpr (PackPrefetch) {
            if (r + 2U * R < tm) {
                auto next = iq.template AllocTensor<int32_t>();
                middle_fill_fragment<Layout>(iq, next, c, tg, sg, slot_base, limb, oa, r + 2U * R, tm, release_input);
            }
        }
        middle_pack_and_store<Layout, Compact>(oq, p, out, limb, oa + r, m, q, raw_pack);
    }
}

template <int Layout, bool PackPrefetch, int Compact, int InputDepth>
__aicore__ inline void middle_aiv_run_tasks(
    TQue<TPosition::VECIN, InputDepth>& iq, TQue<TPosition::VECOUT, 1>& oq, LocalTensor<int32_t>& p,
    const RingDispatch& rd, GM_ADDR output, GM_ADDR slots, GM_ADDR moduli, GM_ADDR ratios, GM_ADDR twiddle,
    GM_ADDR shoup, uint64_t batch, uint64_t groups)
{
    constexpr uint32_t D = 256U;
    constexpr uint32_t R = turbofhe_npu::ntt_tile_rows;
    GlobalTensor<int32_t> c, tg, sg;
    GlobalTensor<int8_t> out;
    GlobalTensor<uint32_t> qg;
    GlobalTensor<uint64_t> mu;
    c.SetGlobalBuffer((__gm__ int32_t*)slots);
    out.SetGlobalBuffer((__gm__ int8_t*)output);
    tg.SetGlobalBuffer((__gm__ int32_t*)twiddle);
    sg.SetGlobalBuffer((__gm__ int32_t*)shoup);
    qg.SetGlobalBuffer((__gm__ uint32_t*)moduli);
    mu.SetGlobalBuffer((__gm__ uint64_t*)ratios);
    const uint64_t m = batch * D;
    uint64_t iteration = 0U;
    for (uint64_t task = rd.group; task < rd.total; task += groups, ++iteration) {
        const RingTaskInfo info = begin_ring_aiv_task(rd, task, iteration, groups, R, qg, mu);
        turbofhe_npu::NttScalarParams sp{};
        const bool raw_pack = Layout == 2 && rd.raw_requested && info.q <= 0x7f7f7f80U &&
                              turbofhe_npu::make_ntt_scalar_params(info.q, info.ratio, sp);
        if constexpr (Compact == 2) {
            middle_run_compact_task<Layout, Compact>(
                iq, oq, p, c, tg, sg, out, info.slot_base, info.limb, info.oa, info.tm, m, info.q, info.ratio, raw_pack,
                info.release_input);
        } else {
            middle_run_standard_task<Layout, PackPrefetch, Compact>(
                iq, oq, p, c, tg, sg, out, info.slot_base, info.limb, info.oa, info.tm, m, info.q, info.ratio, raw_pack,
                info.release_input);
        }
        if (!info.release_input) {
            CrossCoreSetFlag<2, PIPE_MTE3>(9);
        }
    }
}

template <int Layout, bool PackPrefetch, int Compact>
__aicore__ inline void middle_aiv_loop(
    TPipe& pipe, const RingDispatch& rd, GM_ADDR output, GM_ADDR slots, GM_ADDR moduli, GM_ADDR ratios, GM_ADDR twiddle,
    GM_ADDR shoup, uint64_t batch, uint64_t groups)
{
    constexpr uint32_t T = 256U * turbofhe_npu::ntt_tile_rows;
    constexpr int InputDepth = Compact == 2 ? 2 : 1;
    SetDeqScale(half(1.0f));
    TQue<TPosition::VECIN, InputDepth> iq;
    TQue<TPosition::VECOUT, 1> oq;
    TBuf<TPosition::VECCALC> scratch;
    using namespace turbofhe_npu;
    constexpr uint32_t input_bytes = Layout ? middle_ub_iq_bytes : ntt_middle_input_vectors * T * 4U;
    constexpr uint32_t output_bytes = Layout ? middle_ub_oq_bytes : 4U * T;
    constexpr uint32_t scratch_bytes = Compact ? middle_compact_scratch_bytes :
                                       Layout  ? middle_ub_scratch_bytes :
                                                 (ntt_total_scratch_vectors + 1U) * T * 4U;
    static_assert(InputDepth * input_bytes + output_bytes + scratch_bytes <= ub_budget_bytes, "middle UB capacity");
    pipe.InitBuffer(iq, InputDepth, input_bytes);
    pipe.InitBuffer(oq, 1, output_bytes);
    pipe.InitBuffer(scratch, scratch_bytes);
    auto p = scratch.Get<int32_t>();
    if (rd.address_audit) {
        middle_aiv_audit<Layout, Compact>(iq, oq, p, output);
        return;
    }
    middle_aiv_run_tasks<Layout, PackPrefetch, Compact>(
        iq, oq, p, rd, output, slots, moduli, ratios, twiddle, shoup, batch, groups);
}

template <int Layout, bool PackPrefetch = false, int Compact = 0>
__aicore__ inline void middle_ub_body(
    GM_ADDR packed, GM_ADDR weights, GM_ADDR output, GM_ADDR slots, GM_ADDR moduli, GM_ADDR ratios, GM_ADDR twiddle,
    GM_ADDR shoup, uint64_t batch, uint64_t limbs, uint64_t groups, uint64_t overlap, GM_ADDR tiling_gm)
{
    RingDispatch rd = init_ring_dispatch(tiling_gm, limbs, overlap);
    if (!rd.active) {
        return;
    }
    TPipe pipe;
    if ASCEND_IS_AIC {
        run_aic_ring_producer(pipe, rd, packed, weights, slots, groups);
    } else {
        middle_aiv_loop<Layout, PackPrefetch, Compact>(
            pipe, rd, output, slots, moduli, ratios, twiddle, shoup, batch, groups);
    }
}

} // namespace

extern "C" __global__ __aicore__ void ef_matmul_middle_ring(
    GM_ADDR packed, GM_ADDR weights, GM_ADDR output, GM_ADDR slots, GM_ADDR moduli, GM_ADDR ratios, GM_ADDR twiddle,
    GM_ADDR shoup, uint64_t batch, uint64_t limbs, uint64_t groups, uint64_t overlap, GM_ADDR workspace,
    GM_ADDR tiling_gm)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    (void)workspace;
    const uint64_t layout = (overlap >> 8) & 3U;
#if TURBOFHE_NPU_EXECUTION_FAST_PATHS
    const uint64_t compact = (overlap & turbofhe_npu::ntt_middle_mode_mask) >> turbofhe_npu::ntt_middle_mode_shift;
    const bool compact_safe = layout == 2U && (overlap & 3U) == 3U && !(overlap & 65536U) && !(overlap & 2048U);
    if (compact_safe && compact == 2U) {
        middle_ub_body<2, false, 2>(
            packed, weights, output, slots, moduli, ratios, twiddle, shoup, batch, limbs, groups, overlap, tiling_gm);
    } else if (layout == 2U && (overlap & 2048U)) {
        middle_ub_body<2, true>(
            packed, weights, output, slots, moduli, ratios, twiddle, shoup, batch, limbs, groups, overlap, tiling_gm);
    } else if (layout == 2U) {
        middle_ub_body<2>(
            packed, weights, output, slots, moduli, ratios, twiddle, shoup, batch, limbs, groups, overlap, tiling_gm);
    }
#else
    if (layout == 2U) {
        middle_ub_body<2>(
            packed, weights, output, slots, moduli, ratios, twiddle, shoup, batch, limbs, groups, overlap, tiling_gm);
    }
#endif
    else if (layout == 1U) {
        middle_ub_body<1>(
            packed, weights, output, slots, moduli, ratios, twiddle, shoup, batch, limbs, groups, overlap, tiling_gm);
    } else {
        middle_ub_body<0>(
            packed, weights, output, slots, moduli, ratios, twiddle, shoup, batch, limbs, groups, overlap, tiling_gm);
    }
}
