/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "byte_pack.h"
#include "common_u32.h"
#include "fhe_u32_wide_simd.h"
#include "ntt_input.h"

namespace {

struct EpilogueGm {
    AscendC::GlobalTensor<int32_t> cg, rg, sg, tg, wg, og;
    AscendC::GlobalTensor<uint32_t> qg, mg;
};

__aicore__ inline void init_epilogue_gm(
    EpilogueGm& gm, GM_ADDR cube, GM_ADDR row_sums, GM_ADDR col_sums, GM_ADDR twiddle, GM_ADDR twiddle_shoup,
    GM_ADDR moduli, GM_ADDR ratio, GM_ADDR output)
{
    gm.cg.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(cube));
    gm.rg.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(row_sums));
    gm.sg.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(col_sums));
    gm.tg.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(twiddle));
    gm.wg.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(twiddle_shoup));
    gm.og.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(output));
    gm.qg.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(moduli));
    gm.mg.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(ratio));
}

template <uint32_t D, uint32_t R, uint32_t T, bool Middle, bool Direct, bool Probe>
__aicore__ inline void epilogue_compute_and_store(
    AscendC::TQue<AscendC::TPosition::VECIN, turbofhe_npu::ntt_input_slots>& iq,
    AscendC::TQue<AscendC::TPosition::VECOUT, 1>& oq, AscendC::LocalTensor<int32_t> p,
    AscendC::LocalTensor<int32_t> ready, AscendC::LocalTensor<uint32_t> perm, AscendC::GlobalTensor<int32_t>& og,
    uint64_t limb, uint64_t row, uint64_t limbs, uint64_t other, uint32_t q, uint64_t mu)
{
    auto offsets = p[turbofhe_npu::ntt_offset_map_slot * T].ReinterpretCast<uint32_t>();
    auto col_offsets = p[turbofhe_npu::ntt_column_map_slot * T].ReinterpretCast<uint32_t>();
    auto correction = p[turbofhe_npu::ntt_correction_slot * T];
    auto invariants = p[turbofhe_npu::ntt_invariant_slot * T];
    auto y = oq.AllocTensor<int32_t>();
    if constexpr (Probe) {
        AscendC::Adds(y, ready, int32_t(0), T);
        litefhe_u32_vec::vector_barrier();
    } else if constexpr (Middle) {
        turbofhe_npu::finish_ntt<T, true>(
            p, ready, ready[turbofhe_npu::ntt_columns_slot * T], offsets, col_offsets, correction, invariants, y,
            ready[turbofhe_npu::ntt_extra_input_slot * T], ready[(turbofhe_npu::ntt_extra_input_slot + 1) * T], q, mu);
    } else {
        turbofhe_npu::finish_ntt<T, false>(
            p, ready, ready[turbofhe_npu::ntt_columns_slot * T], offsets, col_offsets, correction, invariants, y, ready,
            ready, q, mu);
    }
    if constexpr (Direct) {
        litefhe_u32_vec::vector_barrier();
        AscendC::Gather(y[T], y, perm, 0, T);
        litefhe_u32_vec::vector_barrier();
    }
    iq.FreeTensor(ready);
    oq.EnQue(y);
    auto values = oq.DeQue<int32_t>();
    if (other != 0U) {
        if constexpr (Direct) {
            AscendC::DataCopyParams write{uint16_t(D), uint16_t(R / 8), 0, uint16_t((other - R) / 8)};
            AscendC::DataCopy(og[(row / other * limbs + limb) * other * D + row % other], values[T], write);
        } else {
            AscendC::DataCopy(og[((row / other * limbs + limb) * other + row % other) * D], values, T);
        }
    }
    oq.FreeTensor(values);
}

template <uint32_t D, uint32_t R, uint32_t T, bool Middle, bool Direct, bool Probe>
__aicore__ inline void run_epilogue_task(
    AscendC::TQue<AscendC::TPosition::VECIN, turbofhe_npu::ntt_input_slots>& iq,
    AscendC::TQue<AscendC::TPosition::VECOUT, 1>& oq, AscendC::LocalTensor<int32_t> p,
    AscendC::LocalTensor<uint32_t> perm, EpilogueGm& gm, uint64_t task, uint64_t m, uint64_t limbs, uint64_t other,
    uint64_t& cached_limb)
{
    uint64_t limb = 0U, row = 0U, mu = 0U;
    uint32_t q = 0U;
    turbofhe_npu::load_ntt_task_meta<D, R>(
        gm.qg, gm.mg, gm.rg, p[turbofhe_npu::ntt_correction_slot * T], task, m, limb, row, q, mu);
    if constexpr (Probe) {
        auto input = iq.AllocTensor<int32_t>();
        AscendC::DataCopy(input, gm.cg[task * T], T);
        iq.EnQue(input);
    } else if constexpr (!turbofhe_npu::ntt_prefetch) {
        turbofhe_npu::load_ntt_tile<T, D, Middle, false>(
            iq, gm.cg, gm.sg, gm.tg, gm.wg, gm.cg, task, m, other, cached_limb);
    }
    auto ready = iq.DeQue<int32_t>();
    if constexpr (turbofhe_npu::ntt_prefetch) {
        const uint64_t next = task + AscendC::GetBlockNum();
        if (next < limbs * m / R) {
            turbofhe_npu::load_ntt_tile<T, D, Middle, false>(
                iq, gm.cg, gm.sg, gm.tg, gm.wg, gm.cg, next, m, other, cached_limb);
        }
    }
    if constexpr (turbofhe_npu::middle_hoisted && !turbofhe_npu::ntt_signed_digits) {
        if (cached_limb != limb) {
            auto col_offsets = p[turbofhe_npu::ntt_column_map_slot * T].ReinterpretCast<uint32_t>();
            turbofhe_npu::prepare_middle_columns<T>(
                p, ready[4 * T], col_offsets, p[turbofhe_npu::ntt_invariant_slot * T]);
            cached_limb = limb;
        }
    }
    epilogue_compute_and_store<D, R, T, Middle, Direct, Probe>(
        iq, oq, p, ready, perm, gm.og, limb, row, limbs, other, q, mu);
}

template <uint32_t D, uint32_t R, uint32_t T, bool Direct>
__aicore__ inline AscendC::LocalTensor<uint32_t> init_epilogue_maps(
    AscendC::LocalTensor<int32_t> p, AscendC::TBuf<AscendC::TPosition::VECCALC>& permutation)
{
    if constexpr (!turbofhe_npu::ntt_compact_layout) {
        litefhe_u32_vec::cube_column_maps<T, D>(
            p[turbofhe_npu::ntt_offset_map_slot * T].ReinterpretCast<uint32_t>(),
            p[turbofhe_npu::ntt_column_map_slot * T].ReinterpretCast<uint32_t>());
    }
    AscendC::LocalTensor<uint32_t> perm;
    if constexpr (Direct) {
        perm = permutation.Get<uint32_t>();
        for (uint32_t i = 0; i < T; ++i) {
            perm.SetValue(i, ((i % R) * D + i / R) * 4);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    return perm;
}

template <uint32_t D, bool Middle, bool Direct = false, bool Probe = false>
__aicore__ inline void mat_epilogue(
    GM_ADDR cube, GM_ADDR row_sums, GM_ADDR col_sums, GM_ADDR twiddle, GM_ADDR twiddle_shoup, GM_ADDR moduli,
    GM_ADDR ratio, GM_ADDR output, uint64_t total_poly, uint64_t limbs, uint64_t other)
{
    constexpr uint32_t R = D == 256 ? turbofhe_npu::ntt_tile_rows : 4;
    constexpr uint32_t T = R * D;
    const uint64_t m = total_poly * other;
    if (m == 0U || other == 0U) {
        return;
    }
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, turbofhe_npu::ntt_input_slots> iq;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> oq;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scratch, permutation;
    constexpr uint32_t input_vectors =
        Middle ? turbofhe_npu::ntt_middle_input_vectors : turbofhe_npu::ntt_plain_input_vectors;
    pipe.InitBuffer(iq, turbofhe_npu::ntt_input_slots, input_vectors * T * 4);
    pipe.InitBuffer(oq, 1, (Direct ? 2 : 1) * T * 4);
    if constexpr (Direct) {
        pipe.InitBuffer(permutation, T * 4);
    }
    pipe.InitBuffer(scratch, turbofhe_npu::ntt_total_scratch_vectors * T * 4);
    auto p = scratch.Get<int32_t>();
    auto perm = init_epilogue_maps<D, R, T, Direct>(p, permutation);
    EpilogueGm gm;
    init_epilogue_gm(gm, cube, row_sums, col_sums, twiddle, twiddle_shoup, moduli, ratio, output);
    uint64_t cached_limb = ~uint64_t(0);
    if constexpr (turbofhe_npu::ntt_prefetch) {
        if (AscendC::GetBlockIdx() < limbs * m / R) {
            turbofhe_npu::load_ntt_tile<T, D, Middle, false>(
                iq, gm.cg, gm.sg, gm.tg, gm.wg, gm.cg, AscendC::GetBlockIdx(), m, other, cached_limb);
        }
    }
    for (uint64_t task = AscendC::GetBlockIdx(); task < limbs * m / R; task += AscendC::GetBlockNum()) {
        run_epilogue_task<D, R, T, Middle, Direct, Probe>(iq, oq, p, perm, gm, task, m, limbs, other, cached_limb);
    }
}

} // namespace

extern "C" __global__ __aicore__ void fhe_mat_epilogue_vector_u32_custom(
    GM_ADDR cube, GM_ADDR row_sums, GM_ADDR col_sums, GM_ADDR twiddle, GM_ADDR twiddle_shoup, GM_ADDR moduli,
    GM_ADDR ratio, GM_ADDR output, uint64_t total_poly, uint64_t limbs, uint64_t dim, uint64_t other, uint64_t middle)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__DAV_C310__) && TURBOFHE_NPU_NTT_ROWS == 8
    if (dim == 256 && other == 256 && (middle & 256)) {
        if (middle & 512) {
            mat_epilogue<256, false, true, true>(
                cube, row_sums, col_sums, twiddle, twiddle_shoup, moduli, ratio, output, total_poly, limbs, other);
        } else {
            mat_epilogue<256, false, true, false>(
                cube, row_sums, col_sums, twiddle, twiddle_shoup, moduli, ratio, output, total_poly, limbs, other);
        }
        return;
    }
#endif
#define RUN_EPILOGUE(D)                                                                                         \
    if (middle)                                                                                                 \
        mat_epilogue<D, true>(                                                                                  \
            cube, row_sums, col_sums, twiddle, twiddle_shoup, moduli, ratio, output, total_poly, limbs, other); \
    else                                                                                                        \
        mat_epilogue<D, false>(                                                                                 \
            cube, row_sums, col_sums, twiddle, twiddle_shoup, moduli, ratio, output, total_poly, limbs, other)
    if (dim == 256) {
        RUN_EPILOGUE(256);
    } else if (dim == 128) {
        RUN_EPILOGUE(128);
    } else {
        RUN_EPILOGUE(64);
    }
#undef RUN_EPILOGUE
}
