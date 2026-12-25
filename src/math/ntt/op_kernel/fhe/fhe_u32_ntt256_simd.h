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
#include "common_u32.h"
#include "fhe_u32_simd.h"

namespace litefhe_simd {

// Independent 64-word transforms across a tile of C coefficients. Six compact twiddle spans are
// copied with aligned DMA and stay resident across all output components.
template <uint32_t C, bool Canonical31 = false>
class NttLocal {
    static constexpr uint32_t H = C / 2;
    static constexpr uint32_t S = C / 64;

public:
    __aicore__ inline void Init(AscendC::TPipe& pipe)
    {
        mod.Init(pipe);
        pipe.InitBuffer(mbuf, 6 * (5 * H) * 4);
        pipe.InitBuffer(sbuf, 5 * H * 4);
        pipe.InitBuffer(twq, 1, 2 * C * 4);
        maps = mbuf.Get<uint32_t>();
        v = sbuf.Get<int32_t>();
        auto index = v.template ReinterpretCast<uint32_t>();
        auto tmp = v[C].template ReinterpretCast<uint32_t>();
        AscendC::CreateVecIndex(v, int32_t(0), C);
        litefhe_u32_vec::vector_barrier();
        for (uint32_t s = 0; s < 6; ++s) {
            InitStageMap(s, index, tmp);
        }
    }

    __aicore__ inline void Load(
        AscendC::GlobalTensor<uint32_t>& roots, AscendC::GlobalTensor<uint32_t>& shoups, uint64_t N, uint64_t qi,
        uint64_t off)
    {
        auto in = twq.AllocTensor<uint32_t>();
        for (uint32_t s = 0; s < 6; ++s) {
            const uint64_t base = qi * N + (N / 64 + off / 64) * (1U << s);
            const uint32_t pos = s == 0 ? 0 : (S << s);
            const uint32_t count = s == 0 ? (S < 8 ? 8 : S) : (S << s);
            starts[s] = pos;
            if (s == 0) {
                first_shift = uint32_t(base & 7);
            }
            AscendC::DataCopy(in[pos], roots[base & ~uint64_t(7)], count);
            AscendC::DataCopy(in[C + pos], shoups[base & ~uint64_t(7)], count);
        }
        twq.EnQue(in);
        tw = twq.DeQue<int32_t>();
    }

    __aicore__ inline void Release() { twq.FreeTensor(tw); }

    __aicore__ inline void Normalize(AscendC::LocalTensor<int32_t> x, uint32_t q)
    {
        if (q < 0x80000000U) {
            auto zero = v[C];
            AscendC::Duplicate(zero, int32_t(0), H);
            litefhe_u32_vec::vector_barrier();
            mod.Add(x, x, zero, q);
            mod.Add(x[H], x[H], zero, q);
            return;
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        auto u = x.ReinterpretCast<uint32_t>();
        for (uint32_t j = 0; j < C; ++j) {
            uint32_t a = u.GetValue(j);
            if (a >= q) {
                a -= q;
            }
            if (a >= q) {
                a -= q;
            }
            u.SetValue(j, a);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    template <bool Inverse>
    __aicore__ inline void Apply(AscendC::LocalTensor<int32_t> x, uint32_t q)
    {
        using namespace litefhe_u32_vec;
        auto diff = v[C];
        auto w = v[3 * H];
        auto ws = v[4 * H];
        for (uint32_t stage = 0; stage < 6; ++stage) {
            const uint32_t s = Inverse ? 5 - stage : stage;
            auto map = maps[s * (5 * H)];
            GatherStageOperands(x, map, s, diff, w, ws);
            if (q < 0x80000000U) {
                ApplyVectorStage<Inverse>(diff, w, ws, q);
            } else {
                ApplyScalarStage<Inverse>(w, ws, q);
            }
            AscendC::Gather(x, v, map[C], 0, C);
            vector_barrier();
        }
    }

private:
    __aicore__ inline void InitStageMap(
        uint32_t s, AscendC::LocalTensor<uint32_t> index, AscendC::LocalTensor<uint32_t> tmp)
    {
        const uint32_t shift = 5 - s;
        const uint32_t t = 1U << shift;
        auto map = maps[s * (5 * H)];
        AscendC::ShiftRight(tmp, index, shift, H);
        litefhe_u32_vec::vector_barrier();
        AscendC::ShiftLeft(map[4 * H], tmp, uint32_t(2), H);
        AscendC::ShiftLeft(tmp, tmp, shift, H);
        litefhe_u32_vec::vector_barrier();
        AscendC::Add(map.template ReinterpretCast<int32_t>(), v, tmp.template ReinterpretCast<int32_t>(), H);
        litefhe_u32_vec::vector_barrier();
        AscendC::ShiftLeft(map, map, uint32_t(2), H);
        litefhe_u32_vec::vector_barrier();
        AscendC::Adds(
            map[H].template ReinterpretCast<int32_t>(), map.template ReinterpretCast<int32_t>(), int32_t(4 * t), H);
        AscendC::ShiftRight(tmp, index, shift + 1, C);
        litefhe_u32_vec::vector_barrier();
        AscendC::ShiftLeft(tmp, tmp, shift, C);
        if (shift != 0U) {
            AscendC::ShiftLeft(map[C], index, uint32_t(32 - shift), C);
            litefhe_u32_vec::vector_barrier();
            AscendC::ShiftRight(map[C], map[C], uint32_t(32 - shift), C);
        } else {
            AscendC::Duplicate(map[C], uint32_t(0), C);
        }
        litefhe_u32_vec::vector_barrier();
        FinishScatterMap(map[C], index, tmp, shift);
    }

    __aicore__ inline void FinishScatterMap(
        AscendC::LocalTensor<uint32_t> scatter, AscendC::LocalTensor<uint32_t> index,
        AscendC::LocalTensor<uint32_t> tmp, uint32_t shift)
    {
        AscendC::Add(
            scatter.template ReinterpretCast<int32_t>(), scatter.template ReinterpretCast<int32_t>(),
            tmp.template ReinterpretCast<int32_t>(), C);
        AscendC::ShiftRight(tmp, index, shift, C);
        litefhe_u32_vec::vector_barrier();
        AscendC::ShiftLeft(tmp, tmp, uint32_t(31), C);
        litefhe_u32_vec::vector_barrier();
        AscendC::ShiftRight(tmp, tmp, uint32_t(31), C);
        litefhe_u32_vec::vector_barrier();
        AscendC::Muls(tmp.template ReinterpretCast<int32_t>(), tmp.template ReinterpretCast<int32_t>(), int32_t(H), C);
        litefhe_u32_vec::vector_barrier();
        AscendC::Add(
            scatter.template ReinterpretCast<int32_t>(), scatter.template ReinterpretCast<int32_t>(),
            tmp.template ReinterpretCast<int32_t>(), C);
        litefhe_u32_vec::vector_barrier();
        AscendC::ShiftLeft(scatter, scatter, uint32_t(2), C);
        litefhe_u32_vec::vector_barrier();
    }

    __aicore__ inline void GatherStageOperands(
        AscendC::LocalTensor<int32_t> x, AscendC::LocalTensor<uint32_t> map, uint32_t s,
        AscendC::LocalTensor<int32_t> diff, AscendC::LocalTensor<int32_t> w, AscendC::LocalTensor<int32_t> ws)
    {
        AscendC::Gather(v, x, map, 0, H);
        AscendC::Gather(v[H], x, map[H], 0, H);
        auto wi = map[4 * H];
        if (s == 0 && first_shift != 0) {
            AscendC::Adds(diff, wi.ReinterpretCast<int32_t>(), int32_t(4 * first_shift), H);
            litefhe_u32_vec::vector_barrier();
            wi = diff.ReinterpretCast<uint32_t>();
        }
        AscendC::Gather(w, tw[starts[s]], wi, 0, H);
        AscendC::Gather(ws, tw[C + starts[s]], wi, 0, H);
        litefhe_u32_vec::vector_barrier();
    }

    template <bool Inverse>
    __aicore__ inline void ApplyVectorStage(
        AscendC::LocalTensor<int32_t> diff, AscendC::LocalTensor<int32_t> w, AscendC::LocalTensor<int32_t> ws,
        uint32_t q)
    {
        if constexpr (Inverse) {
            mod.InverseVector(v, v[H], diff, w, ws, q, Canonical31);
            return;
        }
        mod.ShoupVector(diff, v[H], w, ws, q);
        if (Canonical31 && q >= 0x40000000U) {
            mod.Sub(v[H], v, diff, q);
            mod.Add(v, v, diff, q);
        } else if (q < 0x40000000U) {
            mod.Sub(v[H], v, diff, 2 * q);
            mod.Add(v, v, diff, 2 * q);
        } else {
            mod.SubUnsigned(v[H], v, diff, 2 * q);
            AscendC::Duplicate(w, static_cast<int32_t>(2 * q), H);
            litefhe_u32_vec::vector_barrier();
            AscendC::Sub(diff, w, diff, H);
            litefhe_u32_vec::vector_barrier();
            mod.SubUnsigned(v, v, diff, 2 * q);
        }
    }

    template <bool Inverse>
    __aicore__ inline void ApplyScalarStage(
        AscendC::LocalTensor<int32_t> w, AscendC::LocalTensor<int32_t> ws, uint32_t q)
    {
        AscendC::PipeBarrier<PIPE_ALL>();
        auto u = v.ReinterpretCast<uint32_t>();
        auto rw = w.ReinterpretCast<uint32_t>();
        auto rs = ws.ReinterpretCast<uint32_t>();
        for (uint32_t r = 0; r < H; ++r) {
            uint32_t a = u.GetValue(r);
            uint32_t b = u.GetValue(H + r);
            if constexpr (Inverse) {
                butt_intt_scalar(a, b, rw.GetValue(r), rs.GetValue(r), q);
            } else {
                butt_ntt_scalar(a, b, rw.GetValue(r), rs.GetValue(r), q);
            }
            u.SetValue(r, a);
            u.SetValue(H + r, b);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    Mod<H, false, true> mod;
    AscendC::TBuf<AscendC::TPosition::VECCALC> mbuf, sbuf;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> twq;
    AscendC::LocalTensor<uint32_t> maps;
    AscendC::LocalTensor<int32_t> v, tw;
    uint32_t starts[6];
    uint32_t first_shift;
};

using Ntt256 = NttLocal<256>;
} // namespace litefhe_simd
