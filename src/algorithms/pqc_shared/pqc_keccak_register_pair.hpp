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
 * Keccak/SHAKE device helpers reused by the batch path.
 *
 * Provides permutation/sponge primitives for matrix sampling, noise PRF, and
 * DSA hashes; may include single, dual-mask, or vector-pipeline forms. This
 * file is a building block and is not launched alone; matrix_batch / noise /
 * flow kernels call it.
 */
#pragma once
#include "pqc_keccak_vector_pipeline.hpp"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace ascend_pqc {
// Pair low/high rotations before chi; retain both halves in registers.
template <int Source, int Rotation>
__simd_callee__ inline void RegisterPairRotate(
    __ubuf__ uint32_t* state, AscendC::Reg::RegTensor<uint32_t>& lo, AscendC::Reg::RegTensor<uint32_t>& hi,
    AscendC::Reg::RegTensor<uint32_t>& dl, AscendC::Reg::RegTensor<uint32_t>& dh, AscendC::Reg::MaskReg& m)
{
    using namespace AscendC::Reg;
    LoadAlign(lo, state + Source * 128);
    LoadAlign(hi, state + Source * 128 + 64);
    Xor(lo, lo, dl, m);
    Xor(hi, hi, dh, m);
    if constexpr (Rotation != 0) {
        RegTensor<uint32_t> a, u, v;
        if constexpr (Rotation < 32) {
            a = lo;
            ShiftLefts(u, lo, int16_t(Rotation & 31), m);
            ShiftRights(v, hi, int16_t(32 - (Rotation & 31)), m);
            Or(lo, u, v, m);
            ShiftLefts(u, hi, int16_t(Rotation & 31), m);
            ShiftRights(v, a, int16_t(32 - (Rotation & 31)), m);
            Or(hi, u, v, m);
        } else {
            a = hi;
            ShiftLefts(u, hi, int16_t(Rotation & 31), m);
            ShiftRights(v, lo, int16_t(32 - (Rotation & 31)), m);
            Or(hi, u, v, m);
            ShiftLefts(u, lo, int16_t(Rotation & 31), m);
            ShiftRights(v, a, int16_t(32 - (Rotation & 31)), m);
            Or(lo, u, v, m);
            a = lo;
            lo = hi;
            hi = a;
        }
    }
}

template <bool Carry, bool First>
__simd_callee__ inline void RegisterPairChi(
    AscendC::Reg::RegTensor<uint32_t>& acc, AscendC::Reg::RegTensor<uint32_t>& left,
    AscendC::Reg::RegTensor<uint32_t>& mid, AscendC::Reg::RegTensor<uint32_t>& right, __ubuf__ uint32_t* next,
    uint32_t offset, __ubuf__ uint32_t* rc, int rcIndex, bool mixRound, AscendC::Reg::MaskReg& m)
{
    using namespace AscendC::Reg;
    RegTensor<uint32_t> u, v;
    Not(u, mid, m);
    And(u, u, right, m);
    Xor(u, u, left, m);
    if (mixRound) {
        LoadAlign<uint32_t, LoadDist::DIST_BRC_B32>(v, rc + rcIndex);
        Xor(u, u, v, m);
    }
    StoreAlign(next + offset, u, m);
    if constexpr (Carry) {
        if constexpr (First) {
            acc = u;
        } else {
            Xor(acc, acc, u, m);
        }
    }
}

template <bool Carry, bool First>
__simd_callee__ inline void RegisterPairChiBlock(
    AscendC::Reg::RegTensor<uint32_t>& c0l, AscendC::Reg::RegTensor<uint32_t>& c0h,
    AscendC::Reg::RegTensor<uint32_t>& c1l, AscendC::Reg::RegTensor<uint32_t>& c1h,
    AscendC::Reg::RegTensor<uint32_t>& c2l, AscendC::Reg::RegTensor<uint32_t>& c2h,
    AscendC::Reg::RegTensor<uint32_t>& c3l, AscendC::Reg::RegTensor<uint32_t>& c3h,
    AscendC::Reg::RegTensor<uint32_t>& c4l, AscendC::Reg::RegTensor<uint32_t>& c4h,
    AscendC::Reg::RegTensor<uint32_t>& b0l, AscendC::Reg::RegTensor<uint32_t>& b0h,
    AscendC::Reg::RegTensor<uint32_t>& b1l, AscendC::Reg::RegTensor<uint32_t>& b1h,
    AscendC::Reg::RegTensor<uint32_t>& b2l, AscendC::Reg::RegTensor<uint32_t>& b2h,
    AscendC::Reg::RegTensor<uint32_t>& b3l, AscendC::Reg::RegTensor<uint32_t>& b3h,
    AscendC::Reg::RegTensor<uint32_t>& b4l, AscendC::Reg::RegTensor<uint32_t>& b4h, __ubuf__ uint32_t* next,
    __ubuf__ uint32_t* rc, uint32_t base, bool mixRound, AscendC::Reg::MaskReg& m)
{
    RegisterPairChi<Carry, First>(c0l, b0l, b1l, b2l, next, base, rc, 0, mixRound, m);
    RegisterPairChi<Carry, First>(c1l, b1l, b2l, b3l, next, base + 128, rc, 0, false, m);
    RegisterPairChi<Carry, First>(c2l, b2l, b3l, b4l, next, base + 256, rc, 0, false, m);
    RegisterPairChi<Carry, First>(c3l, b3l, b4l, b0l, next, base + 384, rc, 0, false, m);
    RegisterPairChi<Carry, First>(c4l, b4l, b0l, b1l, next, base + 512, rc, 0, false, m);
    RegisterPairChi<Carry, First>(c0h, b0h, b1h, b2h, next, base + 64, rc, 1, mixRound, m);
    RegisterPairChi<Carry, First>(c1h, b1h, b2h, b3h, next, base + 192, rc, 1, false, m);
    RegisterPairChi<Carry, First>(c2h, b2h, b3h, b4h, next, base + 320, rc, 1, false, m);
    RegisterPairChi<Carry, First>(c3h, b3h, b4h, b0h, next, base + 448, rc, 1, false, m);
    RegisterPairChi<Carry, First>(c4h, b4h, b0h, b1h, next, base + 576, rc, 1, false, m);
}

struct RegisterPairRowView {
    __ubuf__ uint32_t* state;
    __ubuf__ uint32_t* next;
    __ubuf__ uint32_t* rc;
    AscendC::Reg::RegTensor<uint32_t>& d0l;
    AscendC::Reg::RegTensor<uint32_t>& d0h;
    AscendC::Reg::RegTensor<uint32_t>& d1l;
    AscendC::Reg::RegTensor<uint32_t>& d1h;
    AscendC::Reg::RegTensor<uint32_t>& d2l;
    AscendC::Reg::RegTensor<uint32_t>& d2h;
    AscendC::Reg::RegTensor<uint32_t>& d3l;
    AscendC::Reg::RegTensor<uint32_t>& d3h;
    AscendC::Reg::RegTensor<uint32_t>& d4l;
    AscendC::Reg::RegTensor<uint32_t>& d4h;
    AscendC::Reg::RegTensor<uint32_t>& c0l;
    AscendC::Reg::RegTensor<uint32_t>& c0h;
    AscendC::Reg::RegTensor<uint32_t>& c1l;
    AscendC::Reg::RegTensor<uint32_t>& c1h;
    AscendC::Reg::RegTensor<uint32_t>& c2l;
    AscendC::Reg::RegTensor<uint32_t>& c2h;
    AscendC::Reg::RegTensor<uint32_t>& c3l;
    AscendC::Reg::RegTensor<uint32_t>& c3h;
    AscendC::Reg::RegTensor<uint32_t>& c4l;
    AscendC::Reg::RegTensor<uint32_t>& c4h;
    AscendC::Reg::MaskReg& m;
};

template <int Row>
__simd_callee__ inline void RegisterPairRotateRow(
    RegisterPairRowView& view, AscendC::Reg::RegTensor<uint32_t>& b0l, AscendC::Reg::RegTensor<uint32_t>& b0h,
    AscendC::Reg::RegTensor<uint32_t>& b1l, AscendC::Reg::RegTensor<uint32_t>& b1h,
    AscendC::Reg::RegTensor<uint32_t>& b2l, AscendC::Reg::RegTensor<uint32_t>& b2h,
    AscendC::Reg::RegTensor<uint32_t>& b3l, AscendC::Reg::RegTensor<uint32_t>& b3h,
    AscendC::Reg::RegTensor<uint32_t>& b4l, AscendC::Reg::RegTensor<uint32_t>& b4h)
{
    if constexpr (Row == 0) {
        RegisterPairRotate<0, 0>(view.state, b0l, b0h, view.d0l, view.d0h, view.m);
        RegisterPairRotate<6, 44>(view.state, b1l, b1h, view.d1l, view.d1h, view.m);
        RegisterPairRotate<12, 43>(view.state, b2l, b2h, view.d2l, view.d2h, view.m);
        RegisterPairRotate<18, 21>(view.state, b3l, b3h, view.d3l, view.d3h, view.m);
        RegisterPairRotate<24, 14>(view.state, b4l, b4h, view.d4l, view.d4h, view.m);
    } else if constexpr (Row == 1) {
        RegisterPairRotate<3, 28>(view.state, b0l, b0h, view.d3l, view.d3h, view.m);
        RegisterPairRotate<9, 20>(view.state, b1l, b1h, view.d4l, view.d4h, view.m);
        RegisterPairRotate<10, 3>(view.state, b2l, b2h, view.d0l, view.d0h, view.m);
        RegisterPairRotate<16, 45>(view.state, b3l, b3h, view.d1l, view.d1h, view.m);
        RegisterPairRotate<22, 61>(view.state, b4l, b4h, view.d2l, view.d2h, view.m);
    } else if constexpr (Row == 2) {
        RegisterPairRotate<1, 1>(view.state, b0l, b0h, view.d1l, view.d1h, view.m);
        RegisterPairRotate<7, 6>(view.state, b1l, b1h, view.d2l, view.d2h, view.m);
        RegisterPairRotate<13, 25>(view.state, b2l, b2h, view.d3l, view.d3h, view.m);
        RegisterPairRotate<19, 8>(view.state, b3l, b3h, view.d4l, view.d4h, view.m);
        RegisterPairRotate<20, 18>(view.state, b4l, b4h, view.d0l, view.d0h, view.m);
    } else if constexpr (Row == 3) {
        RegisterPairRotate<4, 27>(view.state, b0l, b0h, view.d4l, view.d4h, view.m);
        RegisterPairRotate<5, 36>(view.state, b1l, b1h, view.d0l, view.d0h, view.m);
        RegisterPairRotate<11, 10>(view.state, b2l, b2h, view.d1l, view.d1h, view.m);
        RegisterPairRotate<17, 15>(view.state, b3l, b3h, view.d2l, view.d2h, view.m);
        RegisterPairRotate<23, 56>(view.state, b4l, b4h, view.d3l, view.d3h, view.m);
    } else {
        RegisterPairRotate<2, 62>(view.state, b0l, b0h, view.d2l, view.d2h, view.m);
        RegisterPairRotate<8, 55>(view.state, b1l, b1h, view.d3l, view.d3h, view.m);
        RegisterPairRotate<14, 39>(view.state, b2l, b2h, view.d4l, view.d4h, view.m);
        RegisterPairRotate<15, 41>(view.state, b3l, b3h, view.d0l, view.d0h, view.m);
        RegisterPairRotate<21, 2>(view.state, b4l, b4h, view.d1l, view.d1h, view.m);
    }
}

template <bool Carry, int Row>
__simd_callee__ inline void RegisterPairRow(RegisterPairRowView& view)
{
    using namespace AscendC::Reg;
    RegTensor<uint32_t> b0l, b0h, b1l, b1h, b2l, b2h, b3l, b3h, b4l, b4h;
    RegisterPairRotateRow<Row>(view, b0l, b0h, b1l, b1h, b2l, b2h, b3l, b3h, b4l, b4h);
    RegisterPairChiBlock<Carry, Row == 0>(
        view.c0l, view.c0h, view.c1l, view.c1h, view.c2l, view.c2h, view.c3l, view.c3h, view.c4l, view.c4h, b0l, b0h,
        b1l, b1h, b2l, b2h, b3l, b3h, b4l, b4h, view.next, view.rc, Row * 640, Row == 0, view.m);
}

template <bool Carry>
__simd_callee__ inline void RegisterPairTheta(
    __ubuf__ uint32_t* state, __ubuf__ uint32_t* parity, AscendC::Reg::MaskReg& m,
    AscendC::Reg::RegTensor<uint32_t>& out0l, AscendC::Reg::RegTensor<uint32_t>& out0h,
    AscendC::Reg::RegTensor<uint32_t>& out1l, AscendC::Reg::RegTensor<uint32_t>& out1h,
    AscendC::Reg::RegTensor<uint32_t>& out2l, AscendC::Reg::RegTensor<uint32_t>& out2h,
    AscendC::Reg::RegTensor<uint32_t>& out3l, AscendC::Reg::RegTensor<uint32_t>& out3h,
    AscendC::Reg::RegTensor<uint32_t>& out4l, AscendC::Reg::RegTensor<uint32_t>& out4h)
{
    using namespace AscendC::Reg;
    if constexpr (Carry) {
        KeccakParityTheta(parity, m, out0l, out0h, out1l, out1h, out2l, out2h, out3l, out3h, out4l, out4h);
    } else {
        RegTensor<uint32_t> p0l, p0h, p1l, p1h, p2l, p2h, p3l, p3h, p4l, p4h;
        KeccakColumn64<0>(state, p0l, p0h, m);
        KeccakColumn64<1>(state, p1l, p1h, m);
        KeccakColumn64<2>(state, p2l, p2h, m);
        KeccakColumn64<3>(state, p3l, p3h, m);
        KeccakColumn64<4>(state, p4l, p4h, m);
        KeccakDelta64(out0l, out0h, p4l, p4h, p1l, p1h, m);
        KeccakDelta64(out1l, out1h, p0l, p0h, p2l, p2h, m);
        KeccakDelta64(out2l, out2h, p1l, p1h, p3l, p3h, m);
        KeccakDelta64(out3l, out3h, p2l, p2h, p4l, p4h, m);
        KeccakDelta64(out4l, out4h, p3l, p3h, p0l, p0h, m);
    }
}

template <bool Carry>
__simd_callee__ inline void RegisterPairRoundBody(
    __ubuf__ uint32_t* state, __ubuf__ uint32_t* next, __ubuf__ uint32_t* rc, __ubuf__ uint32_t* parity)
{
    using namespace AscendC::Reg;
    MaskReg m = CreateMask<uint32_t>();
    RegTensor<uint32_t> d0l, d0h, d1l, d1h, d2l, d2h, d3l, d3h, d4l, d4h;
    RegisterPairTheta<Carry>(state, parity, m, d0l, d0h, d1l, d1h, d2l, d2h, d3l, d3h, d4l, d4h);
    RegTensor<uint32_t> c0l, c0h, c1l, c1h, c2l, c2h, c3l, c3h, c4l, c4h;
    RegisterPairRowView view{state, next, rc,  d0l, d0h, d1l, d1h, d2l, d2h, d3l, d3h, d4l,
                             d4h,   c0l,  c0h, c1l, c1h, c2l, c2h, c3l, c3h, c4l, c4h, m};
    RegisterPairRow<Carry, 0>(view);
    RegisterPairRow<Carry, 1>(view);
    RegisterPairRow<Carry, 2>(view);
    RegisterPairRow<Carry, 3>(view);
    RegisterPairRow<Carry, 4>(view);
    if constexpr (Carry) {
        StoreAlign(parity + 0, c0l, m);
        StoreAlign(parity + 64, c0h, m);
        StoreAlign(parity + 128, c1l, m);
        StoreAlign(parity + 192, c1h, m);
        StoreAlign(parity + 256, c2l, m);
        StoreAlign(parity + 320, c2h, m);
        StoreAlign(parity + 384, c3l, m);
        StoreAlign(parity + 448, c3h, m);
        StoreAlign(parity + 512, c4l, m);
        StoreAlign(parity + 576, c4h, m);
    }
    AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
}
template <bool Carry>
__simd_vf__ inline void RegisterPairRound(
    __ubuf__ uint32_t* state, __ubuf__ uint32_t* next, __ubuf__ uint32_t* rc, __ubuf__ uint32_t* parity)
{
    RegisterPairRoundBody<Carry>(state, next, rc, parity);
}
template <int Rounds>
__simd_vf__ inline void RegisterPairBurst(
    __ubuf__ uint32_t* state, __ubuf__ uint32_t* next, __ubuf__ uint32_t* rc, __ubuf__ uint32_t* parity)
{
#pragma nounroll
    for (uint16_t r = 0; r < Rounds; ++r) {
        RegisterPairRoundBody<false>(state, next, rc + 2 * r, parity);
        auto* previous = state;
        state = next;
        next = previous;
    }
}
} // namespace ascend_pqc
#endif
