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
// 2560 bytes of parity scratch follow the temporary state.
__simd_vf__ inline void PqcPlaneInit(__ubuf__ uint32_t* state, __ubuf__ uint32_t* parity)
{
    using namespace AscendC::Reg;
    MaskReg m = CreateMask<uint32_t>();
    RegTensor<uint32_t> lo, hi;
    KeccakColumn64<0>(state, lo, hi, m);
    StoreAlign(parity + 0, lo, m);
    StoreAlign(parity + 64, hi, m);
    KeccakColumn64<1>(state, lo, hi, m);
    StoreAlign(parity + 128, lo, m);
    StoreAlign(parity + 192, hi, m);
    KeccakColumn64<2>(state, lo, hi, m);
    StoreAlign(parity + 256, lo, m);
    StoreAlign(parity + 320, hi, m);
    KeccakColumn64<3>(state, lo, hi, m);
    StoreAlign(parity + 384, lo, m);
    StoreAlign(parity + 448, hi, m);
    KeccakColumn64<4>(state, lo, hi, m);
    StoreAlign(parity + 512, lo, m);
    StoreAlign(parity + 576, hi, m);
}
__simd_callee__ inline void PqcPlaneTheta(
    __ubuf__ uint32_t* parity, AscendC::Reg::RegTensor<uint32_t>& d0l, AscendC::Reg::RegTensor<uint32_t>& d0h,
    AscendC::Reg::RegTensor<uint32_t>& d1l, AscendC::Reg::RegTensor<uint32_t>& d1h,
    AscendC::Reg::RegTensor<uint32_t>& d2l, AscendC::Reg::RegTensor<uint32_t>& d2h,
    AscendC::Reg::RegTensor<uint32_t>& d3l, AscendC::Reg::RegTensor<uint32_t>& d3h,
    AscendC::Reg::RegTensor<uint32_t>& d4l, AscendC::Reg::RegTensor<uint32_t>& d4h, AscendC::Reg::MaskReg& m)
{
    KeccakParityTheta(parity, m, d0l, d0h, d1l, d1h, d2l, d2h, d3l, d3h, d4l, d4h);
}

__simd_callee__ inline void PqcPlaneSelectDelta(
    AscendC::Reg::RegTensor<uint32_t>& dl, AscendC::Reg::RegTensor<uint32_t>& dh, AscendC::Reg::RegTensor<uint32_t>& lo,
    AscendC::Reg::RegTensor<uint32_t>& hi, uint16_t half)
{
    if (half == 0) {
        dl = lo;
        dh = hi;
    } else {
        dl = hi;
        dh = lo;
    }
}

template <int Offset, int Rotation>
__simd_callee__ inline void PqcPlaneLane(
    AscendC::Reg::RegTensor<uint32_t>& out, __ubuf__ uint32_t* state, uint16_t half,
    AscendC::Reg::RegTensor<uint32_t>& dl, AscendC::Reg::RegTensor<uint32_t>& dh, AscendC::Reg::MaskReg& m)
{
    using namespace AscendC::Reg;
    RegTensor<uint32_t> u, v, w;
    LoadAlign(u, state + Offset + half * 64);
    Xor(u, u, dl, m);
    if constexpr (Rotation == 0) {
        out = u;
        return;
    }
    LoadAlign(v, state + Offset + (half ^ 1) * 64);
    Xor(v, v, dh, m);
    if constexpr (Rotation >= 32) {
        w = u;
        u = v;
        v = w;
    }
    constexpr int shift = Rotation & 31;
    ShiftLefts(u, u, int16_t(shift), m);
    ShiftRights(v, v, int16_t(32 - shift), m);
    Or(out, u, v, m);
}

__simd_callee__ inline void PqcPlaneChiLane(
    AscendC::Reg::RegTensor<uint32_t>& u, AscendC::Reg::RegTensor<uint32_t>& parityAcc,
    AscendC::Reg::RegTensor<uint32_t>& left, AscendC::Reg::RegTensor<uint32_t>& mid,
    AscendC::Reg::RegTensor<uint32_t>& right, __ubuf__ uint32_t* next, uint32_t offset, uint16_t half,
    AscendC::Reg::MaskReg& m, __ubuf__ uint32_t* rc, bool mixRound)
{
    using namespace AscendC::Reg;
    RegTensor<uint32_t> v;
    Not(u, mid, m);
    And(u, u, right, m);
    Xor(u, u, left, m);
    if (mixRound) {
        LoadAlign<uint32_t, LoadDist::DIST_BRC_B32>(v, rc + half);
        Xor(u, u, v, m);
    }
    StoreAlign(next + offset + half * 64, u, m);
    Xor(parityAcc, parityAcc, u, m);
}

__simd_callee__ inline void PqcPlaneChiRow(
    AscendC::Reg::RegTensor<uint32_t>& a, AscendC::Reg::RegTensor<uint32_t>& b, AscendC::Reg::RegTensor<uint32_t>& c,
    AscendC::Reg::RegTensor<uint32_t>& d, AscendC::Reg::RegTensor<uint32_t>& e, AscendC::Reg::RegTensor<uint32_t>& u,
    AscendC::Reg::RegTensor<uint32_t>& c0, AscendC::Reg::RegTensor<uint32_t>& c1, AscendC::Reg::RegTensor<uint32_t>& c2,
    AscendC::Reg::RegTensor<uint32_t>& c3, AscendC::Reg::RegTensor<uint32_t>& c4, __ubuf__ uint32_t* next,
    uint32_t base, uint16_t half, AscendC::Reg::MaskReg& m, __ubuf__ uint32_t* rc, bool mixRound)
{
    PqcPlaneChiLane(u, c0, a, b, c, next, base, half, m, rc, mixRound);
    PqcPlaneChiLane(u, c1, b, c, d, next, base + 128, half, m, rc, false);
    PqcPlaneChiLane(u, c2, c, d, e, next, base + 256, half, m, rc, false);
    PqcPlaneChiLane(u, c3, d, e, a, next, base + 384, half, m, rc, false);
    PqcPlaneChiLane(u, c4, e, a, b, next, base + 512, half, m, rc, false);
    AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
}

struct PqcPlaneRowView {
    __ubuf__ uint32_t* state;
    __ubuf__ uint32_t* next;
    __ubuf__ uint32_t* rc;
    uint16_t half;
    AscendC::Reg::RegTensor<uint32_t>& theta0l;
    AscendC::Reg::RegTensor<uint32_t>& theta0h;
    AscendC::Reg::RegTensor<uint32_t>& theta1l;
    AscendC::Reg::RegTensor<uint32_t>& theta1h;
    AscendC::Reg::RegTensor<uint32_t>& theta2l;
    AscendC::Reg::RegTensor<uint32_t>& theta2h;
    AscendC::Reg::RegTensor<uint32_t>& theta3l;
    AscendC::Reg::RegTensor<uint32_t>& theta3h;
    AscendC::Reg::RegTensor<uint32_t>& theta4l;
    AscendC::Reg::RegTensor<uint32_t>& theta4h;
    AscendC::Reg::RegTensor<uint32_t>& c0;
    AscendC::Reg::RegTensor<uint32_t>& c1;
    AscendC::Reg::RegTensor<uint32_t>& c2;
    AscendC::Reg::RegTensor<uint32_t>& c3;
    AscendC::Reg::RegTensor<uint32_t>& c4;
    AscendC::Reg::MaskReg& m;
};

__simd_callee__ inline void PqcPlaneLoadRow0(
    PqcPlaneRowView& view, AscendC::Reg::RegTensor<uint32_t>& a, AscendC::Reg::RegTensor<uint32_t>& b,
    AscendC::Reg::RegTensor<uint32_t>& c, AscendC::Reg::RegTensor<uint32_t>& d, AscendC::Reg::RegTensor<uint32_t>& e)
{
    AscendC::Reg::RegTensor<uint32_t> dl, dh;
    PqcPlaneSelectDelta(dl, dh, view.theta0l, view.theta0h, view.half);
    PqcPlaneLane<0, 0>(a, view.state, view.half, dl, dh, view.m);
    PqcPlaneSelectDelta(dl, dh, view.theta1l, view.theta1h, view.half);
    PqcPlaneLane<768, 44>(b, view.state, view.half, dl, dh, view.m);
    PqcPlaneSelectDelta(dl, dh, view.theta2l, view.theta2h, view.half);
    PqcPlaneLane<1536, 43>(c, view.state, view.half, dl, dh, view.m);
    PqcPlaneSelectDelta(dl, dh, view.theta3l, view.theta3h, view.half);
    PqcPlaneLane<2304, 21>(d, view.state, view.half, dl, dh, view.m);
    PqcPlaneSelectDelta(dl, dh, view.theta4l, view.theta4h, view.half);
    PqcPlaneLane<3072, 14>(e, view.state, view.half, dl, dh, view.m);
}

__simd_callee__ inline void PqcPlaneLoadRow1(
    PqcPlaneRowView& view, AscendC::Reg::RegTensor<uint32_t>& a, AscendC::Reg::RegTensor<uint32_t>& b,
    AscendC::Reg::RegTensor<uint32_t>& c, AscendC::Reg::RegTensor<uint32_t>& d, AscendC::Reg::RegTensor<uint32_t>& e)
{
    AscendC::Reg::RegTensor<uint32_t> dl, dh;
    PqcPlaneSelectDelta(dl, dh, view.theta3l, view.theta3h, view.half);
    PqcPlaneLane<384, 28>(a, view.state, view.half, dl, dh, view.m);
    PqcPlaneSelectDelta(dl, dh, view.theta4l, view.theta4h, view.half);
    PqcPlaneLane<1152, 20>(b, view.state, view.half, dl, dh, view.m);
    PqcPlaneSelectDelta(dl, dh, view.theta0l, view.theta0h, view.half);
    PqcPlaneLane<1280, 3>(c, view.state, view.half, dl, dh, view.m);
    PqcPlaneSelectDelta(dl, dh, view.theta1l, view.theta1h, view.half);
    PqcPlaneLane<2048, 45>(d, view.state, view.half, dl, dh, view.m);
    PqcPlaneSelectDelta(dl, dh, view.theta2l, view.theta2h, view.half);
    PqcPlaneLane<2816, 61>(e, view.state, view.half, dl, dh, view.m);
}

__simd_callee__ inline void PqcPlaneLoadRow2(
    PqcPlaneRowView& view, AscendC::Reg::RegTensor<uint32_t>& a, AscendC::Reg::RegTensor<uint32_t>& b,
    AscendC::Reg::RegTensor<uint32_t>& c, AscendC::Reg::RegTensor<uint32_t>& d, AscendC::Reg::RegTensor<uint32_t>& e)
{
    AscendC::Reg::RegTensor<uint32_t> dl, dh;
    PqcPlaneSelectDelta(dl, dh, view.theta1l, view.theta1h, view.half);
    PqcPlaneLane<128, 1>(a, view.state, view.half, dl, dh, view.m);
    PqcPlaneSelectDelta(dl, dh, view.theta2l, view.theta2h, view.half);
    PqcPlaneLane<896, 6>(b, view.state, view.half, dl, dh, view.m);
    PqcPlaneSelectDelta(dl, dh, view.theta3l, view.theta3h, view.half);
    PqcPlaneLane<1664, 25>(c, view.state, view.half, dl, dh, view.m);
    PqcPlaneSelectDelta(dl, dh, view.theta4l, view.theta4h, view.half);
    PqcPlaneLane<2432, 8>(d, view.state, view.half, dl, dh, view.m);
    PqcPlaneSelectDelta(dl, dh, view.theta0l, view.theta0h, view.half);
    PqcPlaneLane<2560, 18>(e, view.state, view.half, dl, dh, view.m);
}

__simd_callee__ inline void PqcPlaneLoadRow3(
    PqcPlaneRowView& view, AscendC::Reg::RegTensor<uint32_t>& a, AscendC::Reg::RegTensor<uint32_t>& b,
    AscendC::Reg::RegTensor<uint32_t>& c, AscendC::Reg::RegTensor<uint32_t>& d, AscendC::Reg::RegTensor<uint32_t>& e)
{
    AscendC::Reg::RegTensor<uint32_t> dl, dh;
    PqcPlaneSelectDelta(dl, dh, view.theta4l, view.theta4h, view.half);
    PqcPlaneLane<512, 27>(a, view.state, view.half, dl, dh, view.m);
    PqcPlaneSelectDelta(dl, dh, view.theta0l, view.theta0h, view.half);
    PqcPlaneLane<640, 36>(b, view.state, view.half, dl, dh, view.m);
    PqcPlaneSelectDelta(dl, dh, view.theta1l, view.theta1h, view.half);
    PqcPlaneLane<1408, 10>(c, view.state, view.half, dl, dh, view.m);
    PqcPlaneSelectDelta(dl, dh, view.theta2l, view.theta2h, view.half);
    PqcPlaneLane<2176, 15>(d, view.state, view.half, dl, dh, view.m);
    PqcPlaneSelectDelta(dl, dh, view.theta3l, view.theta3h, view.half);
    PqcPlaneLane<2944, 56>(e, view.state, view.half, dl, dh, view.m);
}

__simd_callee__ inline void PqcPlaneLoadRow4(
    PqcPlaneRowView& view, AscendC::Reg::RegTensor<uint32_t>& a, AscendC::Reg::RegTensor<uint32_t>& b,
    AscendC::Reg::RegTensor<uint32_t>& c, AscendC::Reg::RegTensor<uint32_t>& d, AscendC::Reg::RegTensor<uint32_t>& e)
{
    AscendC::Reg::RegTensor<uint32_t> dl, dh;
    PqcPlaneSelectDelta(dl, dh, view.theta2l, view.theta2h, view.half);
    PqcPlaneLane<256, 62>(a, view.state, view.half, dl, dh, view.m);
    PqcPlaneSelectDelta(dl, dh, view.theta3l, view.theta3h, view.half);
    PqcPlaneLane<1024, 55>(b, view.state, view.half, dl, dh, view.m);
    PqcPlaneSelectDelta(dl, dh, view.theta4l, view.theta4h, view.half);
    PqcPlaneLane<1792, 39>(c, view.state, view.half, dl, dh, view.m);
    PqcPlaneSelectDelta(dl, dh, view.theta0l, view.theta0h, view.half);
    PqcPlaneLane<1920, 41>(d, view.state, view.half, dl, dh, view.m);
    PqcPlaneSelectDelta(dl, dh, view.theta1l, view.theta1h, view.half);
    PqcPlaneLane<2688, 2>(e, view.state, view.half, dl, dh, view.m);
}

template <int Row>
__simd_callee__ inline void PqcPlaneRow(PqcPlaneRowView& view)
{
    using namespace AscendC::Reg;
    RegTensor<uint32_t> a, b, c, d, e, u;
    if constexpr (Row == 0) {
        PqcPlaneLoadRow0(view, a, b, c, d, e);
    } else if constexpr (Row == 1) {
        PqcPlaneLoadRow1(view, a, b, c, d, e);
    } else if constexpr (Row == 2) {
        PqcPlaneLoadRow2(view, a, b, c, d, e);
    } else if constexpr (Row == 3) {
        PqcPlaneLoadRow3(view, a, b, c, d, e);
    } else {
        PqcPlaneLoadRow4(view, a, b, c, d, e);
    }
    PqcPlaneChiRow(
        a, b, c, d, e, u, view.c0, view.c1, view.c2, view.c3, view.c4, view.next, Row * 640, view.half, view.m, view.rc,
        Row == 0);
}

__simd_callee__ inline void PqcPlaneStoreParity(
    __ubuf__ uint32_t* parity, uint16_t half, AscendC::Reg::MaskReg& m, AscendC::Reg::RegTensor<uint32_t>& c0,
    AscendC::Reg::RegTensor<uint32_t>& c1, AscendC::Reg::RegTensor<uint32_t>& c2, AscendC::Reg::RegTensor<uint32_t>& c3,
    AscendC::Reg::RegTensor<uint32_t>& c4)
{
    using namespace AscendC::Reg;
    StoreAlign(parity + 0 + half * 64, c0, m);
    StoreAlign(parity + 128 + half * 64, c1, m);
    StoreAlign(parity + 256 + half * 64, c2, m);
    StoreAlign(parity + 384 + half * 64, c3, m);
    StoreAlign(parity + 512 + half * 64, c4, m);
}

__simd_vf__ inline void PqcPlaneRound(
    __ubuf__ uint32_t* state, __ubuf__ uint32_t* next, __ubuf__ uint32_t* rc, __ubuf__ uint32_t* parity)
{
    using namespace AscendC::Reg;
    MaskReg m = CreateMask<uint32_t>();
    RegTensor<uint32_t> d0l, d0h, d1l, d1h, d2l, d2h, d3l, d3h, d4l, d4h;
    PqcPlaneTheta(parity, d0l, d0h, d1l, d1h, d2l, d2h, d3l, d3h, d4l, d4h, m);
    AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_LOAD, AscendC::Reg::MemType::VEC_STORE>();
#pragma unroll
    for (uint16_t half = 0; half < 2; ++half) {
        RegTensor<uint32_t> c0, c1, c2, c3, c4;
        Duplicate(c0, 0U);
        Duplicate(c1, 0U);
        Duplicate(c2, 0U);
        Duplicate(c3, 0U);
        Duplicate(c4, 0U);
        PqcPlaneRowView view{state, next, rc,  half, d0l, d0h, d1l, d1h, d2l, d2h,
                             d3l,   d3h,  d4l, d4h,  c0,  c1,  c2,  c3,  c4,  m};
        PqcPlaneRow<0>(view);
        PqcPlaneStoreParity(parity, half, m, c0, c1, c2, c3, c4);
        PqcPlaneRow<1>(view);
        PqcPlaneStoreParity(parity, half, m, c0, c1, c2, c3, c4);
        PqcPlaneRow<2>(view);
        PqcPlaneStoreParity(parity, half, m, c0, c1, c2, c3, c4);
        PqcPlaneRow<3>(view);
        PqcPlaneStoreParity(parity, half, m, c0, c1, c2, c3, c4);
        PqcPlaneRow<4>(view);
        PqcPlaneStoreParity(parity, half, m, c0, c1, c2, c3, c4);
    }
}
template <bool HalfRows = true>
__aicore__ inline void PqcPlanePermutation(
    __ubuf__ uint32_t* state, __ubuf__ uint32_t* temp, __ubuf__ uint32_t* constants)
{
    auto* parity = temp + 3200;
    asc_vf_call<PqcPlaneInit>(state, parity);
    AscendC::PipeBarrier<PIPE_V>();
#pragma nounroll
    for (uint32_t r = 0; r < 24; r += 2) {
        asc_vf_call<PqcPlaneRound>(state, temp, constants + 2 * r, parity);
        AscendC::PipeBarrier<PIPE_V>();
        asc_vf_call<PqcPlaneRound>(temp, state, constants + 2 * r + 2, parity);
        AscendC::PipeBarrier<PIPE_V>();
    }
}
} // namespace ascend_pqc
#endif
