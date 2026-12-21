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
#include "keccak_round.hpp"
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
using KeccakWord = AscendC::Reg::RegTensor<uint32_t>;
template <bool Carry>
__simd_callee__ inline void RegisterPairRows(
    __ubuf__ uint32_t* state, __ubuf__ uint32_t* next, __ubuf__ uint32_t* rc, KeccakWord& d0l, KeccakWord& d0h,
    KeccakWord& d1l, KeccakWord& d1h, KeccakWord& d2l, KeccakWord& d2h, KeccakWord& d3l, KeccakWord& d3h,
    KeccakWord& d4l, KeccakWord& d4h, KeccakWord& c0l, KeccakWord& c0h, KeccakWord& c1l, KeccakWord& c1h,
    KeccakWord& c2l, KeccakWord& c2h, KeccakWord& c3l, KeccakWord& c3h, KeccakWord& c4l, KeccakWord& c4h,
    AscendC::Reg::MaskReg& m)
{
    using namespace AscendC::Reg;
    RegTensor<uint32_t> b0l, b0h, b1l, b1h, b2l, b2h, b3l, b3h, b4l, b4h;
    RegisterPairRotate<0, 0>(state, b0l, b0h, d0l, d0h, m);
    RegisterPairRotate<6, 44>(state, b1l, b1h, d1l, d1h, m);
    RegisterPairRotate<12, 43>(state, b2l, b2h, d2l, d2h, m);
    RegisterPairRotate<18, 21>(state, b3l, b3h, d3l, d3h, m);
    RegisterPairRotate<24, 14>(state, b4l, b4h, d4l, d4h, m);
    KeccakChiRow<0, Carry>(next, rc, 0, b0l, b1l, b2l, b3l, b4l, c0l, c1l, c2l, c3l, c4l, m);
    KeccakChiRow<0, Carry>(next, rc, 1, b0h, b1h, b2h, b3h, b4h, c0h, c1h, c2h, c3h, c4h, m);
    RegisterPairRotate<3, 28>(state, b0l, b0h, d3l, d3h, m);
    RegisterPairRotate<9, 20>(state, b1l, b1h, d4l, d4h, m);
    RegisterPairRotate<10, 3>(state, b2l, b2h, d0l, d0h, m);
    RegisterPairRotate<16, 45>(state, b3l, b3h, d1l, d1h, m);
    RegisterPairRotate<22, 61>(state, b4l, b4h, d2l, d2h, m);
    KeccakChiRow<1, Carry>(next, rc, 0, b0l, b1l, b2l, b3l, b4l, c0l, c1l, c2l, c3l, c4l, m);
    KeccakChiRow<1, Carry>(next, rc, 1, b0h, b1h, b2h, b3h, b4h, c0h, c1h, c2h, c3h, c4h, m);
    RegisterPairRotate<1, 1>(state, b0l, b0h, d1l, d1h, m);
    RegisterPairRotate<7, 6>(state, b1l, b1h, d2l, d2h, m);
    RegisterPairRotate<13, 25>(state, b2l, b2h, d3l, d3h, m);
    RegisterPairRotate<19, 8>(state, b3l, b3h, d4l, d4h, m);
    RegisterPairRotate<20, 18>(state, b4l, b4h, d0l, d0h, m);
    KeccakChiRow<2, Carry>(next, rc, 0, b0l, b1l, b2l, b3l, b4l, c0l, c1l, c2l, c3l, c4l, m);
    KeccakChiRow<2, Carry>(next, rc, 1, b0h, b1h, b2h, b3h, b4h, c0h, c1h, c2h, c3h, c4h, m);
    RegisterPairRotate<4, 27>(state, b0l, b0h, d4l, d4h, m);
    RegisterPairRotate<5, 36>(state, b1l, b1h, d0l, d0h, m);
    RegisterPairRotate<11, 10>(state, b2l, b2h, d1l, d1h, m);
    RegisterPairRotate<17, 15>(state, b3l, b3h, d2l, d2h, m);
    RegisterPairRotate<23, 56>(state, b4l, b4h, d3l, d3h, m);
    KeccakChiRow<3, Carry>(next, rc, 0, b0l, b1l, b2l, b3l, b4l, c0l, c1l, c2l, c3l, c4l, m);
    KeccakChiRow<3, Carry>(next, rc, 1, b0h, b1h, b2h, b3h, b4h, c0h, c1h, c2h, c3h, c4h, m);
    RegisterPairRotate<2, 62>(state, b0l, b0h, d2l, d2h, m);
    RegisterPairRotate<8, 55>(state, b1l, b1h, d3l, d3h, m);
    RegisterPairRotate<14, 39>(state, b2l, b2h, d4l, d4h, m);
    RegisterPairRotate<15, 41>(state, b3l, b3h, d0l, d0h, m);
    RegisterPairRotate<21, 2>(state, b4l, b4h, d1l, d1h, m);
    KeccakChiRow<4, Carry>(next, rc, 0, b0l, b1l, b2l, b3l, b4l, c0l, c1l, c2l, c3l, c4l, m);
    KeccakChiRow<4, Carry>(next, rc, 1, b0h, b1h, b2h, b3h, b4h, c0h, c1h, c2h, c3h, c4h, m);
}
template <bool Carry>
__simd_callee__ inline void RegisterPairRoundBody(
    __ubuf__ uint32_t* state, __ubuf__ uint32_t* next, __ubuf__ uint32_t* rc, __ubuf__ uint32_t* parity)
{
    using namespace AscendC::Reg;
    MaskReg m = CreateMask<uint32_t>();
    RegTensor<uint32_t> d0l, d0h, d1l, d1h, d2l, d2h, d3l, d3h, d4l, d4h;
    if constexpr (Carry) {
        KeccakLoadDeltas(parity, d0l, d0h, d1l, d1h, d2l, d2h, d3l, d3h, d4l, d4h, m);
    } else {
        RegTensor<uint32_t> p0l, p0h, p1l, p1h, p2l, p2h, p3l, p3h, p4l, p4h;
        KeccakColumn64<0>(state, p0l, p0h, m);
        KeccakColumn64<1>(state, p1l, p1h, m);
        KeccakColumn64<2>(state, p2l, p2h, m);
        KeccakColumn64<3>(state, p3l, p3h, m);
        KeccakColumn64<4>(state, p4l, p4h, m);
        KeccakDelta64(d0l, d0h, p4l, p4h, p1l, p1h, m);
        KeccakDelta64(d1l, d1h, p0l, p0h, p2l, p2h, m);
        KeccakDelta64(d2l, d2h, p1l, p1h, p3l, p3h, m);
        KeccakDelta64(d3l, d3h, p2l, p2h, p4l, p4h, m);
        KeccakDelta64(d4l, d4h, p3l, p3h, p0l, p0h, m);
    }
    RegTensor<uint32_t> c0l, c0h, c1l, c1h, c2l, c2h, c3l, c3h, c4l, c4h;
    RegisterPairRows<Carry>(
        state, next, rc, d0l, d0h, d1l, d1h, d2l, d2h, d3l, d3h, d4l, d4h, c0l, c0h, c1l, c1h, c2l, c2h, c3l, c3h, c4l,
        c4h, m);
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
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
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
