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
template <int Source, int Rotation>
__simd_callee__ inline void KeccakPlaneRotate(
    __ubuf__ uint32_t* state, uint16_t half, AscendC::Reg::RegTensor<uint32_t>& result,
    AscendC::Reg::RegTensor<uint32_t>& low, AscendC::Reg::RegTensor<uint32_t>& high, AscendC::Reg::MaskReg& m)
{
    using namespace AscendC::Reg;
    RegTensor<uint32_t> u, v, dl, dh;
    if (half == 0) {
        dl = low;
        dh = high;
    } else {
        dl = high;
        dh = low;
    }
    LoadAlign(u, state + Source * 128 + half * 64);
    Xor(u, u, dl, m);
    if constexpr (Rotation == 0) {
        result = u;
    } else {
        LoadAlign(v, state + Source * 128 + (half ^ 1) * 64);
        Xor(v, v, dh, m);
        if constexpr (Rotation >= 32) {
            RegTensor<uint32_t> swap = u;
            u = v;
            v = swap;
        }
        ShiftLefts(u, u, int16_t(Rotation & 31), m);
        ShiftRights(v, v, int16_t(32 - (Rotation & 31)), m);
        Or(result, u, v, m);
    }
}
__simd_callee__ inline void KeccakHalfPlane(
    __ubuf__ uint32_t* state, __ubuf__ uint32_t* next, __ubuf__ uint32_t* rc, uint16_t half,
    AscendC::Reg::RegTensor<uint32_t>& d0l, AscendC::Reg::RegTensor<uint32_t>& d0h,
    AscendC::Reg::RegTensor<uint32_t>& d1l, AscendC::Reg::RegTensor<uint32_t>& d1h,
    AscendC::Reg::RegTensor<uint32_t>& d2l, AscendC::Reg::RegTensor<uint32_t>& d2h,
    AscendC::Reg::RegTensor<uint32_t>& d3l, AscendC::Reg::RegTensor<uint32_t>& d3h,
    AscendC::Reg::RegTensor<uint32_t>& d4l, AscendC::Reg::RegTensor<uint32_t>& d4h,
    AscendC::Reg::RegTensor<uint32_t>& c0, AscendC::Reg::RegTensor<uint32_t>& c1, AscendC::Reg::RegTensor<uint32_t>& c2,
    AscendC::Reg::RegTensor<uint32_t>& c3, AscendC::Reg::RegTensor<uint32_t>& c4, AscendC::Reg::MaskReg& m)
{
    using namespace AscendC::Reg;
    RegTensor<uint32_t> b0, b1, b2, b3, b4;
    KeccakPlaneRotate<0, 0>(state, half, b0, d0l, d0h, m);
    KeccakPlaneRotate<6, 44>(state, half, b1, d1l, d1h, m);
    KeccakPlaneRotate<12, 43>(state, half, b2, d2l, d2h, m);
    KeccakPlaneRotate<18, 21>(state, half, b3, d3l, d3h, m);
    KeccakPlaneRotate<24, 14>(state, half, b4, d4l, d4h, m);
    KeccakChiRow<0, true>(next, rc, half, b0, b1, b2, b3, b4, c0, c1, c2, c3, c4, m);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    KeccakPlaneRotate<3, 28>(state, half, b0, d3l, d3h, m);
    KeccakPlaneRotate<9, 20>(state, half, b1, d4l, d4h, m);
    KeccakPlaneRotate<10, 3>(state, half, b2, d0l, d0h, m);
    KeccakPlaneRotate<16, 45>(state, half, b3, d1l, d1h, m);
    KeccakPlaneRotate<22, 61>(state, half, b4, d2l, d2h, m);
    KeccakChiRow<1, true>(next, rc, half, b0, b1, b2, b3, b4, c0, c1, c2, c3, c4, m);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    KeccakPlaneRotate<1, 1>(state, half, b0, d1l, d1h, m);
    KeccakPlaneRotate<7, 6>(state, half, b1, d2l, d2h, m);
    KeccakPlaneRotate<13, 25>(state, half, b2, d3l, d3h, m);
    KeccakPlaneRotate<19, 8>(state, half, b3, d4l, d4h, m);
    KeccakPlaneRotate<20, 18>(state, half, b4, d0l, d0h, m);
    KeccakChiRow<2, true>(next, rc, half, b0, b1, b2, b3, b4, c0, c1, c2, c3, c4, m);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    KeccakPlaneRotate<4, 27>(state, half, b0, d4l, d4h, m);
    KeccakPlaneRotate<5, 36>(state, half, b1, d0l, d0h, m);
    KeccakPlaneRotate<11, 10>(state, half, b2, d1l, d1h, m);
    KeccakPlaneRotate<17, 15>(state, half, b3, d2l, d2h, m);
    KeccakPlaneRotate<23, 56>(state, half, b4, d3l, d3h, m);
    KeccakChiRow<3, true>(next, rc, half, b0, b1, b2, b3, b4, c0, c1, c2, c3, c4, m);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    KeccakPlaneRotate<2, 62>(state, half, b0, d2l, d2h, m);
    KeccakPlaneRotate<8, 55>(state, half, b1, d3l, d3h, m);
    KeccakPlaneRotate<14, 39>(state, half, b2, d4l, d4h, m);
    KeccakPlaneRotate<15, 41>(state, half, b3, d0l, d0h, m);
    KeccakPlaneRotate<21, 2>(state, half, b4, d1l, d1h, m);
    KeccakChiRow<4, true>(next, rc, half, b0, b1, b2, b3, b4, c0, c1, c2, c3, c4, m);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
}
#if PQC_BATCH_PERMUTATION_MODE == 9
__simd_callee__
#else
__simd_vf__
#endif
    inline void
    PqcPlaneRound(__ubuf__ uint32_t* state, __ubuf__ uint32_t* next, __ubuf__ uint32_t* rc, __ubuf__ uint32_t* parity)
{
    using namespace AscendC::Reg;
    MaskReg m = CreateMask<uint32_t>();
    RegTensor<uint32_t> d0l, d0h, d1l, d1h, d2l, d2h, d3l, d3h, d4l, d4h;
    KeccakLoadDeltas(parity, d0l, d0h, d1l, d1h, d2l, d2h, d3l, d3h, d4l, d4h, m);
    LocalMemBar<MemType::VEC_LOAD, MemType::VEC_STORE>();
#pragma unroll
    for (uint16_t half = 0; half < 2; ++half) {
        RegTensor<uint32_t> c0, c1, c2, c3, c4;
        KeccakHalfPlane(state, next, rc, half, d0l, d0h, d1l, d1h, d2l, d2h, d3l, d3h, d4l, d4h, c0, c1, c2, c3, c4, m);
        StoreAlign(parity + 0 + half * 64, c0, m);
        StoreAlign(parity + 128 + half * 64, c1, m);
        StoreAlign(parity + 256 + half * 64, c2, m);
        StoreAlign(parity + 384 + half * 64, c3, m);
        StoreAlign(parity + 512 + half * 64, c4, m);
    }
}
#if PQC_BATCH_PERMUTATION_MODE == 9
// Use one non-unrolled round body rather than two expanded copies. Only UB
// pointers and the round index cross the back edge, limiting the compiler's
// opportunity to keep first-round vector temporaries live into the second.
// The VF back-edge range and stack allocation still require device checks.
__simd_vf__ inline void PqcPlaneTwoRounds(
    __ubuf__ uint32_t* state, __ubuf__ uint32_t* temp, __ubuf__ uint32_t* rc, __ubuf__ uint32_t* parity)
{
    using namespace AscendC::Reg;
    auto* current = state;
    auto* next = temp;
#pragma nounroll
    for (uint16_t round = 0; round < 2; ++round) {
        PqcPlaneRound(current, next, rc + 2 * round, parity);
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        auto* swap = current;
        current = next;
        next = swap;
    }
}
// Retain the single-round driver as an ablation when this header is compiled
// in mode 9; asc_vf_call must still target a VF rather than the callee body.
__simd_vf__ inline void PqcPlaneSingleRound(
    __ubuf__ uint32_t* state, __ubuf__ uint32_t* next, __ubuf__ uint32_t* rc, __ubuf__ uint32_t* parity)
{
    PqcPlaneRound(state, next, rc, parity);
}
__aicore__ inline void PqcPlanePairPermutation(
    __ubuf__ uint32_t* state, __ubuf__ uint32_t* temp, __ubuf__ uint32_t* constants)
{
    auto* parity = temp + 3200;
    asc_vf_call<PqcPlaneInit>(state, parity);
    AscendC::PipeBarrier<PIPE_V>();
#pragma nounroll
    for (uint32_t r = 0; r < 24; r += 2) {
        asc_vf_call<PqcPlaneTwoRounds>(state, temp, constants + 2 * r, parity);
        AscendC::PipeBarrier<PIPE_V>();
    }
}
#endif
template <bool HalfRows = true>
__aicore__ inline void PqcPlanePermutation(
    __ubuf__ uint32_t* state, __ubuf__ uint32_t* temp, __ubuf__ uint32_t* constants)
{
    auto* parity = temp + 3200;
    asc_vf_call<PqcPlaneInit>(state, parity);
    AscendC::PipeBarrier<PIPE_V>();
#pragma nounroll
    for (uint32_t r = 0; r < 24; r += 2) {
#if PQC_BATCH_PERMUTATION_MODE == 9
        asc_vf_call<PqcPlaneSingleRound>(state, temp, constants + 2 * r, parity);
        AscendC::PipeBarrier<PIPE_V>();
        asc_vf_call<PqcPlaneSingleRound>(temp, state, constants + 2 * r + 2, parity);
        AscendC::PipeBarrier<PIPE_V>();
#else
        asc_vf_call<PqcPlaneRound>(state, temp, constants + 2 * r, parity);
        AscendC::PipeBarrier<PIPE_V>();
        asc_vf_call<PqcPlaneRound>(temp, state, constants + 2 * r + 2, parity);
        AscendC::PipeBarrier<PIPE_V>();
#endif
    }
}
} // namespace ascend_pqc
#endif
