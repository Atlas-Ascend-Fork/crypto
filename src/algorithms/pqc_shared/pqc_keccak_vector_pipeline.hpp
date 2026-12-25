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
#include "kernel_operator.h"

// 64 independent states in SoA order. Fuse theta with rho/pi, preserving
// column parities in registers. Each round writes only one intermediate state.
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace ascend_pqc {
template <int X>
__simd_callee__ inline void KeccakColumn64(
    __ubuf__ uint32_t* state, AscendC::Reg::RegTensor<uint32_t>& lo, AscendC::Reg::RegTensor<uint32_t>& hi,
    AscendC::Reg::MaskReg& mask)
{
    using namespace AscendC::Reg;
    RegTensor<uint32_t> u;
    LoadAlign(lo, state + X * 128);
    LoadAlign(hi, state + X * 128 + 64);
    // bisheng cannot honor #pragma unroll on this SIMD loop.
    for (uint16_t y = 1; y < 5; ++y) {
        LoadAlign(u, state + (X + 5 * y) * 128);
        Xor(lo, lo, u, mask);
        LoadAlign(u, state + (X + 5 * y) * 128 + 64);
        Xor(hi, hi, u, mask);
    }
}

template <int Source, int Destination, int Rotation>
__simd_callee__ inline void KeccakThetaRotate64(
    __ubuf__ uint32_t* state, __ubuf__ uint32_t* next, AscendC::Reg::RegTensor<uint32_t>& dl,
    AscendC::Reg::RegTensor<uint32_t>& dh, AscendC::Reg::MaskReg& mask)
{
    using namespace AscendC::Reg;
    RegTensor<uint32_t> a, b, u, v, result;
    LoadAlign(a, state + Source * 128);
    LoadAlign(b, state + Source * 128 + 64);
    Xor(a, a, dl, mask);
    Xor(b, b, dh, mask);
    if constexpr (Rotation == 0) {
        StoreAlign(next + Destination * 128, a, mask);
        StoreAlign(next + Destination * 128 + 64, b, mask);
    } else {
        constexpr int16_t n = Rotation & 31;
        if constexpr (Rotation < 32) {
            ShiftLefts(u, a, n, mask);
            ShiftRights(v, b, int16_t(32 - n), mask);
            Or(result, u, v, mask);
            StoreAlign(next + Destination * 128, result, mask);
            ShiftLefts(u, b, n, mask);
            ShiftRights(v, a, int16_t(32 - n), mask);
        } else {
            ShiftLefts(u, b, n, mask);
            ShiftRights(v, a, int16_t(32 - n), mask);
            Or(result, u, v, mask);
            StoreAlign(next + Destination * 128, result, mask);
            ShiftLefts(u, a, n, mask);
            ShiftRights(v, b, int16_t(32 - n), mask);
        }
        Or(result, u, v, mask);
        StoreAlign(next + Destination * 128 + 64, result, mask);
    }
}

__simd_callee__ inline void KeccakDelta64(
    AscendC::Reg::RegTensor<uint32_t>& dl, AscendC::Reg::RegTensor<uint32_t>& dh, AscendC::Reg::RegTensor<uint32_t>& ll,
    AscendC::Reg::RegTensor<uint32_t>& lh, AscendC::Reg::RegTensor<uint32_t>& rl, AscendC::Reg::RegTensor<uint32_t>& rh,
    AscendC::Reg::MaskReg& mask)
{
    using namespace AscendC::Reg;
    RegTensor<uint32_t> u, v;
    ShiftLefts(u, rl, int16_t(1), mask);
    ShiftRights(v, rh, int16_t(31), mask);
    Or(dl, u, v, mask);
    Xor(dl, dl, ll, mask);
    ShiftLefts(u, rh, int16_t(1), mask);
    ShiftRights(v, rl, int16_t(31), mask);
    Or(dh, u, v, mask);
    Xor(dh, dh, lh, mask);
}

__simd_callee__ inline void KeccakParityTheta(
    __ubuf__ uint32_t* parity, AscendC::Reg::MaskReg& mask, AscendC::Reg::RegTensor<uint32_t>& d0l,
    AscendC::Reg::RegTensor<uint32_t>& d0h, AscendC::Reg::RegTensor<uint32_t>& d1l,
    AscendC::Reg::RegTensor<uint32_t>& d1h, AscendC::Reg::RegTensor<uint32_t>& d2l,
    AscendC::Reg::RegTensor<uint32_t>& d2h, AscendC::Reg::RegTensor<uint32_t>& d3l,
    AscendC::Reg::RegTensor<uint32_t>& d3h, AscendC::Reg::RegTensor<uint32_t>& d4l,
    AscendC::Reg::RegTensor<uint32_t>& d4h)
{
    using namespace AscendC::Reg;
    RegTensor<uint32_t> ll, lh, rl, rh;
    LoadAlign(ll, parity + 512);
    LoadAlign(lh, parity + 576);
    LoadAlign(rl, parity + 128);
    LoadAlign(rh, parity + 192);
    KeccakDelta64(d0l, d0h, ll, lh, rl, rh, mask);
    LoadAlign(ll, parity + 0);
    LoadAlign(lh, parity + 64);
    LoadAlign(rl, parity + 256);
    LoadAlign(rh, parity + 320);
    KeccakDelta64(d1l, d1h, ll, lh, rl, rh, mask);
    LoadAlign(ll, parity + 128);
    LoadAlign(lh, parity + 192);
    LoadAlign(rl, parity + 384);
    LoadAlign(rh, parity + 448);
    KeccakDelta64(d2l, d2h, ll, lh, rl, rh, mask);
    LoadAlign(ll, parity + 256);
    LoadAlign(lh, parity + 320);
    LoadAlign(rl, parity + 512);
    LoadAlign(rh, parity + 576);
    KeccakDelta64(d3l, d3h, ll, lh, rl, rh, mask);
    LoadAlign(ll, parity + 384);
    LoadAlign(lh, parity + 448);
    LoadAlign(rl, parity + 0);
    LoadAlign(rh, parity + 64);
    KeccakDelta64(d4l, d4h, ll, lh, rl, rh, mask);
}

__simd_callee__ inline void KeccakVectorChiStore(
    __ubuf__ uint32_t* state, __ubuf__ uint32_t* next, __ubuf__ uint32_t* constants, uint16_t round,
    AscendC::Reg::MaskReg& mask)
{
    using namespace AscendC::Reg;
    RegTensor<uint32_t> a, b, c, d, e, u, v, rc;
#pragma nounroll
    for (uint16_t half = 0; half < 2; ++half) {
        LoadAlign<uint32_t, LoadDist::DIST_BRC_B32>(rc, constants + 2 * round + half);
#pragma nounroll
        for (uint16_t row = 0; row < 5; ++row) {
            const uint32_t at = row * 640 + half * 64;
            LoadAlign(a, next + at);
            LoadAlign(b, next + at + 128);
            LoadAlign(c, next + at + 256);
            LoadAlign(d, next + at + 384);
            LoadAlign(e, next + at + 512);
            Not(u, b, mask);
            And(v, u, c, mask);
            Xor(v, a, v, mask);
            if (row == 0)
                Xor(v, v, rc, mask);
            StoreAlign(state + at, v, mask);
            Not(u, c, mask);
            And(v, u, d, mask);
            Xor(v, b, v, mask);
            StoreAlign(state + at + 128, v, mask);
            Not(u, d, mask);
            And(v, u, e, mask);
            Xor(v, c, v, mask);
            StoreAlign(state + at + 256, v, mask);
            Not(u, e, mask);
            And(v, u, a, mask);
            Xor(v, d, v, mask);
            StoreAlign(state + at + 384, v, mask);
            Not(u, a, mask);
            And(v, u, b, mask);
            Xor(v, e, v, mask);
            StoreAlign(state + at + 512, v, mask);
        }
    }
}

__simd_callee__ inline void KeccakVectorRoundPipelineBody(
    __ubuf__ uint32_t* state, __ubuf__ uint32_t* next, __ubuf__ uint32_t* constants, uint16_t round)
{
    using namespace AscendC::Reg;
    MaskReg mask = CreateMask<uint32_t>();
    RegTensor<uint32_t> c0l, c0h, c1l, c1h, c2l, c2h, c3l, c3h, c4l, c4h, dl, dh;
    KeccakColumn64<0>(state, c0l, c0h, mask);
    KeccakColumn64<1>(state, c1l, c1h, mask);
    KeccakColumn64<2>(state, c2l, c2h, mask);
    KeccakColumn64<3>(state, c3l, c3h, mask);
    KeccakColumn64<4>(state, c4l, c4h, mask);
    KeccakDelta64(dl, dh, c4l, c4h, c1l, c1h, mask);
    KeccakThetaRotate64<0, 0, 0>(state, next, dl, dh, mask);
    KeccakThetaRotate64<5, 16, 36>(state, next, dl, dh, mask);
    KeccakThetaRotate64<10, 7, 3>(state, next, dl, dh, mask);
    KeccakThetaRotate64<15, 23, 41>(state, next, dl, dh, mask);
    KeccakThetaRotate64<20, 14, 18>(state, next, dl, dh, mask);
    KeccakDelta64(dl, dh, c0l, c0h, c2l, c2h, mask);
    KeccakThetaRotate64<1, 10, 1>(state, next, dl, dh, mask);
    KeccakThetaRotate64<6, 1, 44>(state, next, dl, dh, mask);
    KeccakThetaRotate64<11, 17, 10>(state, next, dl, dh, mask);
    KeccakThetaRotate64<16, 8, 45>(state, next, dl, dh, mask);
    KeccakThetaRotate64<21, 24, 2>(state, next, dl, dh, mask);
    KeccakDelta64(dl, dh, c1l, c1h, c3l, c3h, mask);
    KeccakThetaRotate64<2, 20, 62>(state, next, dl, dh, mask);
    KeccakThetaRotate64<7, 11, 6>(state, next, dl, dh, mask);
    KeccakThetaRotate64<12, 2, 43>(state, next, dl, dh, mask);
    KeccakThetaRotate64<17, 18, 15>(state, next, dl, dh, mask);
    KeccakThetaRotate64<22, 9, 61>(state, next, dl, dh, mask);
    KeccakDelta64(dl, dh, c2l, c2h, c4l, c4h, mask);
    KeccakThetaRotate64<3, 5, 28>(state, next, dl, dh, mask);
    KeccakThetaRotate64<8, 21, 55>(state, next, dl, dh, mask);
    KeccakThetaRotate64<13, 12, 25>(state, next, dl, dh, mask);
    KeccakThetaRotate64<18, 3, 21>(state, next, dl, dh, mask);
    KeccakThetaRotate64<23, 19, 56>(state, next, dl, dh, mask);
    KeccakDelta64(dl, dh, c3l, c3h, c0l, c0h, mask);
    KeccakThetaRotate64<4, 15, 27>(state, next, dl, dh, mask);
    KeccakThetaRotate64<9, 6, 20>(state, next, dl, dh, mask);
    KeccakThetaRotate64<14, 22, 39>(state, next, dl, dh, mask);
    KeccakThetaRotate64<19, 13, 8>(state, next, dl, dh, mask);
    KeccakThetaRotate64<24, 4, 14>(state, next, dl, dh, mask);
    AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
    KeccakVectorChiStore(state, next, constants, round, mask);
    AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
}

__simd_vf__ inline void KeccakVectorRoundPipeline(
    __ubuf__ uint32_t* state, __ubuf__ uint32_t* next, __ubuf__ uint32_t* constants)
{
    KeccakVectorRoundPipelineBody(state, next, constants, 0);
}

__simd_vf__ inline void KeccakVectorPermutationPipeline(
    __ubuf__ uint32_t* state, __ubuf__ uint32_t* next, __ubuf__ uint32_t* constants)
{
#pragma nounroll
    for (uint16_t round = 0; round < 24; ++round)
        KeccakVectorRoundPipelineBody(state, next, constants, round);
}
} // namespace ascend_pqc
#endif
