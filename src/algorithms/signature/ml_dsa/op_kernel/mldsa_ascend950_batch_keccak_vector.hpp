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

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace ascend_pqc {

// [50 little-endian uint32 halves][64 independent streams]. Keep loops
// bounded at runtime so the compiler cannot hoist an entire state into regs.
__simd_vf__ inline void KeccakVectorTheta(__ubuf__ uint32_t* state, __ubuf__ uint32_t* temporary)
{
    using namespace AscendC::Reg;
    MaskReg mask = CreateMask<uint32_t>();
#pragma nounroll
    for (uint16_t x = 0; x < 5; ++x) {
        RegTensor<uint32_t> ll, lh, rl, rh, u, v, dl, dh;
        Duplicate(ll, 0U);
        Duplicate(lh, 0U);
        Duplicate(rl, 0U);
        Duplicate(rh, 0U);
#pragma nounroll
        for (uint16_t y = 0; y < 5; ++y) {
            const uint32_t left = (5 * y + (x + 4) % 5) * 128;
            const uint32_t right = (5 * y + (x + 1) % 5) * 128;
            LoadAlign(u, state + left);
            Xor(ll, ll, u, mask);
            LoadAlign(u, state + left + 64);
            Xor(lh, lh, u, mask);
            LoadAlign(u, state + right);
            Xor(rl, rl, u, mask);
            LoadAlign(u, state + right + 64);
            Xor(rh, rh, u, mask);
        }
        ShiftLefts(u, rl, int16_t(1), mask);
        ShiftRights(v, rh, int16_t(31), mask);
        Or(dl, u, v, mask);
        Xor(dl, dl, ll, mask);
        ShiftLefts(u, rh, int16_t(1), mask);
        ShiftRights(v, rl, int16_t(31), mask);
        Or(dh, u, v, mask);
        Xor(dh, dh, lh, mask);
#pragma nounroll
        for (uint16_t y = 0; y < 5; ++y) {
            const uint32_t offset = (5 * y + x) * 128;
            LoadAlign(u, state + offset);
            Xor(u, u, dl, mask);
            StoreAlign(temporary + offset, u, mask);
            LoadAlign(u, state + offset + 64);
            Xor(u, u, dh, mask);
            StoreAlign(temporary + offset + 64, u, mask);
        }
    }
}

template <uint32_t Source, uint32_t Destination, uint32_t Rotation>
__simd_callee__ inline void KeccakRotateLane(
    __ubuf__ uint32_t* temporary, __ubuf__ uint32_t* state, AscendC::Reg::MaskReg& mask)
{
    using namespace AscendC::Reg;
    constexpr int16_t n = Rotation & 31;
    RegTensor<uint32_t> a, b, u, v, result;
    LoadAlign(a, temporary + Source * 128 + (Rotation > 32 ? 64 : 0));
    LoadAlign(b, temporary + Source * 128 + (Rotation > 32 ? 0 : 64));
    ShiftLefts(u, a, n, mask);
    ShiftRights(v, b, int16_t(32 - n), mask);
    Or(result, u, v, mask);
    StoreAlign(state + Destination * 128, result, mask);
    ShiftLefts(u, b, n, mask);
    ShiftRights(v, a, int16_t(32 - n), mask);
    Or(result, u, v, mask);
    StoreAlign(state + Destination * 128 + 64, result, mask);
    // Keep each lane's registers local instead of hoisting all input loads.
    AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
}

__simd_vf__ inline void KeccakVectorRhoPi(__ubuf__ uint32_t* temporary, __ubuf__ uint32_t* state)
{
    using namespace AscendC::Reg;
    MaskReg mask = CreateMask<uint32_t>();
    RegTensor<uint32_t> lo, hi;
    LoadAlign(lo, temporary);
    StoreAlign(state, lo, mask);
    LoadAlign(hi, temporary + 64);
    StoreAlign(state + 64, hi, mask);
    AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
    KeccakRotateLane<1, 10, 1>(temporary, state, mask);
    KeccakRotateLane<10, 7, 3>(temporary, state, mask);
    KeccakRotateLane<7, 11, 6>(temporary, state, mask);
    KeccakRotateLane<11, 17, 10>(temporary, state, mask);
    KeccakRotateLane<17, 18, 15>(temporary, state, mask);
    KeccakRotateLane<18, 3, 21>(temporary, state, mask);
    KeccakRotateLane<3, 5, 28>(temporary, state, mask);
    KeccakRotateLane<5, 16, 36>(temporary, state, mask);
    KeccakRotateLane<16, 8, 45>(temporary, state, mask);
    KeccakRotateLane<8, 21, 55>(temporary, state, mask);
    KeccakRotateLane<21, 24, 2>(temporary, state, mask);
    KeccakRotateLane<24, 4, 14>(temporary, state, mask);
    KeccakRotateLane<4, 15, 27>(temporary, state, mask);
    KeccakRotateLane<15, 23, 41>(temporary, state, mask);
    KeccakRotateLane<23, 19, 56>(temporary, state, mask);
    KeccakRotateLane<19, 13, 8>(temporary, state, mask);
    KeccakRotateLane<13, 12, 25>(temporary, state, mask);
    KeccakRotateLane<12, 2, 43>(temporary, state, mask);
    KeccakRotateLane<2, 20, 62>(temporary, state, mask);
    KeccakRotateLane<20, 14, 18>(temporary, state, mask);
    KeccakRotateLane<14, 22, 39>(temporary, state, mask);
    KeccakRotateLane<22, 9, 61>(temporary, state, mask);
    KeccakRotateLane<9, 6, 20>(temporary, state, mask);
    KeccakRotateLane<6, 1, 44>(temporary, state, mask);
}

/** 向量 Keccak 一行两半平面的 chi。 */
__simd_callee__ inline void KeccakVectorChiRow(__ubuf__ uint32_t* state, uint16_t row, AscendC::Reg::MaskReg& mask)
{
    using namespace AscendC::Reg;
    RegTensor<uint32_t> a, b, c, d, e, u, v;
#pragma nounroll
    for (uint16_t half = 0; half < 2; ++half) {
        const uint32_t offset = row * 640 + half * 64;
        LoadAlign(a, state + offset);
        LoadAlign(b, state + offset + 128);
        LoadAlign(c, state + offset + 256);
        LoadAlign(d, state + offset + 384);
        LoadAlign(e, state + offset + 512);
        AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_LOAD, AscendC::Reg::MemType::VEC_STORE>();
        Not(u, b, mask);
        And(v, u, c, mask);
        Xor(v, a, v, mask);
        StoreAlign(state + offset, v, mask);
        Not(u, c, mask);
        And(v, u, d, mask);
        Xor(v, b, v, mask);
        StoreAlign(state + offset + 128, v, mask);
        Not(u, d, mask);
        And(v, u, e, mask);
        Xor(v, c, v, mask);
        StoreAlign(state + offset + 256, v, mask);
        Not(u, e, mask);
        And(v, u, a, mask);
        Xor(v, d, v, mask);
        StoreAlign(state + offset + 384, v, mask);
        Not(u, a, mask);
        And(v, u, b, mask);
        Xor(v, e, v, mask);
        StoreAlign(state + offset + 512, v, mask);
    }
}

__simd_vf__ inline void KeccakVectorChiIota(__ubuf__ uint32_t* state, __ubuf__ uint32_t* rc)
{
    using namespace AscendC::Reg;
    MaskReg mask = CreateMask<uint32_t>();
    RegTensor<uint32_t> a, u;
#pragma nounroll
    for (uint16_t row = 0; row < 5; ++row)
        KeccakVectorChiRow(state, row, mask);
    AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
    LoadAlign(a, state);
    LoadAlign<uint32_t, LoadDist::DIST_BRC_B32>(u, rc);
    Xor(a, a, u, mask);
    StoreAlign(state, a, mask);
    LoadAlign(a, state + 64);
    LoadAlign<uint32_t, LoadDist::DIST_BRC_B32>(u, rc + 1);
    Xor(a, a, u, mask);
    StoreAlign(state + 64, a, mask);
}

__aicore__ inline void KeccakF1600Vector(
    __ubuf__ uint32_t* state, __ubuf__ uint32_t* temporary, __ubuf__ uint32_t* constants)
{
#pragma nounroll
    for (uint32_t round = 0; round < 24; ++round) {
        asc_vf_call<KeccakVectorTheta>(state, temporary);
        AscendC::PipeBarrier<PIPE_V>();
        asc_vf_call<KeccakVectorRhoPi>(temporary, state);
        AscendC::PipeBarrier<PIPE_V>();
        asc_vf_call<KeccakVectorChiIota>(state, constants + 2 * round);
        AscendC::PipeBarrier<PIPE_V>();
    }
}
} // namespace ascend_pqc
#endif
