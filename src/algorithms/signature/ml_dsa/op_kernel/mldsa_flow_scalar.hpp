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
 * ML-DSA Sign/Verify 共用的标量 Keccak 与模运算辅助函数。
 * 由 mldsa_flow.cpp 与 mldsa_flow_v3.cpp 在匿名命名空间内包含，避免两份翻译单元复制同一实现。
 */
#pragma once

constexpr uint32_t kShake128Rate = 168;
constexpr uint32_t kShake256Rate = 136;
constexpr int32_t kQ = kMlDsaModulus;
constexpr int32_t kVerifyDebugOffset = kMldsaFlowCt0Poly * kPolynomialDegree * static_cast<int32_t>(sizeof(int32_t));

struct KeccakLane {
    uint32_t lo;
    uint32_t hi;
};

constexpr uint32_t kKeccakRoundConstantLo[24] = {
    0x00000001U, 0x00008082U, 0x0000808aU, 0x80008000U, 0x0000808bU, 0x80000001U, 0x80008081U, 0x00008009U,
    0x0000008aU, 0x00000088U, 0x80008009U, 0x8000000aU, 0x8000808bU, 0x0000008bU, 0x00008089U, 0x00008003U,
    0x00008002U, 0x00000080U, 0x0000800aU, 0x8000000aU, 0x80008081U, 0x00008080U, 0x80000001U, 0x80008008U};
constexpr uint32_t kKeccakRoundConstantHi[24] = {
    0x00000000U, 0x00000000U, 0x80000000U, 0x80000000U, 0x00000000U, 0x00000000U, 0x80000000U, 0x80000000U,
    0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x80000000U, 0x80000000U, 0x80000000U,
    0x80000000U, 0x80000000U, 0x00000000U, 0x80000000U, 0x80000000U, 0x80000000U, 0x00000000U, 0x80000000U};
constexpr uint8_t kKeccakRhoCycle[24] = {1,  3,  6,  10, 15, 21, 28, 36, 45, 55, 2,  14,
                                         27, 41, 56, 8,  25, 43, 62, 18, 39, 61, 20, 44};
constexpr uint8_t kKeccakPiLane[24] = {10, 7,  11, 17, 18, 3, 5,  16, 8,  21, 24, 4,
                                       15, 23, 19, 13, 12, 2, 20, 14, 22, 9,  6,  1};

/** 64 位 lane 按位异或。 */
__aicore__ inline KeccakLane LaneXor(const KeccakLane& a, const KeccakLane& b) { return {a.lo ^ b.lo, a.hi ^ b.hi}; }

/** Keccak chi：a xor ((not b) and c)，保持常数时间位运算。 */
__aicore__ inline KeccakLane LaneChi(const KeccakLane& a, const KeccakLane& b, const KeccakLane& c)
{
    return {a.lo ^ ((~b.lo) & c.lo), a.hi ^ ((~b.hi) & c.hi)};
}

/** 64 位 lane 循环左移；amount 为公开轮常数。 */
__aicore__ inline KeccakLane RotateLeft(const KeccakLane& value, uint32_t amount)
{
    if (amount == 0)
        return value;
    if (amount < 32) {
        return {
            (value.lo << amount) | (value.hi >> (32U - amount)), (value.hi << amount) | (value.lo >> (32U - amount))};
    }
    if (amount == 32)
        return {value.hi, value.lo};
    const uint32_t shift = amount - 32U;
    return {(value.hi << shift) | (value.lo >> (32U - shift)), (value.lo << shift) | (value.hi >> (32U - shift))};
}

/** Keccak theta：列奇偶与相邻列旋转异或。 */
__aicore__ inline void KeccakTheta(KeccakLane state[25])
{
    KeccakLane column[5];
#pragma unroll
    for (uint32_t x = 0; x < 5; ++x) {
        KeccakLane value = LaneXor(state[x], state[x + 5]);
        value = LaneXor(value, state[x + 10]);
        value = LaneXor(value, state[x + 15]);
        column[x] = LaneXor(value, state[x + 20]);
    }
    const KeccakLane d0 = LaneXor(column[4], RotateLeft(column[1], 1));
    const KeccakLane d1 = LaneXor(column[0], RotateLeft(column[2], 1));
    const KeccakLane d2 = LaneXor(column[1], RotateLeft(column[3], 1));
    const KeccakLane d3 = LaneXor(column[2], RotateLeft(column[4], 1));
    const KeccakLane d4 = LaneXor(column[3], RotateLeft(column[0], 1));
#pragma unroll
    for (uint32_t y = 0; y < 25; y += 5) {
        state[y] = LaneXor(state[y], d0);
        state[y + 1] = LaneXor(state[y + 1], d1);
        state[y + 2] = LaneXor(state[y + 2], d2);
        state[y + 3] = LaneXor(state[y + 3], d3);
        state[y + 4] = LaneXor(state[y + 4], d4);
    }
}

/** Keccak rho/pi：按公开置换表旋转并重排 lane。 */
__aicore__ inline void KeccakRhoPi(KeccakLane state[25])
{
    KeccakLane carried = state[1];
#pragma unroll
    for (uint32_t i = 0; i < 24; ++i) {
        const uint32_t lane = kKeccakPiLane[i];
        const KeccakLane next = state[lane];
        state[lane] = RotateLeft(carried, kKeccakRhoCycle[i]);
        carried = next;
    }
}

/** Keccak chi 与 iota：行内非线性混合后异或轮常数。 */
__aicore__ inline void KeccakChiIota(KeccakLane state[25], uint32_t round)
{
#pragma unroll
    for (uint32_t y = 0; y < 25; y += 5) {
        const KeccakLane a0 = state[y];
        const KeccakLane a1 = state[y + 1];
        const KeccakLane a2 = state[y + 2];
        const KeccakLane a3 = state[y + 3];
        const KeccakLane a4 = state[y + 4];
        state[y] = LaneChi(a0, a1, a2);
        state[y + 1] = LaneChi(a1, a2, a3);
        state[y + 2] = LaneChi(a2, a3, a4);
        state[y + 3] = LaneChi(a3, a4, a0);
        state[y + 4] = LaneChi(a4, a0, a1);
    }
    state[0].lo ^= kKeccakRoundConstantLo[round];
    state[0].hi ^= kKeccakRoundConstantHi[round];
}

/** 标量 Keccak-f[1600]：24 轮 theta/rho-pi/chi-iota，顺序与原实现一致。 */
__aicore__ inline void KeccakF1600Scalar(KeccakLane state[25])
{
    for (uint32_t round = 0; round < 24; ++round) {
        KeccakTheta(state);
        KeccakRhoPi(state);
        KeccakChiIota(state, round);
    }
}

__aicore__ inline void ClearState(KeccakLane state[25])
{
#pragma unroll
    for (uint32_t i = 0; i < 25; ++i)
        state[i] = {0, 0};
}

__aicore__ inline void XorByte(KeccakLane state[25], uint32_t position, uint8_t value)
{
    const uint32_t lane = position >> 3;
    const uint32_t byte = position & 7U;
    if (byte < 4)
        state[lane].lo ^= static_cast<uint32_t>(value) << (8U * byte);
    else
        state[lane].hi ^= static_cast<uint32_t>(value) << (8U * (byte - 4U));
}

__aicore__ inline uint8_t ExtractByte(const KeccakLane state[25], uint32_t position)
{
    const uint32_t byte = position & 7U;
    const uint32_t word = byte < 4 ? state[position >> 3].lo : state[position >> 3].hi;
    return static_cast<uint8_t>(word >> (8U * (byte & 3U)));
}

__aicore__ inline void FinalizeShake(KeccakLane state[25], uint32_t position, uint32_t rate)
{
    XorByte(state, position, 0x1f);
    XorByte(state, rate - 1, 0x80);
}

__aicore__ inline int32_t ReduceSigned(int32_t value)
{
    const int32_t quotient = (value + (1 << 22)) >> 23;
    return value - quotient * kQ;
}

__aicore__ inline int32_t Canonical(int32_t value)
{
    value = ReduceSigned(value);
    if (value < 0)
        value += kQ;
    return value;
}

__aicore__ inline bool NormFails(int32_t value, int32_t bound)
{
    const int32_t mask = value >> 31;
    const int32_t magnitude = (value ^ mask) - mask;
    return magnitude >= bound;
}

__aicore__ inline void Decompose(int32_t value, int32_t gamma2, int32_t& low, int32_t& high)
{
    high = (value + 127) >> 7;
    if (gamma2 == (kQ - 1) / 88) {
        high = (high * 11275 + (1 << 23)) >> 24;
        high &= ~((43 - high) >> 31);
    } else {
        high = (high * 1025 + (1 << 21)) >> 22;
        high &= 15;
    }
    low = value - high * 2 * gamma2;
    low -= kQ & (((kQ - 1) / 2 - low) >> 31);
}

__aicore__ inline int32_t UseHint(int32_t value, int32_t hint, int32_t gamma2)
{
    int32_t low = 0;
    int32_t high = 0;
    Decompose(value, gamma2, low, high);
    const int32_t maximum = gamma2 == (kQ - 1) / 88 ? 43 : 15;
    const int32_t step = 1 + 2 * ((low - 1) >> 31);
    int32_t adjusted = high + step;
    adjusted += (maximum + 1) & (adjusted >> 31);
    adjusted -= (maximum + 1) & ((maximum - adjusted) >> 31);
    const int32_t use = -(hint != 0);
    return high ^ ((high ^ adjusted) & use);
}
