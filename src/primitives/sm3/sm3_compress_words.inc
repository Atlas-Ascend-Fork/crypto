/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Shared compression after byte loading; array storage and erasure stay in the caller.

for (size_t i = 16; i < 68; ++i) {
    words[i] = Permutation1(words[i - 16] ^ words[i - 9] ^ RotateLeft(words[i - 3], 15)) ^
               RotateLeft(words[i - 13], 7) ^ words[i - 6];
}

uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
for (uint32_t round = 0; round < 64; ++round) {
    const uint32_t constant = round < 16 ? 0x79cc4519U : 0x7a879d8aU;
    const uint32_t rotatedA = RotateLeft(a, 12);
    const uint32_t sum1 = RotateLeft(rotatedA + e + RotateLeft(constant, round), 7);
    const uint32_t sum2 = sum1 ^ rotatedA;
    const uint32_t ff = round < 16 ? a ^ b ^ c : (a & b) | (a & c) | (b & c);
    const uint32_t gg = round < 16 ? e ^ f ^ g : (e & f) | (~e & g);
    const uint32_t nextA = ff + d + sum2 + (words[round] ^ words[round + 4]);
    const uint32_t nextE = gg + h + sum1 + words[round];
    d = c;
    c = RotateLeft(b, 9);
    b = a;
    a = nextA;
    h = g;
    g = RotateLeft(f, 19);
    f = e;
    e = Permutation0(nextE);
}
state_[0] ^= a;
state_[1] ^= b;
state_[2] ^= c;
state_[3] ^= d;
state_[4] ^= e;
state_[5] ^= f;
state_[6] ^= g;
state_[7] ^= h;
