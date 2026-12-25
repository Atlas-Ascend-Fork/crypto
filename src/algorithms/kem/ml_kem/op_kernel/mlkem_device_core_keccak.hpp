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
 * Shared Keccak/SHAKE sponge used by mlkem_device_core.hpp and mlkem_encaps_vdot_core.hpp.
 */
#pragma once
#include "mlkem_device_core_macros.hpp"

namespace pqc_mlkem_device {
struct Workspace {
    int32_t s[4][256], t[4][256], r[4][256];
    int32_t a[256], b[256], acc[256], base_roots[128];
    uint8_t input[8192], output[8192], temp[2048];
    uint8_t rho[32], sigma[32], kr[64], hash[32], message[32], fallback[32];
};
struct Lane {
    uint32_t lo, hi;
};
MLKEM_DEVICE_FN Lane lx(Lane a, Lane b) { return {a.lo ^ b.lo, a.hi ^ b.hi}; }
MLKEM_DEVICE_FN Lane rot(Lane a, uint32_t n)
{
    if (!n)
        return a;
    if (n == 32)
        return {a.hi, a.lo};
    if (n > 32) {
        Lane b = {a.hi, a.lo};
        a = b;
        n -= 32;
    }
    return {(a.lo << n) | (a.hi >> (32 - n)), (a.hi << n) | (a.lo >> (32 - n))};
}
MLKEM_DEVICE_FN void permutation(Lane a[25])
{
    const uint32_t lo[24] = {1,      0x8082, 0x808a,     0x80008000, 0x808b,     0x80000001, 0x80008081, 0x8009,
                             0x8a,   0x88,   0x80008009, 0x8000000a, 0x8000808b, 0x8b,       0x8089,     0x8003,
                             0x8002, 0x80,   0x800a,     0x8000000a, 0x80008081, 0x8080,     0x80000001, 0x80008008};
    const uint32_t hi[24] = {0,          0,          0x80000000, 0x80000000, 0,          0,
                             0x80000000, 0x80000000, 0,          0,          0,          0,
                             0,          0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000,
                             0,          0x80000000, 0x80000000, 0x80000000, 0,          0x80000000};
    const uint8_t rc[24] = {1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 2, 14, 27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20, 44};
    const uint8_t pi[24] = {10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4, 15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1};
    for (int rd = 0; rd < 24; ++rd) {
        Lane c[5], d[5];
        for (int x = 0; x < 5; ++x)
            c[x] = lx(lx(lx(lx(a[x], a[x + 5]), a[x + 10]), a[x + 15]), a[x + 20]);
        for (int x = 0; x < 5; ++x)
            d[x] = lx(c[(x + 4) % 5], rot(c[(x + 1) % 5], 1));
        for (int i = 0; i < 25; ++i)
            a[i] = lx(a[i], d[i % 5]);
        Lane carried = a[1];
        for (int i = 0; i < 24; ++i) {
            Lane next = a[pi[i]];
            a[pi[i]] = rot(carried, rc[i]);
            carried = next;
        }
        for (int y = 0; y < 25; y += 5) {
            Lane row[5];
            for (int x = 0; x < 5; ++x)
                row[x] = a[y + x];
            for (int x = 0; x < 5; ++x)
                a[y + x] = {
                    row[x].lo ^ ((~row[(x + 1) % 5].lo) & row[(x + 2) % 5].lo),
                    row[x].hi ^ ((~row[(x + 1) % 5].hi) & row[(x + 2) % 5].hi)};
        }
        a[0].lo ^= lo[rd];
        a[0].hi ^= hi[rd];
    }
}
struct ScalarPermutation {
    MLKEM_DEVICE_FN void permute(Lane a[25]) { permutation(a); }
    MLKEM_DEVICE_FN bool packedSampling() const { return true; }
    MLKEM_DEVICE_FN bool tryHash(MLKEM_DEVICE_PTR uint8_t*, int, const MLKEM_DEVICE_PTR uint8_t*, int, int, int)
    {
        return false;
    }
    MLKEM_DEVICE_FN bool tryHash2(
        MLKEM_DEVICE_PTR uint8_t*, int, const MLKEM_DEVICE_PTR uint8_t*, int, const MLKEM_DEVICE_PTR uint8_t*, int, int,
        int)
    {
        return false;
    }
    MLKEM_DEVICE_FN bool tryNoise(MLKEM_DEVICE_PTR int32_t*, const MLKEM_DEVICE_PTR uint8_t*, int, int)
    {
        return false;
    }
    MLKEM_DEVICE_FN bool trySample(MLKEM_DEVICE_PTR int32_t*, const MLKEM_DEVICE_PTR uint8_t*, int, int)
    {
        return false;
    }
};
template <class Operators = ScalarPermutation>
struct Sponge {
    Operators ops;
    MLKEM_DEVICE_FN explicit Sponge(Operators op = Operators()) : ops(op) {}
    Lane state[25];
    int rate, pos;
    MLKEM_DEVICE_FN void init(int r)
    {
        rate = r;
        pos = 0;
        for (int i = 0; i < 25; ++i)
            state[i] = {0, 0};
    }
    MLKEM_DEVICE_FN void put(uint8_t b)
    {
        int word = pos / 8, shift = (pos % 4) * 8;
        if ((pos % 8) < 4)
            state[word].lo ^= uint32_t(b) << shift;
        else
            state[word].hi ^= uint32_t(b) << shift;
        if (++pos == rate) {
            ops.permute(state);
            pos = 0;
        }
    }
    MLKEM_DEVICE_FN void absorb(const MLKEM_DEVICE_PTR uint8_t* p, int n)
    {
        while (n > 0) {
            if (n >= 4 && !(pos & 3) && !(reinterpret_cast<uintptr_t>(p) & 3)) {
                const uint32_t v = *reinterpret_cast<const MLKEM_DEVICE_PTR uint32_t*>(p);
                if (pos & 4)
                    state[pos / 8].hi ^= v;
                else
                    state[pos / 8].lo ^= v;
                p += 4;
                n -= 4;
                pos += 4;
                if (pos == rate) {
                    ops.permute(state);
                    pos = 0;
                }
            } else {
                put(*p++);
                --n;
            }
        }
    }
    MLKEM_DEVICE_FN void finish(uint8_t suffix)
    {
        int word = pos / 8, shift = (pos % 4) * 8;
        if ((pos % 8) < 4)
            state[word].lo ^= uint32_t(suffix) << shift;
        else
            state[word].hi ^= uint32_t(suffix) << shift;
        state[(rate - 1) / 8].hi ^= 0x80000000U;
        ops.permute(state);
        pos = 0;
    }
    MLKEM_DEVICE_FN uint8_t get()
    {
        if (pos == rate) {
            ops.permute(state);
            pos = 0;
        }
        uint32_t v = (pos % 8) < 4 ? state[pos / 8].lo : state[pos / 8].hi;
        uint8_t b = uint8_t(v >> ((pos % 4) * 8));
        ++pos;
        return b;
    }
    MLKEM_DEVICE_FN uint32_t get24()
    {
        if (pos == rate) {
            ops.permute(state);
            pos = 0;
        }
        if (pos + 3 > rate) {
            uint32_t a = get(), b = get(), c = get();
            return a | (b << 8) | (c << 16);
        }
        const int word = pos >> 2, shift = (pos & 3) * 8;
        uint32_t v = (word & 1) ? state[word >> 1].hi : state[word >> 1].lo;
        v >>= shift;
        if (shift > 8) {
            uint32_t next = (word & 1) ? state[(word + 1) >> 1].lo : state[word >> 1].hi;
            v |= next << (32 - shift);
        }
        pos += 3;
        return v & 0xffffffU;
    }
    MLKEM_DEVICE_FN uint32_t get32()
    {
        if (pos == rate) {
            ops.permute(state);
            pos = 0;
        }
        uint32_t v = (pos & 4) ? state[pos >> 3].hi : state[pos >> 3].lo;
        pos += 4;
        return v;
    }
    MLKEM_DEVICE_FN void squeeze(MLKEM_DEVICE_PTR uint8_t* p, int n)
    {
        while (n > 0) {
            if (n >= 4 && !(pos & 3) && !(reinterpret_cast<uintptr_t>(p) & 3)) {
                if (pos == rate) {
                    ops.permute(state);
                    pos = 0;
                }
                *reinterpret_cast<MLKEM_DEVICE_PTR uint32_t*>(p) = (pos & 4) ? state[pos / 8].hi : state[pos / 8].lo;
                p += 4;
                n -= 4;
                pos += 4;
            } else {
                *p++ = get();
                --n;
            }
        }
    }
};
} // namespace pqc_mlkem_device
