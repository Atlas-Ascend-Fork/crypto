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
// FIPS 203 complete flow, shared by the AscendC kernel and differential tests.
// All large buffers live in caller-owned UB (ordinary RAM in host tests).
#include <stdint.h>
#ifndef PQC_MLKEM_FN
#define PQC_MLKEM_FN inline
#define PQC_MLKEM_MEM
#endif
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
PQC_MLKEM_FN Lane lx(Lane a, Lane b) { return {a.lo ^ b.lo, a.hi ^ b.hi}; }
PQC_MLKEM_FN Lane rot(Lane a, uint32_t n)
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
PQC_MLKEM_FN void permutation(Lane a[25])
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
    PQC_MLKEM_FN void permute(Lane a[25]) { permutation(a); }
    PQC_MLKEM_FN bool packedSampling() const { return true; }
    PQC_MLKEM_FN bool tryHash(PQC_MLKEM_MEM uint8_t*, int, const PQC_MLKEM_MEM uint8_t*, int, int, int)
    {
        return false;
    }
    PQC_MLKEM_FN bool tryHash2(
        PQC_MLKEM_MEM uint8_t*, int, const PQC_MLKEM_MEM uint8_t*, int, const PQC_MLKEM_MEM uint8_t*, int, int, int)
    {
        return false;
    }
    PQC_MLKEM_FN bool tryNoise(PQC_MLKEM_MEM int32_t*, const PQC_MLKEM_MEM uint8_t*, int, int) { return false; }
    PQC_MLKEM_FN bool trySample(PQC_MLKEM_MEM int32_t*, const PQC_MLKEM_MEM uint8_t*, int, int) { return false; }
};
template <class Operators = ScalarPermutation>
struct Sponge {
    Operators ops;
    PQC_MLKEM_FN explicit Sponge(Operators op = Operators()) : ops(op) {}
    Lane state[25];
    int rate, pos;
    PQC_MLKEM_FN void init(int r)
    {
        rate = r;
        pos = 0;
        for (int i = 0; i < 25; ++i)
            state[i] = {0, 0};
    }
    PQC_MLKEM_FN void put(uint8_t b)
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
    PQC_MLKEM_FN void absorb(const PQC_MLKEM_MEM uint8_t* p, int n)
    {
        while (n > 0) {
            if (n >= 4 && !(pos & 3) && !(reinterpret_cast<uintptr_t>(p) & 3)) {
                const uint32_t v = *reinterpret_cast<const PQC_MLKEM_MEM uint32_t*>(p);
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
    PQC_MLKEM_FN void finish(uint8_t suffix)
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
    PQC_MLKEM_FN uint8_t get()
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
    PQC_MLKEM_FN uint32_t get24()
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
    PQC_MLKEM_FN uint32_t get32()
    {
        if (pos == rate) {
            ops.permute(state);
            pos = 0;
        }
        uint32_t v = (pos & 4) ? state[pos >> 3].hi : state[pos >> 3].lo;
        pos += 4;
        return v;
    }
    PQC_MLKEM_FN void squeeze(PQC_MLKEM_MEM uint8_t* p, int n)
    {
        while (n > 0) {
            if (n >= 4 && !(pos & 3) && !(reinterpret_cast<uintptr_t>(p) & 3)) {
                if (pos == rate) {
                    ops.permute(state);
                    pos = 0;
                }
                *reinterpret_cast<PQC_MLKEM_MEM uint32_t*>(p) = (pos & 4) ? state[pos / 8].hi : state[pos / 8].lo;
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
PQC_MLKEM_FN int32_t mod(int32_t v)
{
    int32_t r = v % 3329;
    return r + ((r >> 31) & 3329);
}
PQC_MLKEM_FN int32_t power(int32_t a, int n)
{
    int32_t r = 1;
    for (; n; n >>= 1, a = mod(a * a))
        if (n & 1)
            r = mod(r * a);
    return r;
}
PQC_MLKEM_FN int br7(int n)
{
    int r = 0;
    for (int i = 0; i < 7; ++i) {
        r = (r << 1) | (n & 1);
        n >>= 1;
    }
    return r;
}
PQC_MLKEM_FN void ntt(PQC_MLKEM_MEM int32_t* a)
{
    int z = 1;
    for (int len = 128; len >= 2; len >>= 1)
        for (int start = 0; start < 256; start += 2 * len) {
            int32_t root = power(17, br7(z++));
            for (int j = start; j < start + len; ++j) {
                int32_t t = mod(root * a[j + len]), u = a[j];
                a[j] = mod(u + t);
                a[j + len] = mod(u - t);
            }
        }
}
PQC_MLKEM_FN void intt(PQC_MLKEM_MEM int32_t* a)
{
    int z = 127;
    for (int len = 2; len <= 128; len <<= 1)
        for (int start = 0; start < 256; start += 2 * len) {
            int32_t root = power(17, br7(z--));
            for (int j = start; j < start + len; ++j) {
                int32_t u = a[j], v = a[j + len];
                a[j] = mod(u + v);
                a[j + len] = mod(root * (v - u));
            }
        }
    for (int j = 0; j < 256; ++j)
        a[j] = mod(a[j] * 3303); // inverse of 128
}
PQC_MLKEM_FN void muladd(
    PQC_MLKEM_MEM int32_t* acc, const PQC_MLKEM_MEM int32_t* a, const PQC_MLKEM_MEM int32_t* b,
    const PQC_MLKEM_MEM int32_t* roots)
{
    for (int i = 0; i < 128; ++i) {
        int32_t root = roots[i], a0 = a[2 * i], a1 = a[2 * i + 1], b0 = b[2 * i], b1 = b[2 * i + 1];
        acc[2 * i] = mod(acc[2 * i] + mod(a0 * b0) + mod(mod(a1 * b1) * root));
        acc[2 * i + 1] = mod(acc[2 * i + 1] + mod(a0 * b1) + mod(a1 * b0));
    }
}
PQC_MLKEM_FN void zero(PQC_MLKEM_MEM int32_t* a)
{
    for (int i = 0; i < 256; ++i)
        a[i] = 0;
}
PQC_MLKEM_FN void copy(PQC_MLKEM_MEM uint8_t* out, const PQC_MLKEM_MEM uint8_t* in, int n)
{
    if (!((reinterpret_cast<uintptr_t>(out) | reinterpret_cast<uintptr_t>(in)) & 3)) {
        for (; n >= 4; n -= 4, out += 4, in += 4)
            *reinterpret_cast<PQC_MLKEM_MEM uint32_t*>(out) = *reinterpret_cast<const PQC_MLKEM_MEM uint32_t*>(in);
    }
    for (int i = 0; i < n; ++i)
        out[i] = in[i];
}
template <class Operators>
PQC_MLKEM_FN void hash(PQC_MLKEM_MEM uint8_t* out, int n, const PQC_MLKEM_MEM uint8_t* in, int len, Operators ops)
{
    if (ops.tryHash(out, n, in, len, n == 64 ? 72 : 136, 6))
        return;
    Sponge<Operators> sp(ops);
    sp.init(n == 64 ? 72 : 136);
    sp.absorb(in, len);
    sp.finish(6);
    sp.squeeze(out, n);
}
template <class Operators = ScalarPermutation>
PQC_MLKEM_FN void hash2(
    PQC_MLKEM_MEM uint8_t* out, int n, const PQC_MLKEM_MEM uint8_t* a, int na, const PQC_MLKEM_MEM uint8_t* b, int nb,
    int rate, int suffix, Operators ops = Operators())
{
    if (ops.tryHash2(out, n, a, na, b, nb, rate, suffix))
        return;
    Sponge<Operators> sp(ops);
    sp.init(rate);
    sp.absorb(a, na);
    sp.absorb(b, nb);
    sp.finish(uint8_t(suffix));
    sp.squeeze(out, n);
}
template <class Operators>
PQC_MLKEM_FN void sample(PQC_MLKEM_MEM int32_t* a, const PQC_MLKEM_MEM uint8_t* seed, int x, int y, Operators ops)
{
    if (ops.trySample(a, seed, x, y))
        return;
    Sponge<Operators> sp(ops);
    sp.init(168);
    sp.absorb(seed, 32);
    sp.put(uint8_t(x));
    sp.put(uint8_t(y));
    sp.finish(31);
    if (ops.packedSampling()) {
        int j = 0;
        while (j < 256) {
            const uint32_t v = sp.get24();
            const int d0 = v & 4095, d1 = v >> 12;
            if (d0 < 3329)
                a[j++] = d0;
            if (j < 256 && d1 < 3329)
                a[j++] = d1;
        }
        return;
    }
    int j = 0;
    while (j < 256) {
        int b0 = sp.get(), b1 = sp.get(), b2 = sp.get();
        int d0 = b0 + 256 * (b1 & 15), d1 = (b1 >> 4) + 16 * b2;
        if (d0 < 3329)
            a[j++] = d0;
        if (j < 256 && d1 < 3329)
            a[j++] = d1;
    }
}
template <class Operators>
PQC_MLKEM_FN void noise(PQC_MLKEM_MEM int32_t* a, const PQC_MLKEM_MEM uint8_t* seed, int nonce, int eta, Operators ops)
{
    if (ops.tryNoise(a, seed, nonce, eta))
        return;
    Sponge<Operators> sp(ops);
    sp.init(136);
    sp.absorb(seed, 32);
    sp.put(uint8_t(nonce));
    sp.finish(31);
    if (ops.packedSampling()) {
        if (eta == 2)
            for (int i = 0; i < 32; ++i) {
                const uint32_t t = sp.get32(), d = (t & 0x55555555U) + ((t >> 1) & 0x55555555U);
                for (int j = 0; j < 8; ++j) {
                    const int v = int((d >> (4 * j)) & 3) - int((d >> (4 * j + 2)) & 3);
                    a[8 * i + j] = v + ((v >> 31) & 3329);
                }
            }
        else
            for (int i = 0; i < 64; ++i) {
                const uint32_t t = sp.get24(), d = (t & 0x249249U) + ((t >> 1) & 0x249249U) + ((t >> 2) & 0x249249U);
                for (int j = 0; j < 4; ++j) {
                    const int v = int((d >> (6 * j)) & 7) - int((d >> (6 * j + 3)) & 7);
                    a[4 * i + j] = v + ((v >> 31) & 3329);
                }
            }
        return;
    }
    uint32_t buf = 0;
    int available = 0;
    for (int i = 0; i < 256; ++i) {
        while (available < 2 * eta) {
            buf |= uint32_t(sp.get()) << available;
            available += 8;
        }
        int v = 0;
        for (int j = 0; j < eta; ++j)
            v += int((buf >> j) & 1) - int((buf >> (eta + j)) & 1);
        a[i] = mod(v);
        buf >>= 2 * eta;
        available -= 2 * eta;
    }
}
PQC_MLKEM_FN void encode(PQC_MLKEM_MEM uint8_t* out, const PQC_MLKEM_MEM int32_t* a, int bits, bool compressed)
{
    uint32_t buf = 0;
    int have = 0, n = 0;
    for (int i = 0; i < 256; ++i) {
        uint32_t v = uint32_t(mod(a[i]));
        if (compressed)
            v = (((v << bits) + 1664) / 3329) & ((1U << bits) - 1);
        buf |= v << have;
        have += bits;
        while (have >= 8) {
            out[n++] = uint8_t(buf);
            buf >>= 8;
            have -= 8;
        }
    }
}
PQC_MLKEM_FN int decode(PQC_MLKEM_MEM int32_t* a, const PQC_MLKEM_MEM uint8_t* in, int bits, bool compressed)
{
    uint32_t buf = 0;
    int have = 0, n = 0, bad = 0;
    for (int i = 0; i < 256; ++i) {
        while (have < bits) {
            buf |= uint32_t(in[n++]) << have;
            have += 8;
        }
        uint32_t v = buf & ((1U << bits) - 1);
        buf >>= bits;
        have -= bits;
        if (compressed)
            a[i] = int32_t((v * 3329 + (1U << (bits - 1))) >> bits);
        else {
            bad |= int(v >= 3329);
            a[i] = mod(int32_t(v));
        }
    }
    return bad;
}
} // namespace pqc_mlkem_device
