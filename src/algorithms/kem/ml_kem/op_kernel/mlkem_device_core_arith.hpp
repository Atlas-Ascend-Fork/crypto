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
 * Shared FIPS 203 arithmetic, sampling, and codec used by both ML-KEM cores.
 */
#pragma once
#include "mlkem_device_core_keccak.hpp"

namespace pqc_mlkem_device {
MLKEM_DEVICE_FN int32_t mod(int32_t v)
{
    int32_t r = v % kMlKemModulus;
    return r + ((r >> 31) & kMlKemModulus);
}
MLKEM_DEVICE_FN int32_t power(int32_t a, int n)
{
    int32_t r = 1;
    for (; n; n >>= 1, a = mod(a * a))
        if (n & 1)
            r = mod(r * a);
    return r;
}
MLKEM_DEVICE_FN int br7(int n)
{
    int r = 0;
    for (int i = 0; i < 7; ++i) {
        r = (r << 1) | (n & 1);
        n >>= 1;
    }
    return r;
}
MLKEM_DEVICE_FN void ntt(MLKEM_DEVICE_PTR int32_t* a)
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
MLKEM_DEVICE_FN void intt(MLKEM_DEVICE_PTR int32_t* a)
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
MLKEM_DEVICE_FN void muladd(
    MLKEM_DEVICE_PTR int32_t* acc, const MLKEM_DEVICE_PTR int32_t* a, const MLKEM_DEVICE_PTR int32_t* b,
    const MLKEM_DEVICE_PTR int32_t* roots)
{
    for (int i = 0; i < 128; ++i) {
        int32_t root = roots[i], a0 = a[2 * i], a1 = a[2 * i + 1], b0 = b[2 * i], b1 = b[2 * i + 1];
        acc[2 * i] = mod(acc[2 * i] + mod(a0 * b0) + mod(mod(a1 * b1) * root));
        acc[2 * i + 1] = mod(acc[2 * i + 1] + mod(a0 * b1) + mod(a1 * b0));
    }
}
MLKEM_DEVICE_FN void zero(MLKEM_DEVICE_PTR int32_t* a)
{
    for (int i = 0; i < 256; ++i)
        a[i] = 0;
}
MLKEM_DEVICE_FN void copy(MLKEM_DEVICE_PTR uint8_t* out, const MLKEM_DEVICE_PTR uint8_t* in, int n)
{
    if (!((reinterpret_cast<uintptr_t>(out) | reinterpret_cast<uintptr_t>(in)) & 3)) {
        for (; n >= 4; n -= 4, out += 4, in += 4)
            *reinterpret_cast<MLKEM_DEVICE_PTR uint32_t*>(out) =
                *reinterpret_cast<const MLKEM_DEVICE_PTR uint32_t*>(in);
    }
    for (int i = 0; i < n; ++i)
        out[i] = in[i];
}
template <class Operators>
MLKEM_DEVICE_FN void hash(
    MLKEM_DEVICE_PTR uint8_t* out, int n, const MLKEM_DEVICE_PTR uint8_t* in, int len, Operators ops)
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
MLKEM_DEVICE_FN void hash2(
    MLKEM_DEVICE_PTR uint8_t* out, int n, const MLKEM_DEVICE_PTR uint8_t* a, int na, const MLKEM_DEVICE_PTR uint8_t* b,
    int nb, int rate, int suffix, Operators ops = Operators())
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
MLKEM_DEVICE_FN void sample(
    MLKEM_DEVICE_PTR int32_t* a, const MLKEM_DEVICE_PTR uint8_t* seed, int x, int y, Operators ops)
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
            if (d0 < kMlKemModulus)
                a[j++] = d0;
            if (j < 256 && d1 < kMlKemModulus)
                a[j++] = d1;
        }
        return;
    }
    int j = 0;
    while (j < 256) {
        int b0 = sp.get(), b1 = sp.get(), b2 = sp.get();
        int d0 = b0 + 256 * (b1 & 15), d1 = (b1 >> 4) + 16 * b2;
        if (d0 < kMlKemModulus)
            a[j++] = d0;
        if (j < 256 && d1 < kMlKemModulus)
            a[j++] = d1;
    }
}
template <class Operators>
MLKEM_DEVICE_FN void noise(
    MLKEM_DEVICE_PTR int32_t* a, const MLKEM_DEVICE_PTR uint8_t* seed, int nonce, int eta, Operators ops)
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
                    a[8 * i + j] = v + ((v >> 31) & kMlKemModulus);
                }
            }
        else
            for (int i = 0; i < 64; ++i) {
                const uint32_t t = sp.get24(), d = (t & 0x249249U) + ((t >> 1) & 0x249249U) + ((t >> 2) & 0x249249U);
                for (int j = 0; j < 4; ++j) {
                    const int v = int((d >> (6 * j)) & 7) - int((d >> (6 * j + 3)) & 7);
                    a[4 * i + j] = v + ((v >> 31) & kMlKemModulus);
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
MLKEM_DEVICE_FN void encode(MLKEM_DEVICE_PTR uint8_t* out, const MLKEM_DEVICE_PTR int32_t* a, int bits, bool compressed)
{
    uint32_t buf = 0;
    int have = 0, n = 0;
    for (int i = 0; i < 256; ++i) {
        uint32_t v = uint32_t(mod(a[i]));
        if (compressed)
            v = (((v << bits) + 1664) / kMlKemModulus) & ((1U << bits) - 1);
        buf |= v << have;
        have += bits;
        while (have >= 8) {
            out[n++] = uint8_t(buf);
            buf >>= 8;
            have -= 8;
        }
    }
}
MLKEM_DEVICE_FN int decode(MLKEM_DEVICE_PTR int32_t* a, const MLKEM_DEVICE_PTR uint8_t* in, int bits, bool compressed)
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
            a[i] = int32_t((v * kMlKemModulus + (1U << (bits - 1))) >> bits);
        else {
            bad |= int(v >= kMlKemModulus);
            a[i] = mod(int32_t(v));
        }
    }
    return bad;
}
} // namespace pqc_mlkem_device
