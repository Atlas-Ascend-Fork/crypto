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
 * Shared scalar operators and Engine used by both ML-KEM cores.
 * tryVectorProduct defaults to false so the scalar multiply loop stays the fallback.
 */
#pragma once
#include "mlkem_device_core_arith.hpp"

namespace pqc_mlkem_device {
struct ScalarOperators : ScalarPermutation {
    MLKEM_DEVICE_FN bool tryMatrixProduct(MLKEM_DEVICE_PTR int32_t*, const MLKEM_DEVICE_PTR int32_t*, int, bool)
    {
        return false;
    }
    MLKEM_DEVICE_FN bool tryVectorProduct(
        MLKEM_DEVICE_PTR int32_t*, const MLKEM_DEVICE_PTR int32_t*, const MLKEM_DEVICE_PTR int32_t*, int)
    {
        return false;
    }
    MLKEM_DEVICE_FN void transform(MLKEM_DEVICE_PTR int32_t* a, bool inverse)
    {
        if (inverse)
            intt(a);
        else
            ntt(a);
    }
    MLKEM_DEVICE_FN void multiply(
        MLKEM_DEVICE_PTR int32_t* acc, const MLKEM_DEVICE_PTR int32_t* a, const MLKEM_DEVICE_PTR int32_t* b,
        const MLKEM_DEVICE_PTR int32_t* roots)
    {
        muladd(acc, a, b, roots);
    }
    MLKEM_DEVICE_FN bool needsScalarBaseRoots() const { return true; }
    MLKEM_DEVICE_FN void pack(
        MLKEM_DEVICE_PTR uint8_t* out, const MLKEM_DEVICE_PTR int32_t* a, int bits, bool compressed)
    {
        encode(out, a, bits, compressed);
    }
    MLKEM_DEVICE_FN int unpack(
        MLKEM_DEVICE_PTR int32_t* a, const MLKEM_DEVICE_PTR uint8_t* in, int bits, bool compressed)
    {
        return decode(a, in, bits, compressed);
    }
    MLKEM_DEVICE_FN void copyBytes(MLKEM_DEVICE_PTR uint8_t* out, const MLKEM_DEVICE_PTR uint8_t* in, int n)
    {
        copy(out, in, n);
    }
    MLKEM_DEVICE_FN uint32_t different(const MLKEM_DEVICE_PTR uint8_t* a, const MLKEM_DEVICE_PTR uint8_t* b, int n)
    {
        uint32_t d = 0;
        for (int i = 0; i < n; ++i)
            d |= a[i] ^ b[i];
        return d;
    }
    MLKEM_DEVICE_FN void clearPoly(MLKEM_DEVICE_PTR int32_t* a) { zero(a); }
    MLKEM_DEVICE_FN void addPoly(MLKEM_DEVICE_PTR int32_t* a, const MLKEM_DEVICE_PTR int32_t* b, bool subtract = false)
    {
        for (int n = 0; n < 256; ++n)
            a[n] = mod(a[n] + (subtract ? -b[n] : b[n]));
    }
    MLKEM_DEVICE_FN void addMessage(
        MLKEM_DEVICE_PTR int32_t* a, const MLKEM_DEVICE_PTR int32_t* b, const MLKEM_DEVICE_PTR uint8_t* m)
    {
        for (int n = 0; n < 256; ++n)
            a[n] = mod(a[n] + b[n] + 1665 * ((m[n / 8] >> (n % 8)) & 1));
    }
};
template <class Operators = ScalarOperators>
class Engine {
    Operators ops;
    MLKEM_DEVICE_PTR Workspace* w;
    int k, eta, du, dv, pkbytes, ctbytes;

public:
    MLKEM_DEVICE_FN Engine(MLKEM_DEVICE_PTR Workspace* work, int level, Operators op = Operators()) : ops(op), w(work)
    {
        const int32_t roots[128] = {
            17,   3312, 2761, 568,  583,  2746, 2649, 680,  1637, 1692, 723,  2606, 2288, 1041, 1100, 2229,
            1409, 1920, 2662, 667,  3281, 48,   233,  3096, 756,  2573, 2156, 1173, 3015, 314,  3050, 279,
            1703, 1626, 1651, 1678, 2789, 540,  1789, 1540, 1847, 1482, 952,  2377, 1461, 1868, 2687, 642,
            939,  2390, 2308, 1021, 2437, 892,  2388, 941,  733,  2596, 2337, 992,  268,  3061, 641,  2688,
            1584, 1745, 2298, 1031, 2037, 1292, 3220, 109,  375,  2954, 2549, 780,  2090, 1239, 1645, 1684,
            1063, 2266, 319,  3010, 2773, 556,  757,  2572, 2099, 1230, 561,  2768, 2466, 863,  2594, 735,
            2804, 525,  1092, 2237, 403,  2926, 1026, 2303, 1143, 2186, 2150, 1179, 2775, 554,  886,  2443,
            1722, 1607, 1212, 2117, 1874, 1455, 1029, 2300, 2110, 1219, 2935, 394,  885,  2444, 2154, 1175};
        if (ops.needsScalarBaseRoots())
            for (int i = 0; i < 128; ++i)
                w->base_roots[i] = roots[i];
        k = level == 512 ? 2 : level == 768 ? 3 : 4;
        eta = k == 2 ? 3 : 2;
        du = k == 4 ? 11 : 10;
        dv = k == 4 ? 5 : 4;
        pkbytes = 384 * k + 32;
        ctbytes = 32 * (du * k + dv);
    }
    MLKEM_DEVICE_FN void pke_encrypt(
        MLKEM_DEVICE_PTR uint8_t* ct, const MLKEM_DEVICE_PTR uint8_t* pk, const MLKEM_DEVICE_PTR uint8_t* m,
        const MLKEM_DEVICE_PTR uint8_t* seed)
    {
        for (int j = 0; j < k; ++j) {
            noise(w->r[j], seed, j, eta, ops);
            ops.transform(w->r[j], false);
            ops.unpack(w->t[j], pk + 384 * j, 12, false);
        }
        for (int i = 0; i < k; ++i) {
            ops.clearPoly(w->acc);
            if (!ops.tryMatrixProduct(w->acc, w->r[0], i, false))
                for (int j = 0; j < k; ++j) {
                    sample(w->a, pk + 384 * k, i, j, ops);
                    ops.multiply(w->acc, w->a, w->r[j], w->base_roots);
                }
            ops.transform(w->acc, true);
            noise(w->b, seed, k + i, 2, ops);
            ops.addPoly(w->acc, w->b);
            ops.pack(ct + 32 * du * i, w->acc, du, true);
        }
        ops.clearPoly(w->acc);
        if (!ops.tryVectorProduct(w->acc, w->t[0], w->r[0], k))
            for (int j = 0; j < k; ++j)
                ops.multiply(w->acc, w->t[j], w->r[j], w->base_roots);
        ops.transform(w->acc, true);
        noise(w->b, seed, 2 * k, 2, ops);
        ops.addMessage(w->acc, w->b, m);
        ops.pack(ct + 32 * du * k, w->acc, dv, true);
    }
    MLKEM_DEVICE_FN void pke_decrypt(
        MLKEM_DEVICE_PTR uint8_t* m, const MLKEM_DEVICE_PTR uint8_t* ct, const MLKEM_DEVICE_PTR uint8_t* sk)
    {
        ops.clearPoly(w->acc);
        for (int j = 0; j < k; ++j) {
            ops.unpack(w->a, ct + 32 * du * j, du, true);
            ops.transform(w->a, false);
            ops.unpack(w->b, sk + 384 * j, 12, false);
            ops.multiply(w->acc, w->a, w->b, w->base_roots);
        }
        ops.transform(w->acc, true);
        ops.unpack(w->a, ct + 32 * du * k, dv, true);
        ops.addPoly(w->a, w->acc, true);
        ops.pack(m, w->a, 1, true);
    }
    MLKEM_DEVICE_FN int keygen(
        MLKEM_DEVICE_PTR uint8_t* pk, MLKEM_DEVICE_PTR uint8_t* sk, const MLKEM_DEVICE_PTR uint8_t* coins)
    {
        w->temp[0] = uint8_t(k);
        hash2(w->rho, 64, coins, 32, w->temp, 1, 72, 6, ops);
        for (int j = 0; j < k; ++j) {
            noise(w->s[j], w->sigma, j, eta, ops);
            ops.transform(w->s[j], false);
            ops.pack(sk + 384 * j, w->s[j], 12, false);
        }
        for (int i = 0; i < k; ++i) {
            ops.clearPoly(w->acc);
            if (!ops.tryMatrixProduct(w->acc, w->s[0], i, true))
                for (int j = 0; j < k; ++j) {
                    sample(w->a, w->rho, j, i, ops);
                    ops.multiply(w->acc, w->a, w->s[j], w->base_roots);
                }
            noise(w->b, w->sigma, k + i, eta, ops);
            ops.transform(w->b, false);
            ops.addPoly(w->acc, w->b);
            ops.pack(pk + 384 * i, w->acc, 12, false);
        }
        ops.copyBytes(pk + 384 * k, w->rho, 32);
        ops.copyBytes(sk + 384 * k, pk, pkbytes);
        hash(sk + 384 * k + pkbytes, 32, pk, pkbytes, ops);
        ops.copyBytes(sk + 384 * k + pkbytes + 32, coins + 32, 32);
        return 0;
    }
    MLKEM_DEVICE_FN int encaps(
        MLKEM_DEVICE_PTR uint8_t* ct, MLKEM_DEVICE_PTR uint8_t* ss, const MLKEM_DEVICE_PTR uint8_t* pk,
        const MLKEM_DEVICE_PTR uint8_t* coins)
    {
        int bad = 0;
        for (int j = 0; j < k; ++j)
            bad |= ops.unpack(w->a, pk + 384 * j, 12, false);
        if (bad)
            return 1;
        hash(w->hash, 32, pk, pkbytes, ops);
        hash2(w->kr, 64, coins, 32, w->hash, 32, 72, 6, ops);
        pke_encrypt(ct, pk, coins, w->kr + 32);
        ops.copyBytes(ss, w->kr, 32);
        return 0;
    }
    MLKEM_DEVICE_FN int decaps(
        MLKEM_DEVICE_PTR uint8_t* ss, const MLKEM_DEVICE_PTR uint8_t* ct, const MLKEM_DEVICE_PTR uint8_t* sk)
    {
        const MLKEM_DEVICE_PTR uint8_t* pk = sk + 384 * k;
        hash(w->hash, 32, pk, pkbytes, ops);
        uint32_t bad = ops.different(w->hash, sk + 384 * k + pkbytes, 32);
        if (bad)
            return 2;
        pke_decrypt(w->message, ct, sk);
        hash2(w->kr, 64, w->message, 32, w->hash, 32, 72, 6, ops);
        pke_encrypt(w->temp, pk, w->message, w->kr + 32);
        hash2(w->fallback, 32, sk + 384 * k + pkbytes + 32, 32, ct, ctbytes, 136, 31, ops);
        uint32_t diff = ops.different(ct, w->temp, ctbytes);
        uint32_t nonzero = (diff | (0U - diff)) >> 31, mask = 0U - nonzero;
        for (int j = 0; j < 32; ++j)
            ss[j] = uint8_t((w->kr[j] & ~mask) | (w->fallback[j] & mask));
        return 0; // Invalid ciphertexts return an implicit-rejection secret.
    }
};
} // namespace pqc_mlkem_device
