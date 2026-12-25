/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_MLDSA_HOST_REF_SIGN_HPP
#define CANN_CRYPTO_MLDSA_HOST_REF_SIGN_HPP

#include "mldsa_host_ref_poly.hpp"

#include <array>
#include <cstdint>
#include <vector>

/* Host FIPS 204 Sign 参考。拒绝采样循环拆成独立步骤，保持原判定顺序。 */
namespace mldsa_host_ref {
inline void SampleInBall(std::array<int32_t, kN>& c, const uint8_t* ctilde, int ctildeBytes, int tau)
{
    uint8_t stream[136 * 8];
    Shake(stream, sizeof(stream), ctilde, static_cast<size_t>(ctildeBytes), 136);
    c.fill(0);
    uint64_t signs = 0;
    for (int i = 0; i < 8; ++i) {
        signs |= uint64_t(stream[i]) << (8 * i);
    }
    size_t pos = 8;
    for (int i = kN - tau; i < kN; ++i) {
        uint8_t j = stream[pos++];
        while (j > i) {
            j = stream[pos++];
        }
        c[static_cast<size_t>(i)] = c[j];
        c[j] = (signs & 1) ? -1 : 1;
        signs >>= 1;
    }
}

inline void Decompose(int32_t r, int32_t gamma2, int32_t* r1, int32_t* r0)
{
    r = ModQ(r);
    *r0 = r % (2 * gamma2);
    if (*r0 > gamma2) {
        *r0 -= 2 * gamma2;
    }
    if (r - *r0 == kQ - 1) {
        *r1 = 0;
        *r0 -= 1;
        return;
    }
    *r1 = (r - *r0) / (2 * gamma2);
}

inline int32_t UseHint(int32_t h, int32_t r, int32_t gamma2)
{
    int32_t r1 = 0;
    int32_t r0 = 0;
    Decompose(r, gamma2, &r1, &r0);
    if (h == 0) {
        return r1;
    }
    const int32_t m = (kQ - 1) / (2 * gamma2);
    if (r0 > 0) {
        return (r1 + 1) % m;
    }
    return (r1 - 1 + m) % m;
}

inline void ExpandMask(std::array<int32_t, kN>& y, const uint8_t rhoPrime[64], uint16_t nonce, int gamma1)
{
    uint8_t seed[66];
    CopyBytes(seed, rhoPrime, 64);
    seed[64] = static_cast<uint8_t>(nonce);
    seed[65] = static_cast<uint8_t>(nonce >> 8);
    const int bits = gamma1 == (1 << 17) ? 18 : 20;
    uint8_t stream[640];
    Shake(stream, static_cast<size_t>(bits) * 32, seed, sizeof(seed), 136);
    for (int i = 0; i < kN; ++i) {
        y[static_cast<size_t>(i)] = gamma1 - UnpackBits(stream, i, bits);
    }
}

inline int32_t CenteredQ(int32_t x) { return x > kQ / 2 ? x - kQ : x; }

inline int32_t Abs32(int32_t x) { return x < 0 ? -x : x; }

inline void SignUnpackSecret(
    int k, int l, int eta, const uint8_t* sk, std::vector<std::array<int32_t, kN>>& s1,
    std::vector<std::array<int32_t, kN>>& s2, std::vector<std::array<int32_t, kN>>& t0)
{
    const int etaBits = eta == 2 ? 3 : 4;
    const int t0Offset = 128 + (l + k) * etaBits * 32;
    for (int i = 0; i < l; ++i) {
        for (int c = 0; c < kN; ++c) {
            s1[static_cast<size_t>(i)][static_cast<size_t>(c)] =
                eta - UnpackBits(sk + 128 + i * etaBits * 32, c, etaBits);
        }
        Ntt(s1[static_cast<size_t>(i)], false);
    }
    for (int i = 0; i < k; ++i) {
        for (int c = 0; c < kN; ++c) {
            s2[static_cast<size_t>(i)][static_cast<size_t>(c)] =
                eta - UnpackBits(sk + 128 + (l + i) * etaBits * 32, c, etaBits);
            t0[static_cast<size_t>(i)][static_cast<size_t>(c)] = 4096 - UnpackBits(sk + t0Offset + i * 416, c, 13);
        }
        Ntt(s2[static_cast<size_t>(i)], false);
        Ntt(t0[static_cast<size_t>(i)], false);
    }
}

inline void SignHashMu(const uint8_t* tr, const uint8_t* msg, uint32_t msgBytes, uint8_t mu[64])
{
    std::vector<uint8_t> muIn(64 + 2 + msgBytes);
    CopyBytes(muIn.data(), tr, 64);
    muIn[64] = 0;
    muIn[65] = 0;
    CopyBytes(muIn.data() + 66, msg, msgBytes);
    Shake(mu, 64, muIn.data(), muIn.size(), 136);
}

inline void SignHashRhoPrime(const uint8_t* key, const uint8_t rnd[32], const uint8_t mu[64], uint8_t rhoPrime[64])
{
    uint8_t seed[128];
    CopyBytes(seed, key, 32);
    CopyBytes(seed + 32, rnd, 32);
    CopyBytes(seed + 64, mu, 64);
    Shake(rhoPrime, 64, seed, sizeof(seed), 136);
}

inline void SignExpandY(
    int l, int gamma1, uint16_t kappa, const uint8_t rhoPrime[64], std::vector<std::array<int32_t, kN>>& y,
    std::vector<std::array<int32_t, kN>>& yhat)
{
    for (int i = 0; i < l; ++i) {
        ExpandMask(y[static_cast<size_t>(i)], rhoPrime, static_cast<uint16_t>(kappa * l + i), gamma1);
        yhat[static_cast<size_t>(i)] = y[static_cast<size_t>(i)];
        Ntt(yhat[static_cast<size_t>(i)], false);
    }
}

inline void SignRowW(
    int row, int l, int gamma2, int w1Bits, const uint8_t* rho, const std::vector<std::array<int32_t, kN>>& yhat,
    std::vector<std::array<int32_t, kN>>& w, std::vector<int32_t>& w1, std::vector<uint8_t>& w1Packed)
{
    std::array<int32_t, kN> acc{};
    for (int col = 0; col < l; ++col) {
        std::array<int32_t, kN> a{};
        SampleUniform(a, rho, static_cast<uint8_t>(row), static_cast<uint8_t>(col));
        for (int i = 0; i < kN; ++i) {
            acc[static_cast<size_t>(i)] = ModQ(
                acc[static_cast<size_t>(i)] +
                int64_t(a[static_cast<size_t>(i)]) * yhat[static_cast<size_t>(col)][static_cast<size_t>(i)]);
        }
    }
    Ntt(acc, true);
    w[static_cast<size_t>(row)] = acc;
    int32_t packed[kN];
    for (int c = 0; c < kN; ++c) {
        int32_t r1 = 0;
        int32_t r0 = 0;
        Decompose(acc[static_cast<size_t>(c)], gamma2, &r1, &r0);
        packed[c] = r1;
        w1[static_cast<size_t>(row * kN + c)] = r1;
    }
    PackBits(w1Packed.data() + static_cast<size_t>(row) * static_cast<size_t>(w1Bits) * 32, packed, w1Bits, 0);
}

inline void SignComputeW(
    int k, int l, int gamma2, int w1Bits, const uint8_t* rho, const std::vector<std::array<int32_t, kN>>& yhat,
    std::vector<std::array<int32_t, kN>>& w, std::vector<int32_t>& w1, std::vector<uint8_t>& w1Packed)
{
    for (int row = 0; row < k; ++row) {
        SignRowW(row, l, gamma2, w1Bits, rho, yhat, w, w1, w1Packed);
    }
}

inline void SignChallenge(
    const uint8_t mu[64], const std::vector<uint8_t>& w1Packed, int ctildeBytes, int tau, uint8_t ctilde[64],
    std::array<int32_t, kN>& challenge)
{
    std::vector<uint8_t> chalIn(64 + w1Packed.size());
    CopyBytes(chalIn.data(), mu, 64);
    CopyBytes(chalIn.data() + 64, w1Packed.data(), w1Packed.size());
    Shake(ctilde, static_cast<size_t>(ctildeBytes), chalIn.data(), chalIn.size(), 136);
    SampleInBall(challenge, ctilde, ctildeBytes, tau);
    Ntt(challenge, false);
}

inline bool SignCheckZ(
    int l, int gamma1, int beta, const std::array<int32_t, kN>& challenge,
    const std::vector<std::array<int32_t, kN>>& y, const std::vector<std::array<int32_t, kN>>& s1,
    std::vector<std::array<int32_t, kN>>& z)
{
    for (int i = 0; i < l; ++i) {
        std::array<int32_t, kN> cs{};
        for (int c = 0; c < kN; ++c) {
            cs[static_cast<size_t>(c)] =
                ModQ(int64_t(challenge[static_cast<size_t>(c)]) * s1[static_cast<size_t>(i)][static_cast<size_t>(c)]);
        }
        Ntt(cs, true);
        for (int c = 0; c < kN; ++c) {
            const int32_t zi =
                y[static_cast<size_t>(i)][static_cast<size_t>(c)] + CenteredQ(cs[static_cast<size_t>(c)]);
            z[static_cast<size_t>(i)][static_cast<size_t>(c)] = zi;
            if (Abs32(zi) >= gamma1 - beta) {
                return false;
            }
        }
    }
    return true;
}

inline bool SignHintCoeff(
    int32_t wcs2, int32_t ct, int32_t w1c, int gamma2, int beta, int omega, int* hintCount, std::vector<uint8_t>& hint,
    int c)
{
    int32_t r0 = 0;
    int32_t r1 = 0;
    Decompose(wcs2, gamma2, &r1, &r0);
    if (Abs32(r0) >= gamma2 - beta || Abs32(ct) >= gamma2 || r1 != w1c) {
        if (Abs32(ct) >= gamma2) {
            return false;
        }
    }
    const int32_t wh = ModQ(wcs2 + ct);
    int32_t h1 = 0;
    int32_t h0 = 0;
    Decompose(wh, gamma2, &h1, &h0);
    if (h1 == r1) {
        return true;
    }
    if (*hintCount >= omega) {
        return false;
    }
    hint[static_cast<size_t>((*hintCount)++)] = static_cast<uint8_t>(c);
    return true;
}

inline bool SignRowHints(
    int row, int gamma2, int beta, int omega, const std::array<int32_t, kN>& challenge,
    const std::vector<std::array<int32_t, kN>>& s2, const std::vector<std::array<int32_t, kN>>& t0,
    const std::vector<std::array<int32_t, kN>>& w, const std::vector<int32_t>& w1, int* hintCount,
    std::vector<uint8_t>& hint)
{
    std::array<int32_t, kN> cs2{};
    std::array<int32_t, kN> ct0{};
    for (int c = 0; c < kN; ++c) {
        cs2[static_cast<size_t>(c)] =
            ModQ(int64_t(challenge[static_cast<size_t>(c)]) * s2[static_cast<size_t>(row)][static_cast<size_t>(c)]);
        ct0[static_cast<size_t>(c)] =
            ModQ(int64_t(challenge[static_cast<size_t>(c)]) * t0[static_cast<size_t>(row)][static_cast<size_t>(c)]);
    }
    Ntt(cs2, true);
    Ntt(ct0, true);
    for (int c = 0; c < kN; ++c) {
        const int32_t wcs2 =
            ModQ(w[static_cast<size_t>(row)][static_cast<size_t>(c)] - CenteredQ(cs2[static_cast<size_t>(c)]));
        const int32_t ct = CenteredQ(ct0[static_cast<size_t>(c)]);
        if (!SignHintCoeff(wcs2, ct, w1[static_cast<size_t>(row * kN + c)], gamma2, beta, omega, hintCount, hint, c)) {
            return false;
        }
    }
    hint[static_cast<size_t>(omega + row)] = static_cast<uint8_t>(*hintCount);
    return true;
}

inline bool SignMakeHints(
    int k, int gamma2, int beta, int omega, const std::array<int32_t, kN>& challenge,
    const std::vector<std::array<int32_t, kN>>& s2, const std::vector<std::array<int32_t, kN>>& t0,
    const std::vector<std::array<int32_t, kN>>& w, const std::vector<int32_t>& w1, std::vector<uint8_t>& hint)
{
    int hintCount = 0;
    for (int row = 0; row < k; ++row) {
        if (!SignRowHints(row, gamma2, beta, omega, challenge, s2, t0, w, w1, &hintCount, hint)) {
            return false;
        }
    }
    return true;
}

inline void SignPack(
    int l, int gamma1, int ctildeBytes, int zBits, const uint8_t ctilde[64],
    const std::vector<std::array<int32_t, kN>>& z, const std::vector<uint8_t>& hint, uint8_t* sig)
{
    CopyBytes(sig, ctilde, static_cast<size_t>(ctildeBytes));
    for (int i = 0; i < l; ++i) {
        int32_t packed[kN];
        for (int c = 0; c < kN; ++c) {
            packed[c] = gamma1 - z[static_cast<size_t>(i)][static_cast<size_t>(c)];
        }
        PackBits(sig + ctildeBytes + i * zBits * 32, packed, zBits, 0);
    }
    CopyBytes(sig + ctildeBytes + l * zBits * 32, hint.data(), hint.size());
}

inline bool SignTryKappa(
    int k, int l, int tau, int gamma1, int gamma2, int beta, int omega, int ctildeBytes, int w1Bits, int zBits,
    const uint8_t* rho, const uint8_t mu[64], const uint8_t rhoPrime[64], uint16_t kappa,
    const std::vector<std::array<int32_t, kN>>& s1, const std::vector<std::array<int32_t, kN>>& s2,
    const std::vector<std::array<int32_t, kN>>& t0, uint8_t* sig)
{
    std::vector<std::array<int32_t, kN>> y(static_cast<size_t>(l));
    std::vector<std::array<int32_t, kN>> yhat(static_cast<size_t>(l));
    SignExpandY(l, gamma1, kappa, rhoPrime, y, yhat);
    std::vector<int32_t> w1(static_cast<size_t>(k) * kN);
    std::vector<uint8_t> w1Packed(static_cast<size_t>(k) * static_cast<size_t>(w1Bits) * 32);
    std::vector<std::array<int32_t, kN>> w(static_cast<size_t>(k));
    SignComputeW(k, l, gamma2, w1Bits, rho, yhat, w, w1, w1Packed);
    uint8_t ctilde[64];
    std::array<int32_t, kN> challenge{};
    SignChallenge(mu, w1Packed, ctildeBytes, tau, ctilde, challenge);
    std::vector<std::array<int32_t, kN>> z(static_cast<size_t>(l));
    if (!SignCheckZ(l, gamma1, beta, challenge, y, s1, z)) {
        return false;
    }
    std::vector<uint8_t> hint(static_cast<size_t>(omega + k), 0);
    if (!SignMakeHints(k, gamma2, beta, omega, challenge, s2, t0, w, w1, hint)) {
        return false;
    }
    SignPack(l, gamma1, ctildeBytes, zBits, ctilde, z, hint, sig);
    return true;
}

inline bool Sign(
    int k, int l, int eta, int tau, int gamma1, int gamma2, int beta, int omega, int ctildeBytes, int w1Bits,
    const uint8_t* sk, const uint8_t* msg, uint32_t msgBytes, const uint8_t rnd[32], uint8_t* sig)
{
    std::vector<std::array<int32_t, kN>> s1(static_cast<size_t>(l));
    std::vector<std::array<int32_t, kN>> s2(static_cast<size_t>(k));
    std::vector<std::array<int32_t, kN>> t0(static_cast<size_t>(k));
    SignUnpackSecret(k, l, eta, sk, s1, s2, t0);
    uint8_t mu[64];
    SignHashMu(sk + 64, msg, msgBytes, mu);
    uint8_t rhoPrime[64];
    SignHashRhoPrime(sk + 32, rnd, mu, rhoPrime);
    const int zBits = gamma1 == (1 << 17) ? 18 : 20;
    for (uint16_t kappa = 0; kappa < 512; ++kappa) {
        if (SignTryKappa(
                k, l, tau, gamma1, gamma2, beta, omega, ctildeBytes, w1Bits, zBits, sk, mu, rhoPrime, kappa, s1, s2, t0,
                sig)) {
            return true;
        }
    }
    return false;
}
} // namespace mldsa_host_ref

#endif
