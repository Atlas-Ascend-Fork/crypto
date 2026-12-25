/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_MLDSA_HOST_REF_VERIFY_HPP
#define CANN_CRYPTO_MLDSA_HOST_REF_VERIFY_HPP

#include "mldsa_host_ref_sign.hpp"

#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

/* Host FIPS 204 Verify 参考，用于确认设备签名可被独立校验。 */
namespace mldsa_host_ref {
inline bool VerifyUnpackZ(int l, int gamma1, int zBits, const uint8_t* zPacked, std::vector<std::array<int32_t, kN>>& z)
{
    for (int i = 0; i < l; ++i) {
        for (int c = 0; c < kN; ++c) {
            z[static_cast<size_t>(i)][static_cast<size_t>(c)] = gamma1 - UnpackBits(zPacked + i * zBits * 32, c, zBits);
            const int32_t az = z[static_cast<size_t>(i)][static_cast<size_t>(c)];
            if (az >= gamma1 - 0 || az <= -(gamma1)) {
                return false;
            }
        }
    }
    return true;
}

inline void VerifyHashMu(int k, const uint8_t* pk, const uint8_t* msg, uint32_t msgBytes, uint8_t mu[64])
{
    uint8_t tr[64];
    Shake(tr, sizeof(tr), pk, 32 + static_cast<size_t>(k) * 320, 136);
    SignHashMu(tr, msg, msgBytes, mu);
}

inline bool VerifyApplyHints(int omega, int row, int* hintIndex, const uint8_t* hint, std::array<uint8_t, kN>& hints)
{
    const int limit = hint[omega + row];
    if (limit < *hintIndex || limit > omega) {
        return false;
    }
    for (; *hintIndex < limit; ++*hintIndex) {
        hints[hint[*hintIndex]] = 1;
    }
    return true;
}

inline void VerifyRowAcc(
    int row, int l, const uint8_t* pk, const std::vector<std::array<int32_t, kN>>& z,
    const std::array<int32_t, kN>& challenge, std::array<int32_t, kN>& acc)
{
    for (int col = 0; col < l; ++col) {
        std::array<int32_t, kN> a{};
        std::array<int32_t, kN> zhat = z[static_cast<size_t>(col)];
        Ntt(zhat, false);
        SampleUniform(a, pk, static_cast<uint8_t>(row), static_cast<uint8_t>(col));
        for (int i = 0; i < kN; ++i) {
            acc[static_cast<size_t>(i)] =
                ModQ(acc[static_cast<size_t>(i)] + int64_t(a[static_cast<size_t>(i)]) * zhat[static_cast<size_t>(i)]);
        }
    }
    std::array<int32_t, kN> t1{};
    for (int c = 0; c < kN; ++c) {
        t1[static_cast<size_t>(c)] = UnpackBits(pk + 32 + row * 320, c, 10) << 13;
    }
    Ntt(t1, false);
    for (int i = 0; i < kN; ++i) {
        acc[static_cast<size_t>(i)] =
            ModQ(acc[static_cast<size_t>(i)] - int64_t(challenge[static_cast<size_t>(i)]) * t1[static_cast<size_t>(i)]);
    }
    Ntt(acc, true);
}

inline bool VerifyBuildW1(
    int k, int l, int gamma2, int omega, int w1Bits, const uint8_t* pk, const uint8_t* hint,
    const std::vector<std::array<int32_t, kN>>& z, const std::array<int32_t, kN>& challenge, std::vector<uint8_t>& w1)
{
    int hintIndex = 0;
    for (int row = 0; row < k; ++row) {
        std::array<int32_t, kN> acc{};
        VerifyRowAcc(row, l, pk, z, challenge, acc);
        std::array<uint8_t, kN> hints{};
        if (!VerifyApplyHints(omega, row, &hintIndex, hint, hints)) {
            return false;
        }
        int32_t packedW1[kN];
        for (int c = 0; c < kN; ++c) {
            packedW1[c] = UseHint(hints[static_cast<size_t>(c)], acc[static_cast<size_t>(c)], gamma2);
        }
        PackBits(w1.data() + static_cast<size_t>(row) * static_cast<size_t>(w1Bits) * 32, packedW1, w1Bits, 0);
    }
    return hintIndex <= omega;
}

inline bool Verify(
    int k, int l, int tau, int gamma1, int gamma2, int omega, int ctildeBytes, int w1Bits, const uint8_t* pk,
    const uint8_t* sig, const uint8_t* msg, uint32_t msgBytes)
{
    const int zBits = gamma1 == (1 << 17) ? 18 : 20;
    const uint8_t* ctilde = sig;
    const uint8_t* zPacked = sig + ctildeBytes;
    const uint8_t* hint = zPacked + l * zBits * 32;
    std::vector<std::array<int32_t, kN>> z(static_cast<size_t>(l));
    if (!VerifyUnpackZ(l, gamma1, zBits, zPacked, z)) {
        return false;
    }
    std::array<int32_t, kN> challenge{};
    SampleInBall(challenge, ctilde, ctildeBytes, tau);
    Ntt(challenge, false);
    uint8_t mu[64];
    VerifyHashMu(k, pk, msg, msgBytes, mu);
    std::vector<uint8_t> w1(static_cast<size_t>(k) * static_cast<size_t>(w1Bits) * 32);
    if (!VerifyBuildW1(k, l, gamma2, omega, w1Bits, pk, hint, z, challenge, w1)) {
        return false;
    }
    std::vector<uint8_t> chalIn(64 + w1.size());
    CopyBytes(chalIn.data(), mu, 64);
    CopyBytes(chalIn.data() + 64, w1.data(), w1.size());
    uint8_t c2[64];
    Shake(c2, static_cast<size_t>(ctildeBytes), chalIn.data(), chalIn.size(), 136);
    return std::memcmp(c2, ctilde, static_cast<size_t>(ctildeBytes)) == 0;
}
} // namespace mldsa_host_ref

#endif
