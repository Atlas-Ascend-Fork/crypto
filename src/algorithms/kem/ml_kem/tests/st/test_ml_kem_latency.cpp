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
 * ML-KEM Decaps latency distributions for 512/768/1024.
 * Compares a valid ciphertext, a flipped first byte, and a flipped last byte.
 * A mismatched H(ek) must fail the FIPS 203 Section 7.3 hash check.
 * The public API synchronizes the stream and copies through Host buffers, so
 * the measured time is the full call wall clock.
 */

#include "cann_crypto/ml_kem.h"
#include "pqc_test_acl.hpp"
#include "pqc_test_latency.hpp"

#include <chrono>
#include <cstdio>
#include <vector>

namespace {
constexpr int kWarmup = 8;
constexpr int kSamples = 128;

struct SampleSet {
    double medianMs = -1.0;
    double p90Ms = -1.0;
    double p95Ms = -1.0;
    int32_t rc = CANN_CRYPTO_SUCCESS;
};

SampleSet MeasureDecaps(
    CannCryptoMlKemParam param, void* workspace, uint64_t workspaceBytes, aclrtStream stream, void* sharedSecret,
    void* secretKey, void* ciphertext)
{
    SampleSet result;
    std::vector<double> samples;
    samples.reserve(kSamples);
    for (int i = 0; i < kWarmup + kSamples; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        const int32_t rc = CannCryptoMlKemDecaps(
            param, static_cast<uint8_t*>(sharedSecret), static_cast<const uint8_t*>(secretKey),
            static_cast<const uint8_t*>(ciphertext), 1, workspace, workspaceBytes, stream);
        const auto t1 = std::chrono::steady_clock::now();
        if (rc != CANN_CRYPTO_SUCCESS) {
            result.rc = rc;
            return result;
        }
        if (i >= kWarmup) {
            samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
    }
    result.medianMs = PqcTestPercentileMs(samples, 0.50);
    result.p90Ms = PqcTestPercentileMs(samples, 0.90);
    result.p95Ms = PqcTestPercentileMs(samples, 0.95);
    return result;
}

struct LatencyBufs {
    void *workspace = nullptr, *dKey = nullptr, *dEnc = nullptr, *dPk = nullptr, *dSk = nullptr, *dCt = nullptr,
         *dBadFirst = nullptr, *dBadLast = nullptr, *dBadSk = nullptr, *dSs = nullptr;
};

bool AllocLatencyBufs(
    LatencyBufs& bufs, uint64_t workspaceBytes, const CannCryptoMlKemSizes& sizes, size_t keyCoins, size_t encCoins)
{
    return PqcTestAclAlloc(&bufs.workspace, static_cast<size_t>(workspaceBytes)) &&
           PqcTestAclAlloc(&bufs.dKey, keyCoins) && PqcTestAclAlloc(&bufs.dEnc, encCoins) &&
           PqcTestAclAlloc(&bufs.dPk, sizes.publicKeyBytes) && PqcTestAclAlloc(&bufs.dSk, sizes.secretKeyBytes) &&
           PqcTestAclAlloc(&bufs.dCt, sizes.ciphertextBytes) &&
           PqcTestAclAlloc(&bufs.dBadFirst, sizes.ciphertextBytes) &&
           PqcTestAclAlloc(&bufs.dBadLast, sizes.ciphertextBytes) &&
           PqcTestAclAlloc(&bufs.dBadSk, sizes.secretKeyBytes) && PqcTestAclAlloc(&bufs.dSs, sizes.sharedSecretBytes);
}

void FreeLatencyBufs(LatencyBufs& bufs)
{
    PqcTestAclFree(bufs.workspace);
    PqcTestAclFree(bufs.dKey);
    PqcTestAclFree(bufs.dEnc);
    PqcTestAclFree(bufs.dPk);
    PqcTestAclFree(bufs.dSk);
    PqcTestAclFree(bufs.dCt);
    PqcTestAclFree(bufs.dBadFirst);
    PqcTestAclFree(bufs.dBadLast);
    PqcTestAclFree(bufs.dBadSk);
    PqcTestAclFree(bufs.dSs);
}

int PrepareLatencyInputs(
    CannCryptoMlKemParam param, const CannCryptoMlKemSizes& sizes, aclrtStream stream, LatencyBufs& bufs,
    uint64_t workspaceBytes)
{
    std::vector<uint8_t> keyCoins(sizes.keyGenCoinsBytes, 3);
    std::vector<uint8_t> encCoins(sizes.encapsCoinsBytes, 9);
    aclrtMemcpy(bufs.dKey, keyCoins.size(), keyCoins.data(), keyCoins.size(), ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(bufs.dEnc, encCoins.size(), encCoins.data(), encCoins.size(), ACL_MEMCPY_HOST_TO_DEVICE);
    if (CannCryptoMlKemKeyGen(
            param, static_cast<uint8_t*>(bufs.dPk), static_cast<uint8_t*>(bufs.dSk),
            static_cast<const uint8_t*>(bufs.dKey), 1, bufs.workspace, workspaceBytes, stream) != CANN_CRYPTO_SUCCESS ||
        CannCryptoMlKemEncaps(
            param, static_cast<uint8_t*>(bufs.dCt), static_cast<uint8_t*>(bufs.dSs),
            static_cast<const uint8_t*>(bufs.dPk), static_cast<const uint8_t*>(bufs.dEnc), 1, bufs.workspace,
            workspaceBytes, stream) != CANN_CRYPTO_SUCCESS) {
        return 1;
    }
    std::vector<uint8_t> ct(sizes.ciphertextBytes);
    aclrtMemcpy(ct.data(), ct.size(), bufs.dCt, ct.size(), ACL_MEMCPY_DEVICE_TO_HOST);
    std::vector<uint8_t> badFirst = ct;
    std::vector<uint8_t> badLast = ct;
    badFirst[0] ^= 0x01;
    badLast.back() ^= 0x01;
    aclrtMemcpy(bufs.dBadFirst, badFirst.size(), badFirst.data(), badFirst.size(), ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(bufs.dBadLast, badLast.size(), badLast.data(), badLast.size(), ACL_MEMCPY_HOST_TO_DEVICE);
    std::vector<uint8_t> sk(sizes.secretKeyBytes);
    aclrtMemcpy(sk.data(), sk.size(), bufs.dSk, sk.size(), ACL_MEMCPY_DEVICE_TO_HOST);
    sk[sizes.secretKeyBytes - 64] ^= 0x01;
    aclrtMemcpy(bufs.dBadSk, sk.size(), sk.data(), sk.size(), ACL_MEMCPY_HOST_TO_DEVICE);
    return 0;
}

int RunParam(CannCryptoMlKemParam param)
{
    CannCryptoMlKemSizes sizes{};
    uint64_t workspaceBytes = 0;
    if (CannCryptoMlKemGetSizes(param, &sizes) != CANN_CRYPTO_SUCCESS ||
        CannCryptoMlKemGetWorkspaceSize(param, 1, &workspaceBytes) != CANN_CRYPTO_SUCCESS) {
        return 1;
    }
    aclrtStream stream = nullptr;
    if (aclrtCreateStream(&stream) != ACL_SUCCESS) {
        return 2;
    }
    LatencyBufs bufs;
    if (!AllocLatencyBufs(bufs, workspaceBytes, sizes, sizes.keyGenCoinsBytes, sizes.encapsCoinsBytes)) {
        return 1;
    }
    if (PrepareLatencyInputs(param, sizes, stream, bufs, workspaceBytes) != 0) {
        return 1;
    }
    const SampleSet valid = MeasureDecaps(param, bufs.workspace, workspaceBytes, stream, bufs.dSs, bufs.dSk, bufs.dCt);
    const SampleSet first =
        MeasureDecaps(param, bufs.workspace, workspaceBytes, stream, bufs.dSs, bufs.dSk, bufs.dBadFirst);
    const SampleSet last =
        MeasureDecaps(param, bufs.workspace, workspaceBytes, stream, bufs.dSs, bufs.dSk, bufs.dBadLast);
    const SampleSet badSk =
        MeasureDecaps(param, bufs.workspace, workspaceBytes, stream, bufs.dSs, bufs.dBadSk, bufs.dCt);
    std::printf(
        "ml_kem_decaps_latency param=%d valid_median_ms=%.3f valid_p90_ms=%.3f valid_p95_ms=%.3f "
        "first_median_ms=%.3f first_p90_ms=%.3f first_p95_ms=%.3f "
        "last_median_ms=%.3f last_p90_ms=%.3f last_p95_ms=%.3f badsk_rc=%d\n",
        static_cast<int>(param), valid.medianMs, valid.p90Ms, valid.p95Ms, first.medianMs, first.p90Ms, first.p95Ms,
        last.medianMs, last.p90Ms, last.p95Ms, badSk.rc);
    FreeLatencyBufs(bufs);
    aclrtDestroyStream(stream);
    const bool measured = valid.medianMs > 0 && first.medianMs > 0 && last.medianMs > 0;
    const bool hashRejected = badSk.rc != CANN_CRYPTO_SUCCESS;
    return (measured && hashRejected) ? 0 : 1;
}
} // namespace

int main()
{
    if (aclInit(nullptr) != ACL_SUCCESS || aclrtSetDevice(0) != ACL_SUCCESS) {
        return 2;
    }
    int rc = 0;
    for (CannCryptoMlKemParam param : {CANN_CRYPTO_ML_KEM_512, CANN_CRYPTO_ML_KEM_768, CANN_CRYPTO_ML_KEM_1024}) {
        const int one = RunParam(param);
        if (one != 0) {
            rc = one;
        }
    }
    aclrtResetDevice(0);
    aclFinalize();
    return rc;
}
