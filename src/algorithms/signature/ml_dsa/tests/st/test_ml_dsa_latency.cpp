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
 * ML-DSA Verify latency distributions for 44/65/87.
 * Compares a valid signature, a modified c-tilde, a z-norm failure, and a hint-count failure.
 * The public API synchronizes the stream and copies through Host buffers, so
 * the measured time is the full call wall clock.
 */

#include "cann_crypto/ml_dsa.h"
#include "pqc_test_acl.hpp"
#include "pqc_test_latency.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {
constexpr int kDsaWarmup = 8;
constexpr int kDsaSamples = 128;
constexpr uint32_t kMessageBytes = 32;

uint32_t CtildeBytes(CannCryptoMlDsaParam param)
{
    if (param == CANN_CRYPTO_ML_DSA_65) {
        return 48;
    }
    if (param == CANN_CRYPTO_ML_DSA_87) {
        return 64;
    }
    return 32;
}

struct DsaSampleSet {
    double medianMs = -1.0;
    double p90Ms = -1.0;
    double p95Ms = -1.0;
    int32_t status = -1;
};

DsaSampleSet MeasureVerify(
    CannCryptoMlDsaParam param, void* workspace, uint64_t workspaceBytes, aclrtStream stream, void* status,
    void* message, void* publicKey, void* signature)
{
    DsaSampleSet result;
    std::vector<double> samples;
    samples.reserve(kDsaSamples);
    for (int i = 0; i < kDsaWarmup + kDsaSamples; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        const int32_t rc = CannCryptoMlDsaVerify(
            param, static_cast<int32_t*>(status), static_cast<const uint8_t*>(message), kMessageBytes, nullptr, 0,
            static_cast<const uint8_t*>(publicKey), static_cast<const uint8_t*>(signature), 1, workspace,
            workspaceBytes, stream);
        const auto t1 = std::chrono::steady_clock::now();
        if (rc != CANN_CRYPTO_SUCCESS) {
            return result;
        }
        if (i >= kDsaWarmup) {
            samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
    }
    int32_t hostStatus = -1;
    aclrtMemcpy(&hostStatus, sizeof(hostStatus), status, sizeof(hostStatus), ACL_MEMCPY_DEVICE_TO_HOST);
    result.status = hostStatus;
    result.medianMs = PqcTestPercentileMs(samples, 0.50);
    result.p90Ms = PqcTestPercentileMs(samples, 0.90);
    result.p95Ms = PqcTestPercentileMs(samples, 0.95);
    return result;
}

struct DsaLatencyBufs {
    void *workspace = nullptr, *dSeed = nullptr, *dPk = nullptr, *dSk = nullptr, *dMsg = nullptr, *dRnd = nullptr,
         *dSig = nullptr, *dBadCtilde = nullptr, *dBadZ = nullptr, *dBadHint = nullptr, *dStatus = nullptr;
};

bool AllocDsaLatencyBufs(DsaLatencyBufs& bufs, uint64_t workspaceBytes, const CannCryptoMlDsaSizes& sizes)
{
    return PqcTestAclAlloc(&bufs.workspace, static_cast<size_t>(workspaceBytes)) &&
           PqcTestAclAlloc(&bufs.dSeed, sizes.seedBytes) && PqcTestAclAlloc(&bufs.dPk, sizes.publicKeyBytes) &&
           PqcTestAclAlloc(&bufs.dSk, sizes.secretKeyBytes) && PqcTestAclAlloc(&bufs.dMsg, kMessageBytes) &&
           PqcTestAclAlloc(&bufs.dRnd, sizes.randomnessBytes) && PqcTestAclAlloc(&bufs.dSig, sizes.signatureBytes) &&
           PqcTestAclAlloc(&bufs.dBadCtilde, sizes.signatureBytes) &&
           PqcTestAclAlloc(&bufs.dBadZ, sizes.signatureBytes) &&
           PqcTestAclAlloc(&bufs.dBadHint, sizes.signatureBytes) && PqcTestAclAlloc(&bufs.dStatus, sizeof(int32_t));
}

void FreeDsaLatencyBufs(DsaLatencyBufs& bufs)
{
    PqcTestAclFree(bufs.workspace);
    PqcTestAclFree(bufs.dSeed);
    PqcTestAclFree(bufs.dPk);
    PqcTestAclFree(bufs.dSk);
    PqcTestAclFree(bufs.dMsg);
    PqcTestAclFree(bufs.dRnd);
    PqcTestAclFree(bufs.dSig);
    PqcTestAclFree(bufs.dBadCtilde);
    PqcTestAclFree(bufs.dBadZ);
    PqcTestAclFree(bufs.dBadHint);
    PqcTestAclFree(bufs.dStatus);
}

int PrepareDsaLatency(
    CannCryptoMlDsaParam param, const CannCryptoMlDsaSizes& sizes, aclrtStream stream, DsaLatencyBufs& bufs,
    uint64_t workspaceBytes)
{
    std::vector<uint8_t> seed(sizes.seedBytes, 3);
    std::vector<uint8_t> message(kMessageBytes, 9);
    std::vector<uint8_t> randomness(sizes.randomnessBytes, 0);
    aclrtMemcpy(bufs.dSeed, seed.size(), seed.data(), seed.size(), ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(bufs.dMsg, message.size(), message.data(), message.size(), ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(bufs.dRnd, randomness.size(), randomness.data(), randomness.size(), ACL_MEMCPY_HOST_TO_DEVICE);
    if (CannCryptoMlDsaKeyGen(
            param, static_cast<uint8_t*>(bufs.dPk), static_cast<uint8_t*>(bufs.dSk),
            static_cast<const uint8_t*>(bufs.dSeed), 1, bufs.workspace, workspaceBytes,
            stream) != CANN_CRYPTO_SUCCESS ||
        CannCryptoMlDsaSign(
            param, static_cast<uint8_t*>(bufs.dSig), static_cast<const uint8_t*>(bufs.dMsg), kMessageBytes, nullptr, 0,
            static_cast<const uint8_t*>(bufs.dSk), static_cast<const uint8_t*>(bufs.dRnd), 1, bufs.workspace,
            workspaceBytes, stream) != CANN_CRYPTO_SUCCESS) {
        return 1;
    }
    std::vector<uint8_t> sig(sizes.signatureBytes);
    aclrtMemcpy(sig.data(), sig.size(), bufs.dSig, sig.size(), ACL_MEMCPY_DEVICE_TO_HOST);
    const uint32_t ctildeBytes = CtildeBytes(param);
    std::vector<uint8_t> badCtilde = sig;
    std::vector<uint8_t> badZ = sig;
    std::vector<uint8_t> badHint = sig;
    badCtilde[0] ^= 0x01;
    std::fill(
        badZ.begin() + static_cast<std::ptrdiff_t>(ctildeBytes),
        badZ.begin() + static_cast<std::ptrdiff_t>(ctildeBytes + 16), 0xff);
    badHint.back() = 0xff;
    aclrtMemcpy(bufs.dBadCtilde, badCtilde.size(), badCtilde.data(), badCtilde.size(), ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(bufs.dBadZ, badZ.size(), badZ.data(), badZ.size(), ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(bufs.dBadHint, badHint.size(), badHint.data(), badHint.size(), ACL_MEMCPY_HOST_TO_DEVICE);
    return 0;
}

int RunParam(CannCryptoMlDsaParam param)
{
    CannCryptoMlDsaSizes sizes{};
    uint64_t workspaceBytes = 0;
    if (CannCryptoMlDsaGetSizes(param, &sizes) != CANN_CRYPTO_SUCCESS ||
        CannCryptoMlDsaGetWorkspaceSize(param, 1, kMessageBytes, 0, &workspaceBytes) != CANN_CRYPTO_SUCCESS) {
        return 1;
    }
    aclrtStream stream = nullptr;
    if (aclrtCreateStream(&stream) != ACL_SUCCESS) {
        return 2;
    }
    DsaLatencyBufs bufs;
    if (!AllocDsaLatencyBufs(bufs, workspaceBytes, sizes) ||
        PrepareDsaLatency(param, sizes, stream, bufs, workspaceBytes) != 0) {
        return 1;
    }
    const DsaSampleSet accept =
        MeasureVerify(param, bufs.workspace, workspaceBytes, stream, bufs.dStatus, bufs.dMsg, bufs.dPk, bufs.dSig);
    const DsaSampleSet ctilde = MeasureVerify(
        param, bufs.workspace, workspaceBytes, stream, bufs.dStatus, bufs.dMsg, bufs.dPk, bufs.dBadCtilde);
    const DsaSampleSet badZset =
        MeasureVerify(param, bufs.workspace, workspaceBytes, stream, bufs.dStatus, bufs.dMsg, bufs.dPk, bufs.dBadZ);
    const DsaSampleSet hint =
        MeasureVerify(param, bufs.workspace, workspaceBytes, stream, bufs.dStatus, bufs.dMsg, bufs.dPk, bufs.dBadHint);
    std::printf(
        "ml_dsa_verify_latency param=%d accept_median_ms=%.3f accept_p90_ms=%.3f accept_p95_ms=%.3f accept_status=%d "
        "ctilde_median_ms=%.3f ctilde_p90_ms=%.3f ctilde_p95_ms=%.3f ctilde_status=%d "
        "z_median_ms=%.3f z_p90_ms=%.3f z_p95_ms=%.3f z_status=%d "
        "hint_median_ms=%.3f hint_p90_ms=%.3f hint_p95_ms=%.3f hint_status=%d\n",
        static_cast<int>(param), accept.medianMs, accept.p90Ms, accept.p95Ms, accept.status, ctilde.medianMs,
        ctilde.p90Ms, ctilde.p95Ms, ctilde.status, badZset.medianMs, badZset.p90Ms, badZset.p95Ms, badZset.status,
        hint.medianMs, hint.p90Ms, hint.p95Ms, hint.status);
    FreeDsaLatencyBufs(bufs);
    aclrtDestroyStream(stream);
    const bool measured = accept.medianMs > 0 && ctilde.medianMs > 0 && badZset.medianMs > 0 && hint.medianMs > 0;
    const bool statuses = accept.status == 0 && ctilde.status != 0 && badZset.status != 0 && hint.status != 0;
    const bool uniform = badZset.medianMs >= accept.medianMs * 0.90 && hint.medianMs >= accept.medianMs * 0.90 &&
                         ctilde.medianMs >= accept.medianMs * 0.90;
    return (measured && statuses && uniform) ? 0 : 1;
}
} // namespace

int main()
{
    if (aclInit(nullptr) != ACL_SUCCESS || aclrtSetDevice(0) != ACL_SUCCESS) {
        return 2;
    }
    int rc = 0;
    for (CannCryptoMlDsaParam param : {CANN_CRYPTO_ML_DSA_44, CANN_CRYPTO_ML_DSA_65, CANN_CRYPTO_ML_DSA_87}) {
        const int one = RunParam(param);
        if (one != 0) {
            rc = one;
        }
    }
    aclrtResetDevice(0);
    aclFinalize();
    return rc;
}
