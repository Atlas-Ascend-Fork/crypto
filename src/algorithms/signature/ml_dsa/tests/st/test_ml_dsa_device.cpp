/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "cann_crypto/ml_dsa.h"
#include "ml_dsa_params.h"
#include "mldsa_host_ref.hpp"
#include "pqc_test_acl.hpp"
#include "pqc_test_expect.hpp"

#include <vector>

namespace {
void FillDsa(std::vector<uint8_t>& data, uint8_t seed)
{
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<uint8_t>(seed + i * 13u);
    }
}

struct DsaDeviceBufs {
    void* dSeeds = nullptr;
    void* dPk = nullptr;
    void* dSk = nullptr;
    void* dMsg = nullptr;
    void* dRnd = nullptr;
    void* dSig = nullptr;
    void* dStatus = nullptr;
};

bool AllocDsaBufs(
    DsaDeviceBufs& bufs, uint32_t batch, const CannCryptoMlDsaSizes& sizes, size_t seedBytes, size_t msgBytes,
    size_t rndBytes)
{
    return PqcTestAclAlloc(&bufs.dSeeds, seedBytes) &&
           PqcTestAclAlloc(&bufs.dPk, static_cast<size_t>(batch) * sizes.publicKeyBytes) &&
           PqcTestAclAlloc(&bufs.dSk, static_cast<size_t>(batch) * sizes.secretKeyBytes) &&
           PqcTestAclAlloc(&bufs.dMsg, msgBytes) && PqcTestAclAlloc(&bufs.dRnd, rndBytes) &&
           PqcTestAclAlloc(&bufs.dSig, static_cast<size_t>(batch) * sizes.signatureBytes) &&
           PqcTestAclAlloc(&bufs.dStatus, static_cast<size_t>(batch) * sizeof(int32_t));
}

void FreeDsaBufs(DsaDeviceBufs& bufs)
{
    PqcTestAclFree(bufs.dSeeds);
    PqcTestAclFree(bufs.dPk);
    PqcTestAclFree(bufs.dSk);
    PqcTestAclFree(bufs.dMsg);
    PqcTestAclFree(bufs.dRnd);
    PqcTestAclFree(bufs.dSig);
    PqcTestAclFree(bufs.dStatus);
}

void RunDsaOps(
    CannCryptoMlDsaParam param, uint32_t batch, uint32_t messageBytes, void* workspace, uint64_t workspaceBytes,
    aclrtStream stream, DsaDeviceBufs& bufs)
{
    const int32_t keyRc = CannCryptoMlDsaKeyGen(
        param, static_cast<uint8_t*>(bufs.dPk), static_cast<uint8_t*>(bufs.dSk),
        static_cast<const uint8_t*>(bufs.dSeeds), batch, workspace, workspaceBytes, stream);
    std::printf("KeyGen param=%d batch=%u rc=%d\n", static_cast<int>(param), batch, keyRc);
    PqcTestExpect(keyRc == CANN_CRYPTO_SUCCESS, "keygen");
    const int32_t signRc = CannCryptoMlDsaSign(
        param, static_cast<uint8_t*>(bufs.dSig), static_cast<const uint8_t*>(bufs.dMsg), messageBytes, nullptr, 0,
        static_cast<const uint8_t*>(bufs.dSk), static_cast<const uint8_t*>(bufs.dRnd), batch, workspace, workspaceBytes,
        stream);
    std::printf("Sign param=%d batch=%u rc=%d\n", static_cast<int>(param), batch, signRc);
    PqcTestExpect(signRc == CANN_CRYPTO_SUCCESS, "sign");
}

void CheckHostVerify(
    const CannCryptoMlDsaShape& shape, const CannCryptoMlDsaSizes& sizes, uint32_t messageBytes,
    const std::vector<uint8_t>& messages, DsaDeviceBufs& bufs)
{
    std::vector<uint8_t> pk(sizes.publicKeyBytes);
    std::vector<uint8_t> sig(sizes.signatureBytes);
    PqcTestExpect(
        aclrtMemcpy(pk.data(), pk.size(), bufs.dPk, pk.size(), ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS,
        "download pk");
    PqcTestExpect(
        aclrtMemcpy(sig.data(), sig.size(), bufs.dSig, sig.size(), ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS,
        "download signature");
    const int w1Bits = shape.w1PackedBytes * 8 / 256;
    PqcTestExpect(
        mldsa_host_ref::Verify(
            shape.k, shape.l, shape.tau, shape.gamma1, shape.gamma2, shape.omega, shape.ctildeBytes, w1Bits, pk.data(),
            sig.data(), messages.data(), messageBytes),
        "host verifier accepts device signature");
}

void CheckDeviceVerify(
    CannCryptoMlDsaParam param, uint32_t batch, uint32_t messageBytes, void* workspace, uint64_t workspaceBytes,
    aclrtStream stream, DsaDeviceBufs& bufs)
{
    const int32_t verifyRc = CannCryptoMlDsaVerify(
        param, static_cast<int32_t*>(bufs.dStatus), static_cast<const uint8_t*>(bufs.dMsg), messageBytes, nullptr, 0,
        static_cast<const uint8_t*>(bufs.dPk), static_cast<const uint8_t*>(bufs.dSig), batch, workspace, workspaceBytes,
        stream);
    std::printf("Verify param=%d batch=%u rc=%d\n", static_cast<int>(param), batch, verifyRc);
    PqcTestExpect(verifyRc == CANN_CRYPTO_SUCCESS, "verify");
    std::vector<int32_t> status(batch, -1);
    PqcTestExpect(
        aclrtMemcpy(
            status.data(), status.size() * sizeof(int32_t), bufs.dStatus, status.size() * sizeof(int32_t),
            ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS,
        "download status");
    for (uint32_t i = 0; i < batch; ++i) {
        PqcTestExpect(status[i] == 0, "valid signature accepted");
    }
}

size_t FirstDiff(const std::vector<uint8_t>& ref, const uint8_t* device)
{
    for (size_t b = 0; b < ref.size(); ++b) {
        if (ref[b] != device[b]) {
            return b;
        }
    }
    return ref.size();
}

void CheckHostKeyMatch(
    uint32_t batch, const CannCryptoMlDsaSizes& sizes, const CannCryptoMlDsaShape& shape,
    const std::vector<uint8_t>& seeds, DsaDeviceBufs& bufs)
{
    std::vector<uint8_t> devicePk(static_cast<size_t>(batch) * sizes.publicKeyBytes);
    std::vector<uint8_t> deviceSk(static_cast<size_t>(batch) * sizes.secretKeyBytes);
    PqcTestExpect(
        aclrtMemcpy(devicePk.data(), devicePk.size(), bufs.dPk, devicePk.size(), ACL_MEMCPY_DEVICE_TO_HOST) ==
            ACL_SUCCESS,
        "download pk");
    PqcTestExpect(
        aclrtMemcpy(deviceSk.data(), deviceSk.size(), bufs.dSk, deviceSk.size(), ACL_MEMCPY_DEVICE_TO_HOST) ==
            ACL_SUCCESS,
        "download sk");
    for (uint32_t i = 0; i < batch; ++i) {
        std::vector<uint8_t> refPk(sizes.publicKeyBytes);
        std::vector<uint8_t> refSk(sizes.secretKeyBytes);
        mldsa_host_ref::KeyGen(
            shape.k, shape.l, shape.eta, seeds.data() + i * sizes.seedBytes, refPk.data(), refSk.data(),
            sizes.publicKeyBytes, sizes.secretKeyBytes);
        PqcTestExpect(
            FirstDiff(refPk, devicePk.data() + i * sizes.publicKeyBytes) == sizes.publicKeyBytes,
            "public key matches host reference");
        PqcTestExpect(
            FirstDiff(refSk, deviceSk.data() + i * sizes.secretKeyBytes) == sizes.secretKeyBytes,
            "secret key matches host reference");
    }
}

void CheckTamperedMessage(
    CannCryptoMlDsaParam param, uint32_t batch, uint32_t messageBytes, void* workspace, uint64_t workspaceBytes,
    aclrtStream stream, DsaDeviceBufs& bufs, std::vector<uint8_t>& messages)
{
    messages[0] ^= 0x01;
    PqcTestExpect(
        aclrtMemcpy(bufs.dMsg, messages.size(), messages.data(), messages.size(), ACL_MEMCPY_HOST_TO_DEVICE) ==
            ACL_SUCCESS,
        "upload tampered message");
    PqcTestExpect(
        CannCryptoMlDsaVerify(
            param, static_cast<int32_t*>(bufs.dStatus), static_cast<const uint8_t*>(bufs.dMsg), messageBytes, nullptr,
            0, static_cast<const uint8_t*>(bufs.dPk), static_cast<const uint8_t*>(bufs.dSig), batch, workspace,
            workspaceBytes, stream) == CANN_CRYPTO_SUCCESS,
        "verify tampered message");
    std::vector<int32_t> status(batch, -1);
    PqcTestExpect(
        aclrtMemcpy(
            status.data(), status.size() * sizeof(int32_t), bufs.dStatus, status.size() * sizeof(int32_t),
            ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS,
        "download tampered message status");
    PqcTestExpect(status[0] != 0, "tampered message rejected");
    messages[0] ^= 0x01;
    PqcTestExpect(
        aclrtMemcpy(bufs.dMsg, messages.size(), messages.data(), messages.size(), ACL_MEMCPY_HOST_TO_DEVICE) ==
            ACL_SUCCESS,
        "restore message");
}

void CheckTamperedSignature(
    CannCryptoMlDsaParam param, uint32_t batch, uint32_t messageBytes, const CannCryptoMlDsaSizes& sizes,
    void* workspace, uint64_t workspaceBytes, aclrtStream stream, DsaDeviceBufs& bufs)
{
    std::vector<uint8_t> signature(sizes.signatureBytes);
    PqcTestExpect(
        aclrtMemcpy(signature.data(), signature.size(), bufs.dSig, signature.size(), ACL_MEMCPY_DEVICE_TO_HOST) ==
            ACL_SUCCESS,
        "download signature");
    signature[0] ^= 0x01;
    PqcTestExpect(
        aclrtMemcpy(bufs.dSig, signature.size(), signature.data(), signature.size(), ACL_MEMCPY_HOST_TO_DEVICE) ==
            ACL_SUCCESS,
        "upload tampered signature");
    PqcTestExpect(
        CannCryptoMlDsaVerify(
            param, static_cast<int32_t*>(bufs.dStatus), static_cast<const uint8_t*>(bufs.dMsg), messageBytes, nullptr,
            0, static_cast<const uint8_t*>(bufs.dPk), static_cast<const uint8_t*>(bufs.dSig), batch, workspace,
            workspaceBytes, stream) == CANN_CRYPTO_SUCCESS,
        "verify tampered signature");
    std::vector<int32_t> status(batch, -1);
    PqcTestExpect(
        aclrtMemcpy(
            status.data(), status.size() * sizeof(int32_t), bufs.dStatus, status.size() * sizeof(int32_t),
            ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS,
        "download tampered signature status");
    PqcTestExpect(status[0] != 0, "tampered signature rejected");
}

void RunParam(CannCryptoMlDsaParam param, uint32_t batch, void* workspace, uint64_t workspaceBytes, aclrtStream stream)
{
    CannCryptoMlDsaSizes sizes{};
    CannCryptoMlDsaShape shape{};
    PqcTestExpect(CannCryptoMlDsaGetSizes(param, &sizes) == CANN_CRYPTO_SUCCESS, "sizes");
    PqcTestExpect(CannCryptoMlDsaFillShape(param, &shape), "shape");
    const uint32_t messageBytes = 32;
    std::vector<uint8_t> seeds(static_cast<size_t>(batch) * sizes.seedBytes);
    std::vector<uint8_t> messages(static_cast<size_t>(batch) * messageBytes);
    std::vector<uint8_t> randomness(static_cast<size_t>(batch) * sizes.randomnessBytes);
    FillDsa(seeds, 3);
    FillDsa(messages, 9);
    FillDsa(randomness, 21);
    DsaDeviceBufs bufs;
    PqcTestExpect(AllocDsaBufs(bufs, batch, sizes, seeds.size(), messages.size(), randomness.size()), "alloc");
    PqcTestExpect(
        aclrtMemcpy(bufs.dSeeds, seeds.size(), seeds.data(), seeds.size(), ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS,
        "upload seeds");
    PqcTestExpect(
        aclrtMemcpy(bufs.dMsg, messages.size(), messages.data(), messages.size(), ACL_MEMCPY_HOST_TO_DEVICE) ==
            ACL_SUCCESS,
        "upload messages");
    PqcTestExpect(
        aclrtMemcpy(bufs.dRnd, randomness.size(), randomness.data(), randomness.size(), ACL_MEMCPY_HOST_TO_DEVICE) ==
            ACL_SUCCESS,
        "upload randomness");
    RunDsaOps(param, batch, messageBytes, workspace, workspaceBytes, stream, bufs);
    CheckHostVerify(shape, sizes, messageBytes, messages, bufs);
    CheckDeviceVerify(param, batch, messageBytes, workspace, workspaceBytes, stream, bufs);
    CheckHostKeyMatch(batch, sizes, shape, seeds, bufs);
    CheckTamperedMessage(param, batch, messageBytes, workspace, workspaceBytes, stream, bufs, messages);
    CheckTamperedSignature(param, batch, messageBytes, sizes, workspace, workspaceBytes, stream, bufs);
    FreeDsaBufs(bufs);
}
} // namespace

int main()
{
    aclrtStream stream = nullptr;
    const int beginRc = PqcTestAclBegin(&stream);
    if (beginRc != 0) {
        return beginRc;
    }
    const CannCryptoMlDsaParam params[] = {CANN_CRYPTO_ML_DSA_44, CANN_CRYPTO_ML_DSA_65, CANN_CRYPTO_ML_DSA_87};
    for (CannCryptoMlDsaParam param : params) {
        uint64_t workspaceBytes = 0;
        PqcTestExpect(
            CannCryptoMlDsaGetWorkspaceSize(param, 2, 32, 0, &workspaceBytes) == CANN_CRYPTO_SUCCESS, "workspace");
        void* workspace = nullptr;
        PqcTestExpect(PqcTestAclAlloc(&workspace, workspaceBytes == 0 ? 32 : workspaceBytes), "workspace alloc");
        RunParam(param, 2, workspace, workspaceBytes, stream);
        PqcTestAclFree(workspace);
    }
    (void)aclrtDestroyStream(stream);
    (void)aclrtResetDevice(0);
    (void)aclFinalize();
    if (PqcTestFailureCount() != 0) {
        std::fprintf(stderr, "%d failures\n", PqcTestFailureCount());
        return 1;
    }
    std::printf("ml_dsa_device PASS\n");
    return 0;
}
