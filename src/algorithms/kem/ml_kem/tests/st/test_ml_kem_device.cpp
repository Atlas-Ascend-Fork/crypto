/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "cann_crypto/ml_kem.h"
#include "mlkem_device_core.hpp"
#include "pqc_test_acl.hpp"
#include "pqc_test_expect.hpp"

#include <cstring>
#include <vector>

namespace {
void FillCoins(std::vector<uint8_t>& coins, uint8_t seed)
{
    for (size_t i = 0; i < coins.size(); ++i) {
        coins[i] = static_cast<uint8_t>(seed + i * 17u);
    }
}

struct KemDeviceBufs {
    void* dKeyCoins = nullptr;
    void* dPk = nullptr;
    void* dSk = nullptr;
    void* dEncCoins = nullptr;
    void* dCt = nullptr;
    void* dSs = nullptr;
    void* dSs2 = nullptr;
};

bool AllocKemBufs(
    KemDeviceBufs& bufs, size_t keyCoins, size_t encCoins, size_t pkBytes, size_t skBytes, size_t ctBytes,
    size_t ssBytes)
{
    return PqcTestAclAlloc(&bufs.dKeyCoins, keyCoins) && PqcTestAclAlloc(&bufs.dPk, pkBytes) &&
           PqcTestAclAlloc(&bufs.dSk, skBytes) && PqcTestAclAlloc(&bufs.dEncCoins, encCoins) &&
           PqcTestAclAlloc(&bufs.dCt, ctBytes) && PqcTestAclAlloc(&bufs.dSs, ssBytes) &&
           PqcTestAclAlloc(&bufs.dSs2, ssBytes);
}

void FreeKemBufs(KemDeviceBufs& bufs)
{
    PqcTestAclFree(bufs.dKeyCoins);
    PqcTestAclFree(bufs.dPk);
    PqcTestAclFree(bufs.dSk);
    PqcTestAclFree(bufs.dEncCoins);
    PqcTestAclFree(bufs.dCt);
    PqcTestAclFree(bufs.dSs);
    PqcTestAclFree(bufs.dSs2);
}

void RunKemOps(
    CannCryptoMlKemParam param, uint32_t batch, void* workspace, uint64_t workspaceBytes, aclrtStream stream,
    KemDeviceBufs& bufs)
{
    const int32_t kg = CannCryptoMlKemKeyGen(
        param, static_cast<uint8_t*>(bufs.dPk), static_cast<uint8_t*>(bufs.dSk), static_cast<uint8_t*>(bufs.dKeyCoins),
        batch, workspace, workspaceBytes, stream);
    std::printf("KeyGen param=%d batch=%u rc=%d\n", static_cast<int>(param), batch, kg);
    PqcTestExpect(kg == CANN_CRYPTO_SUCCESS, "keygen");
    const int32_t enc = CannCryptoMlKemEncaps(
        param, static_cast<uint8_t*>(bufs.dCt), static_cast<uint8_t*>(bufs.dSs), static_cast<uint8_t*>(bufs.dPk),
        static_cast<uint8_t*>(bufs.dEncCoins), batch, workspace, workspaceBytes, stream);
    std::printf("Encaps param=%d batch=%u rc=%d\n", static_cast<int>(param), batch, enc);
    PqcTestExpect(enc == CANN_CRYPTO_SUCCESS, "encaps");
    const int32_t dec = CannCryptoMlKemDecaps(
        param, static_cast<uint8_t*>(bufs.dSs2), static_cast<uint8_t*>(bufs.dSk), static_cast<uint8_t*>(bufs.dCt),
        batch, workspace, workspaceBytes, stream);
    std::printf("Decaps param=%d batch=%u rc=%d\n", static_cast<int>(param), batch, dec);
    PqcTestExpect(dec == CANN_CRYPTO_SUCCESS, "decaps");
}

void CheckKemReference(
    CannCryptoMlKemParam param, uint32_t batch, const CannCryptoMlKemSizes& sizes, const std::vector<uint8_t>& keyCoins,
    const std::vector<uint8_t>& encCoins, KemDeviceBufs& bufs, std::vector<uint8_t>& ss, std::vector<uint8_t>& ss2,
    std::vector<uint8_t>& pk, std::vector<uint8_t>& ct)
{
    const size_t pkBytes = static_cast<size_t>(batch) * sizes.publicKeyBytes;
    const size_t skBytes = static_cast<size_t>(batch) * sizes.secretKeyBytes;
    const size_t ctBytes = static_cast<size_t>(batch) * sizes.ciphertextBytes;
    const size_t ssBytes = static_cast<size_t>(batch) * sizes.sharedSecretBytes;
    (void)aclrtMemcpy(ss.data(), ssBytes, bufs.dSs, ssBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    (void)aclrtMemcpy(ss2.data(), ssBytes, bufs.dSs2, ssBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    (void)aclrtMemcpy(pk.data(), pkBytes, bufs.dPk, pkBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    (void)aclrtMemcpy(ct.data(), ctBytes, bufs.dCt, ctBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    pqc_mlkem_device::Workspace work{};
    pqc_mlkem_device::Engine<> engine(&work, static_cast<int>(param));
    uint8_t refPk[1600], refSk[3200], refCt[1600], refSs[32];
    engine.keygen(refPk, refSk, keyCoins.data());
    engine.encaps(refCt, refSs, pk.data(), encCoins.data());
    uint8_t refDec[32];
    std::vector<uint8_t> skHost(skBytes);
    (void)aclrtMemcpy(skHost.data(), skBytes, bufs.dSk, skBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    engine.decaps(refDec, ct.data(), skHost.data());
    uint8_t refMsg[32];
    engine.pke_decrypt(refMsg, ct.data(), skHost.data());
    PqcTestExpect(
        std::memcmp(refPk, pk.data(), sizes.publicKeyBytes) == 0 &&
            std::memcmp(refSk, skHost.data(), sizes.secretKeyBytes) == 0,
        "keygen matches scalar reference");
    PqcTestExpect(
        std::memcmp(refCt, ct.data(), sizes.ciphertextBytes) == 0 && std::memcmp(refSs, ss.data(), 32) == 0,
        "encaps matches scalar reference");
    PqcTestExpect(std::memcmp(refDec, ss.data(), 32) == 0, "decaps matches scalar reference");
    (void)refMsg;
    PqcTestExpect(std::memcmp(ss.data(), ss2.data(), ssBytes) == 0, "shared secret round trip");
}

void CheckKemTamper(
    CannCryptoMlKemParam param, uint32_t batch, const CannCryptoMlKemSizes& sizes, void* workspace,
    uint64_t workspaceBytes, aclrtStream stream, KemDeviceBufs& bufs, std::vector<uint8_t>& ss,
    std::vector<uint8_t>& ss2, std::vector<uint8_t>& ct)
{
    const size_t skBytes = static_cast<size_t>(batch) * sizes.secretKeyBytes;
    const size_t ctBytes = static_cast<size_t>(batch) * sizes.ciphertextBytes;
    const size_t ssBytes = static_cast<size_t>(batch) * sizes.sharedSecretBytes;
    std::vector<uint8_t> skTamper(skBytes);
    (void)aclrtMemcpy(skTamper.data(), skBytes, bufs.dSk, skBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    for (uint32_t i = 0; i < batch; ++i) {
        ct[i * sizes.ciphertextBytes] ^= 0x01;
    }
    (void)aclrtMemcpy(bufs.dCt, ctBytes, ct.data(), ctBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    const int32_t decBad = CannCryptoMlKemDecaps(
        param, static_cast<uint8_t*>(bufs.dSs2), static_cast<uint8_t*>(bufs.dSk), static_cast<uint8_t*>(bufs.dCt),
        batch, workspace, workspaceBytes, stream);
    PqcTestExpect(decBad == CANN_CRYPTO_SUCCESS, "tampered decaps");
    (void)aclrtMemcpy(ss2.data(), ssBytes, bufs.dSs2, ssBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    uint8_t fallback[32];
    pqc_mlkem_device::hash2(
        fallback, 32, skTamper.data() + sizes.secretKeyBytes - 32, 32, ct.data(),
        static_cast<int>(sizes.ciphertextBytes), 136, 31);
    for (uint32_t i = 0; i < batch; ++i) {
        pqc_mlkem_device::hash2(
            fallback, 32, skTamper.data() + i * sizes.secretKeyBytes + sizes.secretKeyBytes - 32, 32,
            ct.data() + i * sizes.ciphertextBytes, static_cast<int>(sizes.ciphertextBytes), 136, 31);
        PqcTestExpect(std::memcmp(ss2.data() + i * 32, ss.data() + i * 32, 32) != 0, "tampered secret differs");
        PqcTestExpect(std::memcmp(ss2.data() + i * 32, fallback, 32) == 0, "implicit rejection secret");
    }
}

void CheckKemHashReject(
    CannCryptoMlKemParam param, uint32_t batch, const CannCryptoMlKemSizes& sizes, void* workspace,
    uint64_t workspaceBytes, aclrtStream stream, KemDeviceBufs& bufs, const std::vector<uint8_t>& pk)
{
    const size_t skBytes = static_cast<size_t>(batch) * sizes.secretKeyBytes;
    const size_t ctBytes = static_cast<size_t>(batch) * sizes.ciphertextBytes;
    std::vector<uint8_t> skTamper(skBytes);
    (void)aclrtMemcpy(skTamper.data(), skBytes, bufs.dSk, skBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    std::vector<uint8_t> skHash(skTamper);
    std::vector<uint8_t> ctGood(ctBytes);
    (void)aclrtMemcpy(ctGood.data(), ctBytes, bufs.dCt, ctBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    for (uint32_t i = 0; i < batch; ++i) {
        ctGood[i * sizes.ciphertextBytes] ^= 0x01;
        skHash[i * sizes.secretKeyBytes + sizes.secretKeyBytes - 64] ^= 0x01;
    }
    void* dSkHash = nullptr;
    PqcTestExpect(aclrtMalloc(&dSkHash, skBytes, ACL_MEM_MALLOC_NORMAL_ONLY) == ACL_SUCCESS, "alloc hash key");
    (void)aclrtMemcpy(bufs.dCt, ctBytes, ctGood.data(), ctBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    (void)aclrtMemcpy(dSkHash, skBytes, skHash.data(), skBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    const int32_t decHash = CannCryptoMlKemDecaps(
        param, static_cast<uint8_t*>(bufs.dSs2), static_cast<uint8_t*>(dSkHash), static_cast<uint8_t*>(bufs.dCt), batch,
        workspace, workspaceBytes, stream);
    PqcTestExpect(decHash != CANN_CRYPTO_SUCCESS, "hash check rejects mismatched H(ek)");
    PqcTestAclFree(dSkHash);
    bool pkNonZero = false;
    for (uint8_t b : pk) {
        pkNonZero = pkNonZero || b != 0;
    }
    PqcTestExpect(pkNonZero, "public key is non-zero");
}

void RunParam(CannCryptoMlKemParam param, uint32_t batch, void* workspace, uint64_t workspaceBytes, aclrtStream stream)
{
    CannCryptoMlKemSizes sizes{};
    PqcTestExpect(CannCryptoMlKemGetSizes(param, &sizes) == CANN_CRYPTO_SUCCESS, "sizes");
    const size_t pkBytes = static_cast<size_t>(batch) * sizes.publicKeyBytes;
    const size_t skBytes = static_cast<size_t>(batch) * sizes.secretKeyBytes;
    const size_t ctBytes = static_cast<size_t>(batch) * sizes.ciphertextBytes;
    const size_t ssBytes = static_cast<size_t>(batch) * sizes.sharedSecretBytes;
    std::vector<uint8_t> keyCoins(static_cast<size_t>(batch) * sizes.keyGenCoinsBytes);
    std::vector<uint8_t> encCoins(static_cast<size_t>(batch) * sizes.encapsCoinsBytes);
    FillCoins(keyCoins, 3);
    FillCoins(encCoins, 9);
    KemDeviceBufs bufs;
    PqcTestExpect(
        AllocKemBufs(bufs, keyCoins.size(), encCoins.size(), pkBytes, skBytes, ctBytes, ssBytes), "device alloc");
    PqcTestExpect(
        aclrtMemcpy(bufs.dKeyCoins, keyCoins.size(), keyCoins.data(), keyCoins.size(), ACL_MEMCPY_HOST_TO_DEVICE) ==
            ACL_SUCCESS,
        "upload key coins");
    PqcTestExpect(
        aclrtMemcpy(bufs.dEncCoins, encCoins.size(), encCoins.data(), encCoins.size(), ACL_MEMCPY_HOST_TO_DEVICE) ==
            ACL_SUCCESS,
        "upload encaps coins");
    RunKemOps(param, batch, workspace, workspaceBytes, stream, bufs);
    std::vector<uint8_t> ss(ssBytes), ss2(ssBytes), pk(pkBytes), ct(ctBytes);
    CheckKemReference(param, batch, sizes, keyCoins, encCoins, bufs, ss, ss2, pk, ct);
    CheckKemTamper(param, batch, sizes, workspace, workspaceBytes, stream, bufs, ss, ss2, ct);
    CheckKemHashReject(param, batch, sizes, workspace, workspaceBytes, stream, bufs, pk);
    FreeKemBufs(bufs);
}
} // namespace

int main()
{
    aclrtStream stream = nullptr;
    const int beginRc = PqcTestAclBegin(&stream);
    if (beginRc != 0) {
        return beginRc;
    }
    const CannCryptoMlKemParam params[] = {CANN_CRYPTO_ML_KEM_512, CANN_CRYPTO_ML_KEM_768, CANN_CRYPTO_ML_KEM_1024};
    for (CannCryptoMlKemParam param : params) {
        uint64_t workspaceBytes = 0;
        PqcTestExpect(
            CannCryptoMlKemGetWorkspaceSize(param, 4, &workspaceBytes) == CANN_CRYPTO_SUCCESS, "workspace size");
        void* workspace = nullptr;
        PqcTestExpect(PqcTestAclAlloc(&workspace, workspaceBytes == 0 ? 32 : workspaceBytes), "workspace alloc");
        RunParam(param, 4, workspace, workspaceBytes, stream);
        PqcTestAclFree(workspace);
    }
    PqcTestAclEnd(stream);
    if (PqcTestFailureCount() != 0) {
        std::fprintf(stderr, "%d failures\n", PqcTestFailureCount());
        return 1;
    }
    std::printf("ml_kem_device PASS\n");
    return 0;
}
