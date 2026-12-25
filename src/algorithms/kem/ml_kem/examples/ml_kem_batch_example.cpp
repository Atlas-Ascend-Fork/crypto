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

#include "acl/acl.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
bool KemExampleAlloc(void** ptr, size_t bytes)
{
    const size_t request = bytes == 0 ? 32 : bytes;
    return aclrtMalloc(ptr, request, ACL_MEM_MALLOC_NORMAL_ONLY) == ACL_SUCCESS;
}

void KemExampleFill(std::vector<uint8_t>& data, uint8_t seed)
{
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<uint8_t>(seed + static_cast<uint8_t>(i));
    }
}

struct KemExampleBufs {
    void* workspace = nullptr;
    void* dKeyCoins = nullptr;
    void* dEncCoins = nullptr;
    void* dPk = nullptr;
    void* dSk = nullptr;
    void* dCt = nullptr;
    void* dSs = nullptr;
    void* dSs2 = nullptr;
};

bool AllocKemExample(
    KemExampleBufs& bufs, size_t workspaceBytes, size_t keyCoins, size_t encCoins, size_t pkBytes, size_t skBytes,
    size_t ctBytes, size_t ssBytes)
{
    return KemExampleAlloc(&bufs.workspace, workspaceBytes) && KemExampleAlloc(&bufs.dKeyCoins, keyCoins) &&
           KemExampleAlloc(&bufs.dEncCoins, encCoins) && KemExampleAlloc(&bufs.dPk, pkBytes) &&
           KemExampleAlloc(&bufs.dSk, skBytes) && KemExampleAlloc(&bufs.dCt, ctBytes) &&
           KemExampleAlloc(&bufs.dSs, ssBytes) && KemExampleAlloc(&bufs.dSs2, ssBytes);
}

void FreeKemExample(KemExampleBufs& bufs)
{
    void* ptrs[] = {bufs.workspace, bufs.dKeyCoins, bufs.dEncCoins, bufs.dPk, bufs.dSk, bufs.dCt, bufs.dSs, bufs.dSs2};
    for (void* ptr : ptrs) {
        if (ptr != nullptr) {
            aclrtFree(ptr);
        }
    }
}

bool RunKemExampleOps(
    CannCryptoMlKemParam param, uint32_t batch, KemExampleBufs& bufs, uint64_t workspaceBytes, aclrtStream stream,
    size_t ssBytes)
{
    int rc = CannCryptoMlKemKeyGen(
        param, static_cast<uint8_t*>(bufs.dPk), static_cast<uint8_t*>(bufs.dSk),
        static_cast<const uint8_t*>(bufs.dKeyCoins), batch, bufs.workspace, workspaceBytes, stream);
    rc |= CannCryptoMlKemEncaps(
        param, static_cast<uint8_t*>(bufs.dCt), static_cast<uint8_t*>(bufs.dSs), static_cast<const uint8_t*>(bufs.dPk),
        static_cast<const uint8_t*>(bufs.dEncCoins), batch, bufs.workspace, workspaceBytes, stream);
    rc |= CannCryptoMlKemDecaps(
        param, static_cast<uint8_t*>(bufs.dSs2), static_cast<const uint8_t*>(bufs.dSk),
        static_cast<const uint8_t*>(bufs.dCt), batch, bufs.workspace, workspaceBytes, stream);
    std::vector<uint8_t> ss(ssBytes);
    std::vector<uint8_t> ss2(ssBytes);
    aclrtMemcpy(ss.data(), ssBytes, bufs.dSs, ssBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(ss2.data(), ssBytes, bufs.dSs2, ssBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    return rc == CANN_CRYPTO_SUCCESS && std::memcmp(ss.data(), ss2.data(), ssBytes) == 0;
}

int RunKemExample(aclrtStream stream)
{
    const CannCryptoMlKemParam param = CANN_CRYPTO_ML_KEM_512;
    const uint32_t batch = 2;
    CannCryptoMlKemSizes sizes{};
    uint64_t workspaceBytes = 0;
    if (CannCryptoMlKemGetSizes(param, &sizes) != CANN_CRYPTO_SUCCESS ||
        CannCryptoMlKemGetWorkspaceSize(param, batch, &workspaceBytes) != CANN_CRYPTO_SUCCESS) {
        std::fprintf(stderr, "size query failed\n");
        return 1;
    }
    std::vector<uint8_t> keyCoins(static_cast<size_t>(batch) * sizes.keyGenCoinsBytes);
    std::vector<uint8_t> encCoins(static_cast<size_t>(batch) * sizes.encapsCoinsBytes);
    KemExampleFill(keyCoins, 3);
    KemExampleFill(encCoins, 9);
    const size_t pkBytes = static_cast<size_t>(batch) * sizes.publicKeyBytes;
    const size_t skBytes = static_cast<size_t>(batch) * sizes.secretKeyBytes;
    const size_t ctBytes = static_cast<size_t>(batch) * sizes.ciphertextBytes;
    const size_t ssBytes = static_cast<size_t>(batch) * sizes.sharedSecretBytes;
    KemExampleBufs bufs;
    if (!AllocKemExample(
            bufs, static_cast<size_t>(workspaceBytes), keyCoins.size(), encCoins.size(), pkBytes, skBytes, ctBytes,
            ssBytes)) {
        std::fprintf(stderr, "device alloc failed\n");
        FreeKemExample(bufs);
        return 1;
    }
    aclrtMemcpy(bufs.dKeyCoins, keyCoins.size(), keyCoins.data(), keyCoins.size(), ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(bufs.dEncCoins, encCoins.size(), encCoins.data(), encCoins.size(), ACL_MEMCPY_HOST_TO_DEVICE);
    const bool match = RunKemExampleOps(param, batch, bufs, workspaceBytes, stream, ssBytes);
    FreeKemExample(bufs);
    if (!match) {
        std::fprintf(stderr, "ml_kem batch example failed\n");
        return 1;
    }
    std::printf("ml_kem batch example PASS\n");
    return 0;
}
} // namespace

int main()
{
    if (aclInit(nullptr) != ACL_SUCCESS || aclrtSetDevice(0) != ACL_SUCCESS) {
        std::fprintf(stderr, "ACL init failed\n");
        return 2;
    }
    aclrtStream stream = nullptr;
    if (aclrtCreateStream(&stream) != ACL_SUCCESS) {
        std::fprintf(stderr, "stream create failed\n");
        return 2;
    }
    const int rc = RunKemExample(stream);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return rc;
}
