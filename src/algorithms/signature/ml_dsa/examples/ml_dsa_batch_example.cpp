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

#include "acl/acl.h"

#include <cstdint>
#include <cstdio>
#include <vector>

namespace {
bool DsaExampleAlloc(void** out, size_t nbytes)
{
    size_t request = nbytes;
    if (request == 0) {
        request = 32;
    }
    return aclrtMalloc(out, request, ACL_MEM_MALLOC_NORMAL_ONLY) == ACL_SUCCESS;
}

void DsaExampleFill(std::vector<uint8_t>& buf, uint8_t seed)
{
    uint8_t value = seed;
    for (size_t i = 0; i < buf.size(); ++i) {
        buf[i] = value;
        value = static_cast<uint8_t>(value + 1);
    }
}

struct DsaExampleBufs {
    void* workspace = nullptr;
    void* dSeeds = nullptr;
    void* dPk = nullptr;
    void* dSk = nullptr;
    void* dMsg = nullptr;
    void* dRnd = nullptr;
    void* dSig = nullptr;
    void* dStatus = nullptr;
};

bool AllocDsaExample(
    DsaExampleBufs& bufs, uint32_t batch, size_t workspaceBytes, const CannCryptoMlDsaSizes& sizes, size_t seedBytes,
    size_t msgBytes, size_t rndBytes)
{
    return DsaExampleAlloc(&bufs.workspace, workspaceBytes) && DsaExampleAlloc(&bufs.dSeeds, seedBytes) &&
           DsaExampleAlloc(&bufs.dPk, static_cast<size_t>(batch) * sizes.publicKeyBytes) &&
           DsaExampleAlloc(&bufs.dSk, static_cast<size_t>(batch) * sizes.secretKeyBytes) &&
           DsaExampleAlloc(&bufs.dMsg, msgBytes) && DsaExampleAlloc(&bufs.dRnd, rndBytes) &&
           DsaExampleAlloc(&bufs.dSig, static_cast<size_t>(batch) * sizes.signatureBytes) &&
           DsaExampleAlloc(&bufs.dStatus, static_cast<size_t>(batch) * sizeof(int32_t));
}

void FreeDsaExample(DsaExampleBufs& bufs)
{
    void* items[] = {bufs.workspace, bufs.dSeeds, bufs.dPk, bufs.dSk, bufs.dMsg, bufs.dRnd, bufs.dSig, bufs.dStatus};
    for (void* item : items) {
        if (item != nullptr) {
            aclrtFree(item);
        }
    }
}

bool RunDsaExampleOps(
    CannCryptoMlDsaParam param, uint32_t batch, uint32_t messageBytes, uint64_t workspaceBytes, aclrtStream stream,
    DsaExampleBufs& bufs)
{
    int rc = CannCryptoMlDsaKeyGen(
        param, static_cast<uint8_t*>(bufs.dPk), static_cast<uint8_t*>(bufs.dSk),
        static_cast<const uint8_t*>(bufs.dSeeds), batch, bufs.workspace, workspaceBytes, stream);
    rc |= CannCryptoMlDsaSign(
        param, static_cast<uint8_t*>(bufs.dSig), static_cast<const uint8_t*>(bufs.dMsg), messageBytes, nullptr, 0,
        static_cast<const uint8_t*>(bufs.dSk), static_cast<const uint8_t*>(bufs.dRnd), batch, bufs.workspace,
        workspaceBytes, stream);
    rc |= CannCryptoMlDsaVerify(
        param, static_cast<int32_t*>(bufs.dStatus), static_cast<const uint8_t*>(bufs.dMsg), messageBytes, nullptr, 0,
        static_cast<const uint8_t*>(bufs.dPk), static_cast<const uint8_t*>(bufs.dSig), batch, bufs.workspace,
        workspaceBytes, stream);
    std::vector<int32_t> status(batch, -1);
    aclrtMemcpy(
        status.data(), status.size() * sizeof(int32_t), bufs.dStatus, status.size() * sizeof(int32_t),
        ACL_MEMCPY_DEVICE_TO_HOST);
    bool accepted = rc == CANN_CRYPTO_SUCCESS;
    for (uint32_t i = 0; i < batch; ++i) {
        accepted = accepted && status[i] == 0;
    }
    return accepted;
}

int RunDsaExample(aclrtStream stream)
{
    const CannCryptoMlDsaParam param = CANN_CRYPTO_ML_DSA_44;
    const uint32_t batch = 2;
    const uint32_t messageBytes = 32;
    CannCryptoMlDsaSizes sizes{};
    uint64_t workspaceBytes = 0;
    if (CannCryptoMlDsaGetSizes(param, &sizes) != CANN_CRYPTO_SUCCESS ||
        CannCryptoMlDsaGetWorkspaceSize(param, batch, messageBytes, 0, &workspaceBytes) != CANN_CRYPTO_SUCCESS) {
        std::fprintf(stderr, "size query failed\n");
        return 1;
    }
    std::vector<uint8_t> seeds(static_cast<size_t>(batch) * sizes.seedBytes);
    std::vector<uint8_t> messages(static_cast<size_t>(batch) * messageBytes);
    std::vector<uint8_t> randomness(static_cast<size_t>(batch) * sizes.randomnessBytes);
    DsaExampleFill(seeds, 3);
    DsaExampleFill(messages, 9);
    DsaExampleFill(randomness, 21);
    DsaExampleBufs bufs;
    if (!AllocDsaExample(
            bufs, batch, static_cast<size_t>(workspaceBytes), sizes, seeds.size(), messages.size(),
            randomness.size())) {
        std::fprintf(stderr, "device alloc failed\n");
        FreeDsaExample(bufs);
        return 1;
    }
    aclrtMemcpy(bufs.dSeeds, seeds.size(), seeds.data(), seeds.size(), ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(bufs.dMsg, messages.size(), messages.data(), messages.size(), ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(bufs.dRnd, randomness.size(), randomness.data(), randomness.size(), ACL_MEMCPY_HOST_TO_DEVICE);
    const bool accepted = RunDsaExampleOps(param, batch, messageBytes, workspaceBytes, stream, bufs);
    FreeDsaExample(bufs);
    if (!accepted) {
        std::fprintf(stderr, "ml_dsa batch example failed\n");
        return 1;
    }
    std::printf("ml_dsa batch example PASS\n");
    return 0;
}
} // namespace

int main()
{
    if (aclInit(nullptr) != ACL_SUCCESS) {
        std::fprintf(stderr, "ACL init failed\n");
        return 2;
    }
    if (aclrtSetDevice(0) != ACL_SUCCESS) {
        std::fprintf(stderr, "ACL init failed\n");
        return 2;
    }
    aclrtStream stream = nullptr;
    if (aclrtCreateStream(&stream) != ACL_SUCCESS) {
        std::fprintf(stderr, "stream create failed\n");
        return 2;
    }
    const int rc = RunDsaExample(stream);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return rc;
}
