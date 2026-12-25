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
#include "pqc_test_acl.hpp"
#include "pqc_test_expect.hpp"
#include "pqc_test_kat.hpp"

#include <string>
#include <vector>

namespace {
CannCryptoMlDsaParam ParamOf(int value)
{
    if (value == 44) {
        return CANN_CRYPTO_ML_DSA_44;
    }
    if (value == 65) {
        return CANN_CRYPTO_ML_DSA_65;
    }
    return CANN_CRYPTO_ML_DSA_87;
}

void RunDsaKeygenCase(const PqcTestKatCase& c, CannCryptoMlDsaParam param, aclrtStream stream)
{
    std::vector<uint8_t> seed, pk, sk;
    PqcTestExpect(
        PqcTestParseHex(c.fields.at("SEED"), seed) && PqcTestParseHex(c.fields.at("PK"), pk) &&
            PqcTestParseHex(c.fields.at("SK"), sk),
        "parse keygen");
    uint64_t workspaceBytes = 0;
    PqcTestExpect(CannCryptoMlDsaGetWorkspaceSize(param, 1, 0, 0, &workspaceBytes) == CANN_CRYPTO_SUCCESS, "workspace");
    void *workspace = nullptr, *dSeed = nullptr, *dPk = nullptr, *dSk = nullptr;
    PqcTestExpect(
        PqcTestAclAlloc(&workspace, static_cast<size_t>(workspaceBytes)) && PqcTestAclAlloc(&dSeed, seed.size()) &&
            PqcTestAclAlloc(&dPk, pk.size()) && PqcTestAclAlloc(&dSk, sk.size()),
        "alloc keygen");
    PqcTestExpect(PqcTestAclUpload(dSeed, seed), "upload seed");
    const int32_t rc = CannCryptoMlDsaKeyGen(
        param, static_cast<uint8_t*>(dPk), static_cast<uint8_t*>(dSk), static_cast<const uint8_t*>(dSeed), 1, workspace,
        workspaceBytes, stream);
    std::vector<uint8_t> gotPk(pk.size()), gotSk(sk.size());
    PqcTestExpect(
        rc == CANN_CRYPTO_SUCCESS && PqcTestAclDownload(gotPk, dPk) && PqcTestAclDownload(gotSk, dSk), "keygen run");
    PqcTestExpect(gotPk == pk && gotSk == sk, "keygen matches ACVP tc " + std::to_string(c.tcId));
    PqcTestAclFree(workspace);
    PqcTestAclFree(dSeed);
    PqcTestAclFree(dPk);
    PqcTestAclFree(dSk);
}

void RunDsaSignCase(const PqcTestKatCase& c, CannCryptoMlDsaParam param, aclrtStream stream)
{
    std::vector<uint8_t> sk, msg, ctx, sig, rnd;
    PqcTestExpect(
        PqcTestParseHex(c.fields.at("SK"), sk) && PqcTestParseHex(c.fields.at("MSG"), msg) &&
            PqcTestParseHex(c.fields.at("CTX"), ctx) && PqcTestParseHex(c.fields.at("RND"), rnd) &&
            PqcTestParseHex(c.fields.at("SIG"), sig),
        "parse sign");
    uint64_t workspaceBytes = 0;
    PqcTestExpect(
        CannCryptoMlDsaGetWorkspaceSize(
            param, 1, static_cast<uint32_t>(msg.size()), static_cast<uint32_t>(ctx.size()), &workspaceBytes) ==
            CANN_CRYPTO_SUCCESS,
        "workspace");
    void *workspace = nullptr, *dSk = nullptr, *dMsg = nullptr, *dCtx = nullptr, *dSig = nullptr, *dRnd = nullptr;
    PqcTestExpect(
        PqcTestAclAlloc(&workspace, static_cast<size_t>(workspaceBytes)) && PqcTestAclAlloc(&dSk, sk.size()) &&
            PqcTestAclAlloc(&dMsg, msg.size()) && PqcTestAclAlloc(&dCtx, ctx.size()) &&
            PqcTestAclAlloc(&dSig, sig.size()) && PqcTestAclAlloc(&dRnd, rnd.size()),
        "alloc sign");
    PqcTestExpect(
        PqcTestAclUpload(dSk, sk) && PqcTestAclUpload(dMsg, msg) && PqcTestAclUpload(dCtx, ctx) &&
            PqcTestAclUpload(dRnd, rnd),
        "upload sign");
    const int32_t rc = CannCryptoMlDsaSign(
        param, static_cast<uint8_t*>(dSig), msg.empty() ? nullptr : static_cast<const uint8_t*>(dMsg),
        static_cast<uint32_t>(msg.size()), ctx.empty() ? nullptr : static_cast<const uint8_t*>(dCtx),
        static_cast<uint32_t>(ctx.size()), static_cast<const uint8_t*>(dSk), static_cast<const uint8_t*>(dRnd), 1,
        workspace, workspaceBytes, stream);
    std::vector<uint8_t> gotSig(sig.size());
    PqcTestExpect(rc == CANN_CRYPTO_SUCCESS && PqcTestAclDownload(gotSig, dSig), "sign run");
    PqcTestExpect(gotSig == sig, "sign matches ACVP tc " + std::to_string(c.tcId));
    PqcTestAclFree(workspace);
    PqcTestAclFree(dSk);
    PqcTestAclFree(dMsg);
    PqcTestAclFree(dCtx);
    PqcTestAclFree(dSig);
    PqcTestAclFree(dRnd);
}

void RunDsaVerifyCase(const PqcTestKatCase& c, CannCryptoMlDsaParam param, aclrtStream stream)
{
    std::vector<uint8_t> pk, msg, ctx, sig;
    PqcTestExpect(
        PqcTestParseHex(c.fields.at("PK"), pk) && PqcTestParseHex(c.fields.at("MSG"), msg) &&
            PqcTestParseHex(c.fields.at("CTX"), ctx) && PqcTestParseHex(c.fields.at("SIG"), sig),
        "parse verify");
    const bool expectPass = c.fields.at("PASS") == "1";
    uint64_t workspaceBytes = 0;
    PqcTestExpect(
        CannCryptoMlDsaGetWorkspaceSize(
            param, 1, static_cast<uint32_t>(msg.size()), static_cast<uint32_t>(ctx.size()), &workspaceBytes) ==
            CANN_CRYPTO_SUCCESS,
        "workspace");
    void *workspace = nullptr, *dPk = nullptr, *dMsg = nullptr, *dCtx = nullptr, *dSig = nullptr, *dStatus = nullptr;
    PqcTestExpect(
        PqcTestAclAlloc(&workspace, static_cast<size_t>(workspaceBytes)) && PqcTestAclAlloc(&dPk, pk.size()) &&
            PqcTestAclAlloc(&dMsg, msg.size()) && PqcTestAclAlloc(&dCtx, ctx.size()) &&
            PqcTestAclAlloc(&dSig, sig.size()) && PqcTestAclAlloc(&dStatus, sizeof(int32_t)),
        "alloc verify");
    PqcTestExpect(
        PqcTestAclUpload(dPk, pk) && PqcTestAclUpload(dMsg, msg) && PqcTestAclUpload(dCtx, ctx) &&
            PqcTestAclUpload(dSig, sig),
        "upload verify");
    const int32_t rc = CannCryptoMlDsaVerify(
        param, static_cast<int32_t*>(dStatus), msg.empty() ? nullptr : static_cast<const uint8_t*>(dMsg),
        static_cast<uint32_t>(msg.size()), ctx.empty() ? nullptr : static_cast<const uint8_t*>(dCtx),
        static_cast<uint32_t>(ctx.size()), static_cast<const uint8_t*>(dPk), static_cast<const uint8_t*>(dSig), 1,
        workspace, workspaceBytes, stream);
    int32_t status = -1;
    PqcTestExpect(
        rc == CANN_CRYPTO_SUCCESS &&
            aclrtMemcpy(&status, sizeof(status), dStatus, sizeof(status), ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS,
        "verify run");
    PqcTestExpect((status == 0) == expectPass, "verify matches ACVP tc " + std::to_string(c.tcId));
    PqcTestAclFree(workspace);
    PqcTestAclFree(dPk);
    PqcTestAclFree(dMsg);
    PqcTestAclFree(dCtx);
    PqcTestAclFree(dSig);
    PqcTestAclFree(dStatus);
}

void RunDsaOneCase(const PqcTestKatCase& c, aclrtStream stream)
{
    const CannCryptoMlDsaParam param = ParamOf(c.param);
    CannCryptoMlDsaSizes sizes{};
    PqcTestExpect(CannCryptoMlDsaGetSizes(param, &sizes) == CANN_CRYPTO_SUCCESS, "sizes");
    if (c.op == "keygen") {
        RunDsaKeygenCase(c, param, stream);
    } else if (c.op == "sign") {
        RunDsaSignCase(c, param, stream);
    } else if (c.op == "verify") {
        RunDsaVerifyCase(c, param, stream);
    } else {
        PqcTestExpect(false, "unknown case " + c.op);
    }
}
} // namespace

int main(int argc, char** argv)
{
    const char* asset = argc > 1 ? argv[1] : ML_DSA_KAT_ASSET;
    const auto cases = PqcTestLoadKatCases(asset, true);
    if (cases.empty()) {
        std::fprintf(stderr, "no KAT cases in %s\n", asset);
        return 2;
    }
    aclrtStream stream = nullptr;
    if (aclInit(nullptr) != ACL_SUCCESS || aclrtSetDevice(0) != ACL_SUCCESS) {
        return 2;
    }
    if (aclrtCreateStream(&stream) != ACL_SUCCESS) {
        return 2;
    }
    for (const PqcTestKatCase& c : cases) {
        RunDsaOneCase(c, stream);
    }
    (void)aclrtDestroyStream(stream);
    (void)aclrtResetDevice(0);
    (void)aclFinalize();
    if (PqcTestFailureCount() != 0) {
        std::fprintf(stderr, "%d failures\n", PqcTestFailureCount());
        return 1;
    }
    std::printf("ml_dsa_kat PASS cases=%zu\n", cases.size());
    return 0;
}
