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
#include "pqc_test_acl.hpp"
#include "pqc_test_expect.hpp"
#include "pqc_test_kat.hpp"

#include <string>
#include <vector>

namespace {
CannCryptoMlKemParam ParamOf(int value)
{
    if (value == 512) {
        return CANN_CRYPTO_ML_KEM_512;
    }
    if (value == 768) {
        return CANN_CRYPTO_ML_KEM_768;
    }
    return CANN_CRYPTO_ML_KEM_1024;
}

void RunKeygenCase(
    const PqcTestKatCase& c, CannCryptoMlKemParam param, void* workspace, uint64_t workspaceBytes, aclrtStream stream)
{
    std::vector<uint8_t> d, z, ek, dk, coins(64);
    PqcTestExpect(
        PqcTestParseHex(c.fields.at("D"), d) && PqcTestParseHex(c.fields.at("Z"), z) &&
            PqcTestParseHex(c.fields.at("EK"), ek) && PqcTestParseHex(c.fields.at("DK"), dk),
        "parse keygen");
    coins.assign(d.begin(), d.end());
    coins.insert(coins.end(), z.begin(), z.end());
    void *dCoins = nullptr, *dPk = nullptr, *dSk = nullptr;
    PqcTestExpect(
        PqcTestAclAlloc(&dCoins, coins.size()) && PqcTestAclAlloc(&dPk, ek.size()) && PqcTestAclAlloc(&dSk, dk.size()),
        "alloc keygen");
    PqcTestExpect(PqcTestAclUpload(dCoins, coins), "upload coins");
    const int32_t rc = CannCryptoMlKemKeyGen(
        param, static_cast<uint8_t*>(dPk), static_cast<uint8_t*>(dSk), static_cast<const uint8_t*>(dCoins), 1,
        workspace, workspaceBytes, stream);
    std::vector<uint8_t> gotPk(ek.size()), gotSk(dk.size());
    PqcTestExpect(
        rc == CANN_CRYPTO_SUCCESS && PqcTestAclDownload(gotPk, dPk) && PqcTestAclDownload(gotSk, dSk), "keygen run");
    PqcTestExpect(gotPk == ek && gotSk == dk, "keygen matches ACVP tc " + std::to_string(c.tcId));
    PqcTestAclFree(dCoins);
    PqcTestAclFree(dPk);
    PqcTestAclFree(dSk);
}

void RunEncapsCase(
    const PqcTestKatCase& c, CannCryptoMlKemParam param, void* workspace, uint64_t workspaceBytes, aclrtStream stream)
{
    std::vector<uint8_t> ek, m, ct, ss;
    PqcTestExpect(
        PqcTestParseHex(c.fields.at("EK"), ek) && PqcTestParseHex(c.fields.at("M"), m) &&
            PqcTestParseHex(c.fields.at("C"), ct) && PqcTestParseHex(c.fields.at("K"), ss),
        "parse encaps");
    void *dEk = nullptr, *dM = nullptr, *dCt = nullptr, *dSs = nullptr;
    PqcTestExpect(
        PqcTestAclAlloc(&dEk, ek.size()) && PqcTestAclAlloc(&dM, m.size()) && PqcTestAclAlloc(&dCt, ct.size()) &&
            PqcTestAclAlloc(&dSs, ss.size()),
        "alloc encaps");
    PqcTestExpect(PqcTestAclUpload(dEk, ek) && PqcTestAclUpload(dM, m), "upload encaps");
    const int32_t rc = CannCryptoMlKemEncaps(
        param, static_cast<uint8_t*>(dCt), static_cast<uint8_t*>(dSs), static_cast<const uint8_t*>(dEk),
        static_cast<const uint8_t*>(dM), 1, workspace, workspaceBytes, stream);
    std::vector<uint8_t> gotCt(ct.size()), gotSs(ss.size());
    PqcTestExpect(
        rc == CANN_CRYPTO_SUCCESS && PqcTestAclDownload(gotCt, dCt) && PqcTestAclDownload(gotSs, dSs), "encaps run");
    PqcTestExpect(gotCt == ct && gotSs == ss, "encaps matches ACVP tc " + std::to_string(c.tcId));
    PqcTestAclFree(dEk);
    PqcTestAclFree(dM);
    PqcTestAclFree(dCt);
    PqcTestAclFree(dSs);
}

void RunDecapsCase(
    const PqcTestKatCase& c, CannCryptoMlKemParam param, void* workspace, uint64_t workspaceBytes, aclrtStream stream)
{
    std::vector<uint8_t> dk, ct, ss;
    PqcTestExpect(
        PqcTestParseHex(c.fields.at("DK"), dk) && PqcTestParseHex(c.fields.at("C"), ct) &&
            PqcTestParseHex(c.fields.at("K"), ss),
        "parse decaps");
    void *dDk = nullptr, *dCt = nullptr, *dSs = nullptr;
    PqcTestExpect(
        PqcTestAclAlloc(&dDk, dk.size()) && PqcTestAclAlloc(&dCt, ct.size()) && PqcTestAclAlloc(&dSs, ss.size()),
        "alloc decaps");
    PqcTestExpect(PqcTestAclUpload(dDk, dk) && PqcTestAclUpload(dCt, ct), "upload decaps");
    const int32_t rc = CannCryptoMlKemDecaps(
        param, static_cast<uint8_t*>(dSs), static_cast<const uint8_t*>(dDk), static_cast<const uint8_t*>(dCt), 1,
        workspace, workspaceBytes, stream);
    std::vector<uint8_t> gotSs(ss.size());
    PqcTestExpect(rc == CANN_CRYPTO_SUCCESS && PqcTestAclDownload(gotSs, dSs), "decaps run");
    PqcTestExpect(gotSs == ss, "decaps matches ACVP tc " + std::to_string(c.tcId));
    PqcTestAclFree(dDk);
    PqcTestAclFree(dCt);
    PqcTestAclFree(dSs);
}

void RunOneCase(const PqcTestKatCase& c, aclrtStream stream)
{
    const CannCryptoMlKemParam param = ParamOf(c.param);
    CannCryptoMlKemSizes sizes{};
    uint64_t workspaceBytes = 0;
    PqcTestExpect(CannCryptoMlKemGetSizes(param, &sizes) == CANN_CRYPTO_SUCCESS, "sizes");
    PqcTestExpect(CannCryptoMlKemGetWorkspaceSize(param, 1, &workspaceBytes) == CANN_CRYPTO_SUCCESS, "workspace");
    void* workspace = nullptr;
    PqcTestExpect(PqcTestAclAlloc(&workspace, static_cast<size_t>(workspaceBytes)), "workspace alloc");
    if (c.op == "keygen") {
        RunKeygenCase(c, param, workspace, workspaceBytes, stream);
    } else if (c.op == "encaps") {
        RunEncapsCase(c, param, workspace, workspaceBytes, stream);
    } else if (c.op == "decaps") {
        RunDecapsCase(c, param, workspace, workspaceBytes, stream);
    } else {
        PqcTestExpect(false, "unknown case " + c.op);
    }
    PqcTestAclFree(workspace);
}
} // namespace

int main(int argc, char** argv)
{
    const char* asset = argc > 1 ? argv[1] : ML_KEM_KAT_ASSET;
    const auto cases = PqcTestLoadKatCases(asset, false);
    if (cases.empty()) {
        std::fprintf(stderr, "no KAT cases in %s\n", asset);
        return 2;
    }
    aclrtStream stream = nullptr;
    const int beginRc = PqcTestAclBegin(&stream);
    if (beginRc != 0) {
        return beginRc;
    }
    for (const PqcTestKatCase& c : cases) {
        RunOneCase(c, stream);
    }
    PqcTestAclEnd(stream);
    if (PqcTestFailureCount() != 0) {
        std::fprintf(stderr, "%d failures\n", PqcTestFailureCount());
        return 1;
    }
    std::printf("ml_kem_kat PASS cases=%zu\n", cases.size());
    return 0;
}
