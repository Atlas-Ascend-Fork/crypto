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
#include "ml_dsa_launch.h"
#include "ml_dsa_params.h"
#include "mldsa_batch_tiling.hpp"
#include "pqc_test_expect.hpp"

#include <cstring>
#include <vector>

namespace {
void CheckDsaSizes()
{
    CannCryptoMlDsaSizes s44{};
    CannCryptoMlDsaSizes s65{};
    CannCryptoMlDsaSizes s87{};
    PqcTestExpect(CannCryptoMlDsaGetSizes(CANN_CRYPTO_ML_DSA_44, &s44) == CANN_CRYPTO_SUCCESS, "sizes 44");
    PqcTestExpect(CannCryptoMlDsaGetSizes(CANN_CRYPTO_ML_DSA_65, &s65) == CANN_CRYPTO_SUCCESS, "sizes 65");
    PqcTestExpect(CannCryptoMlDsaGetSizes(CANN_CRYPTO_ML_DSA_87, &s87) == CANN_CRYPTO_SUCCESS, "sizes 87");
    PqcTestExpect(
        s44.publicKeyBytes == 1312 && s44.secretKeyBytes == 2560 && s44.signatureBytes == 2420, "FIPS 204 44");
    PqcTestExpect(s65.publicKeyBytes == 1952 && s65.signatureBytes == 3309, "FIPS 204 65");
    PqcTestExpect(
        s87.publicKeyBytes == 2592 && s87.secretKeyBytes == 4896 && s87.signatureBytes == 4627, "FIPS 204 87");
    PqcTestExpect(
        CannCryptoMlDsaGetSizes(static_cast<CannCryptoMlDsaParam>(12), &s44) == CANN_CRYPTO_ERROR_INVALID_PARAM,
        "reject unknown param");
}

void CheckDsaShape()
{
    CannCryptoMlDsaShape shape{};
    PqcTestExpect(
        CannCryptoMlDsaFillShape(CANN_CRYPTO_ML_DSA_44, &shape) && shape.k == 4 && shape.tau == 39, "shape 44");
    PqcTestExpect(
        CannCryptoMlDsaFillShape(CANN_CRYPTO_ML_DSA_65, &shape) && shape.eta == 4 && shape.gamma2 == 261888,
        "shape 65");
    PqcTestExpect(sizeof(PqcMldsaFlowTiling) == 92, "flow tiling ABI");
    PqcTestExpect(ascend_pqc::kMldsaFlowWorkspaceBytes == 128 * 1024, "flow workspace");
}

void CheckDsaPlans()
{
    CannCryptoMlDsaLaunchPlan plan{};
    PqcTestExpect(
        CannCryptoMlDsaBuildLaunchPlan(CANN_CRYPTO_ML_DSA_65, CANN_CRYPTO_ML_DSA_OP_KEYGEN, 16, 0, 0, 56, &plan) ==
            CANN_CRYPTO_SUCCESS,
        "keygen plan");
    PqcTestExpect(
        plan.stepCount == 4 && std::strcmp(plan.steps[0].kernelName, "mldsa_keygen_noise_s2_batch") == 0,
        "keygen sequence");

    PqcTestExpect(
        CannCryptoMlDsaBuildLaunchPlan(CANN_CRYPTO_ML_DSA_44, CANN_CRYPTO_ML_DSA_OP_SIGN, 8, 64, 0, 56, &plan) ==
            CANN_CRYPTO_SUCCESS,
        "sign plan");
    PqcTestExpect(
        plan.flowTiling.operation == static_cast<int32_t>(ascend_pqc::MldsaFlowOperation::SignIndependent),
        "sign independent op");
    PqcTestExpect(plan.stepCount == 1 && plan.steps[0].blocks == 8, "small sign batch skips matrix");

    PqcTestExpect(
        CannCryptoMlDsaBuildLaunchPlan(CANN_CRYPTO_ML_DSA_87, CANN_CRYPTO_ML_DSA_OP_VERIFY, 64, 64, 0, 56, &plan) ==
            CANN_CRYPTO_SUCCESS,
        "verify plan");
    PqcTestExpect(
        plan.stepCount == 2 && std::strcmp(plan.steps[0].kernelName, "mldsa_matrix_batch") == 0,
        "large verify pre-expands matrix");
    PqcTestExpect(plan.steps[1].blocks == 64, "independent batch uses one block per request");
}

void CheckDsaStubLaunches(uint64_t workspace)
{
    CannCryptoMlDsaSizes s65{};
    PqcTestExpect(CannCryptoMlDsaGetSizes(CANN_CRYPTO_ML_DSA_65, &s65) == CANN_CRYPTO_SUCCESS, "sizes 65 stub");
    std::vector<uint8_t> pk(s65.publicKeyBytes * 4);
    std::vector<uint8_t> sk(s65.secretKeyBytes * 4);
    std::vector<uint8_t> seed(32 * 4);
    std::vector<uint8_t> msg(64 * 4);
    std::vector<uint8_t> rnd(32 * 4);
    std::vector<uint8_t> sig(s65.signatureBytes * 4);
    std::vector<int32_t> status(4);
    std::vector<uint8_t> ws(static_cast<size_t>(workspace));
    int streamToken = 1;

    CannCryptoMlDsaResetLaunchLog();
    PqcTestExpect(
        CannCryptoMlDsaKeyGen(
            CANN_CRYPTO_ML_DSA_65, pk.data(), sk.data(), seed.data(), 4, ws.data(), workspace, &streamToken) ==
            CANN_CRYPTO_SUCCESS,
        "stub keygen");
    PqcTestExpect(CannCryptoMlDsaLaunchLogCount() == 4, "stub keygen launches");

    CannCryptoMlDsaResetLaunchLog();
    PqcTestExpect(
        CannCryptoMlDsaSign(
            CANN_CRYPTO_ML_DSA_65, sig.data(), msg.data(), 64, nullptr, 0, sk.data(), rnd.data(), 4, ws.data(),
            workspace, &streamToken) == CANN_CRYPTO_SUCCESS,
        "stub sign");
    PqcTestExpect(CannCryptoMlDsaLaunchLogCount() == 1, "stub sign launches");

    CannCryptoMlDsaResetLaunchLog();
    PqcTestExpect(
        CannCryptoMlDsaVerify(
            CANN_CRYPTO_ML_DSA_65, status.data(), msg.data(), 64, nullptr, 0, pk.data(), sig.data(), 4, ws.data(),
            workspace, &streamToken) == CANN_CRYPTO_SUCCESS,
        "stub verify");
    PqcTestExpect(CannCryptoMlDsaLaunchLogCount() == 1, "stub verify launches");
}

void CheckDsaRejects(uint64_t workspace)
{
    CannCryptoMlDsaSizes s65{};
    PqcTestExpect(CannCryptoMlDsaGetSizes(CANN_CRYPTO_ML_DSA_65, &s65) == CANN_CRYPTO_SUCCESS, "sizes 65 reject");
    std::vector<uint8_t> pk(s65.publicKeyBytes * 4);
    std::vector<uint8_t> sk(s65.secretKeyBytes * 4);
    std::vector<uint8_t> seed(32 * 4);
    std::vector<uint8_t> msg(64 * 4);
    std::vector<uint8_t> rnd(32 * 4);
    std::vector<uint8_t> sig(s65.signatureBytes * 4);
    std::vector<int32_t> status(4);
    std::vector<uint8_t> ws(static_cast<size_t>(workspace));
    int streamToken = 1;
    PqcTestExpect(
        CannCryptoMlDsaKeyGen(
            CANN_CRYPTO_ML_DSA_65, pk.data(), pk.data(), seed.data(), 4, ws.data(), workspace, &streamToken) ==
            CANN_CRYPTO_ERROR_BUFFER_OVERLAP,
        "overlap rejected");
    PqcTestExpect(
        CannCryptoMlDsaSign(
            CANN_CRYPTO_ML_DSA_65, sig.data(), nullptr, 64, nullptr, 0, sk.data(), rnd.data(), 4, ws.data(), workspace,
            &streamToken) == CANN_CRYPTO_ERROR_INVALID_PARAM,
        "missing message rejected");
    PqcTestExpect(
        CannCryptoMlDsaVerify(
            CANN_CRYPTO_ML_DSA_65, status.data(), msg.data(), 64, nullptr, 0, pk.data(), sig.data(), 4, ws.data(), 32,
            &streamToken) == CANN_CRYPTO_ERROR_INVALID_SIZE,
        "short workspace rejected");
}
} // namespace

int main()
{
    CheckDsaSizes();
    CheckDsaShape();
    CheckDsaPlans();
    uint64_t workspace = 0;
    PqcTestExpect(
        CannCryptoMlDsaGetWorkspaceSize(CANN_CRYPTO_ML_DSA_65, 8, 64, 0, &workspace) == CANN_CRYPTO_SUCCESS,
        "workspace");
    PqcTestExpect(workspace >= 8ull * 128ull * 1024ull, "workspace covers flow buffers");
    CheckDsaStubLaunches(workspace);
    CheckDsaRejects(workspace);

    if (PqcTestFailureCount() != 0) {
        std::fprintf(stderr, "%d ML-DSA host checks failed\n", PqcTestFailureCount());
        return 1;
    }
    std::printf("ML-DSA host UT passed\n");
    return 0;
}
