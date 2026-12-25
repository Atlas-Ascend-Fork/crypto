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
#include "ml_kem_launch.h"
#include "ml_kem_params.h"
#include "mlkem_encaps_noise_tiling.hpp"
#include "mlkem_flow_tiling.hpp"
#include "pqc_test_expect.hpp"

#include <cstring>
#include <vector>

namespace {
void CheckSizes()
{
    CannCryptoMlKemSizes s512{};
    CannCryptoMlKemSizes s768{};
    CannCryptoMlKemSizes s1024{};
    PqcTestExpect(CannCryptoMlKemGetSizes(CANN_CRYPTO_ML_KEM_512, &s512) == CANN_CRYPTO_SUCCESS, "sizes 512");
    PqcTestExpect(CannCryptoMlKemGetSizes(CANN_CRYPTO_ML_KEM_768, &s768) == CANN_CRYPTO_SUCCESS, "sizes 768");
    PqcTestExpect(CannCryptoMlKemGetSizes(CANN_CRYPTO_ML_KEM_1024, &s1024) == CANN_CRYPTO_SUCCESS, "sizes 1024");
    PqcTestExpect(
        s512.publicKeyBytes == 800 && s512.secretKeyBytes == 1632 && s512.ciphertextBytes == 768, "FIPS 203 512");
    PqcTestExpect(s768.publicKeyBytes == 1184 && s768.ciphertextBytes == 1088, "FIPS 203 768");
    PqcTestExpect(
        s1024.publicKeyBytes == 1568 && s1024.secretKeyBytes == 3168 && s1024.ciphertextBytes == 1568, "FIPS 203 1024");
    PqcTestExpect(
        CannCryptoMlKemGetSizes(static_cast<CannCryptoMlKemParam>(256), &s512) == CANN_CRYPTO_ERROR_INVALID_PARAM,
        "reject unknown param");
}

void CheckTiling()
{
    PqcTestExpect(pqc_mlkem_flow::PublicKeyBytes(512) == 800, "tiling pk 512");
    PqcTestExpect(pqc_mlkem_flow::MatrixStride(1024) == 16384, "matrix stride 1024");
    PqcTestExpect(pqc_mlkem_flow::InputStride(768, 1) == 64 + 1184, "encaps input stride");
    PqcTestExpect(sizeof(PqcMlkemFlowTiling) == 16, "flow tiling ABI");

    PqcMlkemEncapsNoiseTiling noise{};
    PqcTestExpect(pqc_mlkem_encnoise::Make(768, 56, 56, 4, noise), "encaps noise tiling");
    PqcTestExpect(noise.k == 3 && noise.rawPer == 4 && noise.totalBytes > 0, "encaps noise layout");
    PqcTestExpect(pqc_mlkem_encnoise::Valid(noise), "encaps noise valid");
}

void CheckPlans()
{
    CannCryptoMlKemLaunchPlan plan{};
    PqcTestExpect(
        CannCryptoMlKemBuildLaunchPlan(CANN_CRYPTO_ML_KEM_768, CANN_CRYPTO_ML_KEM_OP_KEYGEN, 56, 56, &plan) ==
            CANN_CRYPTO_SUCCESS,
        "keygen plan");
    PqcTestExpect(plan.tiling.blocks == 56 && plan.stepCount == 2, "keygen blocks/steps");
    PqcTestExpect(std::strcmp(plan.steps[0].kernelName, "mlkem_matrix_batch") == 0, "keygen first kernel");

    PqcTestExpect(
        CannCryptoMlKemBuildLaunchPlan(CANN_CRYPTO_ML_KEM_1024, CANN_CRYPTO_ML_KEM_OP_ENCAPS, 8, 56, &plan) ==
            CANN_CRYPTO_SUCCESS,
        "encaps plan");
    PqcTestExpect(plan.tiling.blocks == 8 && plan.stepCount == 5, "encaps uses min(batch,aiv)");
    PqcTestExpect(std::strcmp(plan.steps[4].kernelName, "mlkem_encaps_noise_main") == 0, "encaps main kernel");

    PqcTestExpect(
        CannCryptoMlKemBuildLaunchPlan(CANN_CRYPTO_ML_KEM_512, CANN_CRYPTO_ML_KEM_OP_DECAPS, 100, 56, &plan) ==
            CANN_CRYPTO_SUCCESS,
        "decaps plan");
    PqcTestExpect(
        plan.stepCount == 3 && std::strcmp(plan.steps[0].kernelName, "mlkem_decaps_decrypt") == 0, "decaps sequence");
}

void CheckStubLaunches(uint64_t workspace)
{
    CannCryptoMlKemSizes s768{};
    PqcTestExpect(CannCryptoMlKemGetSizes(CANN_CRYPTO_ML_KEM_768, &s768) == CANN_CRYPTO_SUCCESS, "sizes 768 stub");
    std::vector<uint8_t> pk(s768.publicKeyBytes * 4);
    std::vector<uint8_t> sk(s768.secretKeyBytes * 4);
    std::vector<uint8_t> coins(64 * 4);
    std::vector<uint8_t> ct(s768.ciphertextBytes * 4);
    std::vector<uint8_t> ss(32 * 4);
    std::vector<uint8_t> ws(static_cast<size_t>(workspace));
    int streamToken = 1;

    CannCryptoMlKemResetLaunchLog();
    PqcTestExpect(
        CannCryptoMlKemKeyGen(
            CANN_CRYPTO_ML_KEM_768, pk.data(), sk.data(), coins.data(), 4, ws.data(), workspace, &streamToken) ==
            CANN_CRYPTO_SUCCESS,
        "stub keygen");
    PqcTestExpect(CannCryptoMlKemLaunchLogCount() == 2, "stub keygen launches");

    CannCryptoMlKemResetLaunchLog();
    PqcTestExpect(
        CannCryptoMlKemEncaps(
            CANN_CRYPTO_ML_KEM_768, ct.data(), ss.data(), pk.data(), coins.data(), 4, ws.data(), workspace,
            &streamToken) == CANN_CRYPTO_SUCCESS,
        "stub encaps");
    PqcTestExpect(CannCryptoMlKemLaunchLogCount() == 5, "stub encaps launches");

    CannCryptoMlKemResetLaunchLog();
    PqcTestExpect(
        CannCryptoMlKemDecaps(
            CANN_CRYPTO_ML_KEM_768, ss.data(), sk.data(), ct.data(), 4, ws.data(), workspace, &streamToken) ==
            CANN_CRYPTO_SUCCESS,
        "stub decaps");
    PqcTestExpect(CannCryptoMlKemLaunchLogCount() == 3, "stub decaps launches");
}

void CheckRejects(uint64_t workspace)
{
    CannCryptoMlKemSizes s768{};
    PqcTestExpect(CannCryptoMlKemGetSizes(CANN_CRYPTO_ML_KEM_768, &s768) == CANN_CRYPTO_SUCCESS, "sizes 768 reject");
    std::vector<uint8_t> pk(s768.publicKeyBytes * 4);
    std::vector<uint8_t> sk(s768.secretKeyBytes * 4);
    std::vector<uint8_t> coins(64 * 4);
    std::vector<uint8_t> ws(static_cast<size_t>(workspace));
    int streamToken = 1;
    PqcTestExpect(
        CannCryptoMlKemKeyGen(
            CANN_CRYPTO_ML_KEM_768, pk.data(), pk.data(), coins.data(), 4, ws.data(), workspace, &streamToken) ==
            CANN_CRYPTO_ERROR_BUFFER_OVERLAP,
        "overlap rejected");
    PqcTestExpect(
        CannCryptoMlKemKeyGen(
            CANN_CRYPTO_ML_KEM_768, nullptr, sk.data(), coins.data(), 4, ws.data(), workspace, &streamToken) ==
            CANN_CRYPTO_ERROR_INVALID_PARAM,
        "null pk rejected");
    PqcTestExpect(
        CannCryptoMlKemKeyGen(
            CANN_CRYPTO_ML_KEM_768, pk.data(), sk.data(), coins.data(), 0, ws.data(), workspace, &streamToken) ==
            CANN_CRYPTO_ERROR_INVALID_PARAM,
        "zero batch rejected");
    PqcTestExpect(
        CannCryptoMlKemKeyGen(
            CANN_CRYPTO_ML_KEM_768, pk.data(), sk.data(), coins.data(), 4, ws.data(), 16, &streamToken) ==
            CANN_CRYPTO_ERROR_INVALID_SIZE,
        "short workspace rejected");
}
} // namespace

int main()
{
    CheckSizes();
    CheckTiling();
    CheckPlans();
    uint64_t workspace = 0;
    PqcTestExpect(
        CannCryptoMlKemGetWorkspaceSize(CANN_CRYPTO_ML_KEM_768, 16, &workspace) == CANN_CRYPTO_SUCCESS, "workspace");
    PqcTestExpect(workspace > 0, "workspace nonzero");
    CheckStubLaunches(workspace);
    CheckRejects(workspace);

    if (PqcTestFailureCount() != 0) {
        std::fprintf(stderr, "%d ML-KEM host checks failed\n", PqcTestFailureCount());
        return 1;
    }
    std::printf("ML-KEM host UT passed\n");
    return 0;
}
