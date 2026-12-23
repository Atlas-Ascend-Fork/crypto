/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "../../../sm4_internal.h"
#include "acl/acl.h"
#include "tiling/platform/platform_ascendc.h"

#include <array>
#include <cstdio>

using namespace cann_crypto::sm4;

namespace {
struct Scenario {
    aclError initError = ACL_SUCCESS;
    aclError launchError = ACL_SUCCESS;
    aclError syncError = ACL_SUCCESS;
    uint32_t cores = 40;
};

struct Model {
    Scenario faults{};
    std::array<char, 3> calls{};
    size_t count = 0;
    bool valid = true;

    void Record(char stage)
    {
        if (count == calls.size()) {
            valid = false;
            return;
        }
        calls[count++] = stage;
    }
} model;

bool CheckCase(
    const char* label, const Scenario& scenario, uint64_t bytes, Operation operation, const char* steps,
    int32_t expected)
{
    model = {};
    model.faults = scenario;
    CannCryptoSm4Batch batch{};
    int32_t status[2] = {23, 23};
    batch.batchSize = 2;
    batch.messageBytes = bytes;
    batch.status = status;
    const Job job{batch, static_cast<uint32_t>(bytes), operation, &model};
    const auto result = RunDevice(job);
    bool ok = result == expected && model.valid;
    for (size_t i = 0; i < model.calls.size(); ++i) {
        if (steps[i] == '\0') {
            ok = ok && model.count == i;
            break;
        }
        ok = ok && model.calls[i] == steps[i];
    }
    if (steps[0] == 'I' && scenario.initError == ACL_SUCCESS) {
        const int32_t expectedStatus =
            bytes == 0 || (scenario.launchError == ACL_SUCCESS && scenario.cores != 0) ? CANN_CRYPTO_SM4_SUCCESS : -1;
        ok = ok && status[0] == expectedStatus && status[1] == expectedStatus;
    } else {
        ok = ok && status[0] == 23 && status[1] == 23;
    }
    if (!ok) {
        std::fprintf(
            stderr, "%s: return=%d, calls=%.*s, statuses=%d,%d\n", label, result, static_cast<int>(model.count),
            model.calls.data(), status[0], status[1]);
    }
    return ok;
}
} // namespace

aclError aclrtMemsetAsync(void* dst, size_t capacity, int32_t value, size_t bytes, void* stream)
{
    model.Record('I');
    model.valid = model.valid && stream == &model && capacity == 2 * sizeof(int32_t) && bytes == capacity &&
                  (value == 0 || value == 0xff);
    if (model.faults.initError == ACL_SUCCESS) {
        auto* status = static_cast<int32_t*>(dst);
        status[0] = status[1] = value == 0 ? 0 : -1;
    }
    return model.faults.initError;
}

aclError aclrtSynchronizeStream(void* stream)
{
    model.Record('S');
    model.valid = model.valid && stream == &model;
    return model.faults.syncError;
}

platform_ascendc::PlatformAscendCManager* platform_ascendc::PlatformAscendCManager::GetInstance()
{
    static PlatformAscendCManager manager;
    return &manager;
}

uint32_t platform_ascendc::PlatformAscendCManager::GetCoreNumAiv() const { return model.faults.cores; }

aclError CannCryptoSm4PayloadLaunch(uint32_t cores, uint32_t lanes, const Job& job)
{
    model.Record('L');
    const auto expectedLanes = job.operation == Operation::CbcEncrypt ? 1U : 4U;
    model.valid = model.valid && lanes == expectedLanes && cores == 2 * lanes && job.stream == &model;
    if (model.faults.launchError == ACL_SUCCESS) {
        job.batch.status[0] = job.batch.status[1] = CANN_CRYPTO_SM4_SUCCESS;
    }
    return model.faults.launchError;
}

int main()
{
    constexpr auto success = CANN_CRYPTO_SM4_SUCCESS;
    constexpr auto failure = CANN_CRYPTO_SM4_RUNTIME_FAILURE;
    constexpr auto ctr = Operation::Ctr;
    const bool passed =
        CheckCase("successful parallel launch", {}, 1024, ctr, "ILS", success) &&
        CheckCase("successful serial feedback shards", {}, 1024, Operation::CbcEncrypt, "ILS", success) &&
        CheckCase("no payload", {}, 0, ctr, "IS", success) &&
        CheckCase("initialization failure", {41, 0, 0, 40}, 1024, ctr, "I", failure) &&
        CheckCase("launch failure with successful sync", {0, 42, 0, 40}, 1024, ctr, "ILS", failure) &&
        CheckCase("sync failure", {0, 0, 43, 40}, 1024, ctr, "ILS", failure) &&
        CheckCase("launch and sync failure", {0, 42, 43, 40}, 1024, ctr, "ILS", failure) &&
        CheckCase("no cores", {0, 0, 0, 0}, 1024, ctr, "IS", failure);
    if (passed) {
        std::puts("Eight SM4 runtime cases passed, including launch failure followed by successful sync");
    }
    return passed ? 0 : 1;
}
