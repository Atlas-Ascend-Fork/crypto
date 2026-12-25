/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

#include "ntt_fhe_internal.h"

namespace {

using namespace cann_crypto::ntt_fhe;

struct ExampleBuffers {
    void* dIn = nullptr;
    void* dNtt = nullptr;
    void* dOut = nullptr;
    void* dQ = nullptr;
    void* dMu = nullptr;
    void* dFwdR = nullptr;
    void* dInvR = nullptr;
};

void Check(int rc, const char* step)
{
    if (rc != 0) {
        std::cerr << step << " failed (" << rc << "): " << ascend_ntt_last_error() << "\n";
        std::exit(1);
    }
}

std::vector<uint32_t> BuildSampleInput(uint64_t batch, uint64_t n, const std::vector<uint32_t>& primes)
{
    const uint64_t limbs = primes.size();
    std::vector<uint32_t> input(batch * limbs * n);
    for (uint64_t b = 0; b < batch; ++b) {
        for (uint64_t l = 0; l < limbs; ++l) {
            if (primes[l] == 0U) {
                continue;
            }
            for (uint64_t i = 0; i < n; ++i) {
                input[(b * limbs + l) * n + i] = static_cast<uint32_t>((b * 131 + l * 17 + i * 7 + 3) % primes[l]);
            }
        }
    }
    return input;
}

ExampleBuffers AllocAndUpload(
    const std::vector<uint32_t>& input, const std::vector<uint32_t>& primes, const RootTables& tables)
{
    ExampleBuffers buf{};
    const size_t dataBytes = input.size() * sizeof(uint32_t);
    Check(ascend_ntt_alloc(&buf.dIn, dataBytes), "alloc dIn");
    Check(ascend_ntt_alloc(&buf.dNtt, dataBytes), "alloc dNtt");
    Check(ascend_ntt_alloc(&buf.dOut, dataBytes), "alloc dOut");
    Check(ascend_ntt_alloc(&buf.dQ, primes.size() * sizeof(uint32_t)), "alloc dQ");
    Check(ascend_ntt_alloc(&buf.dMu, tables.mu.size() * sizeof(uint64_t)), "alloc dMu");
    Check(ascend_ntt_alloc(&buf.dFwdR, tables.fwdRoots.size() * sizeof(uint32_t)), "alloc dFwdR");
    Check(ascend_ntt_alloc(&buf.dInvR, tables.invRoots.size() * sizeof(uint32_t)), "alloc dInvR");
    Check(ascend_ntt_copy(buf.dIn, input.data(), dataBytes, 1), "H2D input");
    Check(ascend_ntt_copy(buf.dQ, primes.data(), primes.size() * sizeof(uint32_t), 1), "H2D primes");
    Check(ascend_ntt_copy(buf.dMu, tables.mu.data(), tables.mu.size() * sizeof(uint64_t), 1), "H2D mu");
    Check(ascend_ntt_copy(buf.dFwdR, tables.fwdRoots.data(), tables.fwdRoots.size() * sizeof(uint32_t), 1), "H2D fwd");
    Check(ascend_ntt_copy(buf.dInvR, tables.invRoots.data(), tables.invRoots.size() * sizeof(uint32_t), 1), "H2D inv");
    return buf;
}

void FreeBuffers(const ExampleBuffers& buf)
{
    ascend_ntt_free(buf.dIn);
    ascend_ntt_free(buf.dNtt);
    ascend_ntt_free(buf.dOut);
    ascend_ntt_free(buf.dQ);
    ascend_ntt_free(buf.dMu);
    ascend_ntt_free(buf.dFwdR);
    ascend_ntt_free(buf.dInvR);
}

bool VerifyRoundtrip(const ExampleBuffers& buf, const std::vector<uint32_t>& input, uint64_t batch, uint64_t limbs)
{
    void* fwdPlan = nullptr;
    void* invPlan = nullptr;
    Check(
        ascend_matrix_ntt_plan_create(
            &fwdPlan, static_cast<const uint32_t*>(buf.dQ), static_cast<const uint64_t*>(buf.dMu),
            static_cast<const uint32_t*>(buf.dFwdR), limbs, 0),
        "create fwd plan");
    Check(
        ascend_matrix_ntt_plan_create(
            &invPlan, static_cast<const uint32_t*>(buf.dQ), static_cast<const uint64_t*>(buf.dMu),
            static_cast<const uint32_t*>(buf.dInvR), limbs, 1),
        "create inv plan");
    Check(
        ascend_matrix_ntt_run(
            fwdPlan, static_cast<const uint32_t*>(buf.dIn), static_cast<uint32_t*>(buf.dNtt), batch, limbs),
        "run fwd NTT");
    Check(
        ascend_matrix_ntt_run(
            invPlan, static_cast<const uint32_t*>(buf.dNtt), static_cast<uint32_t*>(buf.dOut), batch, limbs),
        "run inv INTT");
    std::vector<uint32_t> roundtrip(input.size());
    Check(ascend_ntt_copy(roundtrip.data(), buf.dOut, input.size() * sizeof(uint32_t), 2), "D2H roundtrip");
    Check(ascend_matrix_ntt_plan_destroy(fwdPlan), "destroy fwd plan");
    Check(ascend_matrix_ntt_plan_destroy(invPlan), "destroy inv plan");
    for (size_t i = 0; i < input.size(); ++i) {
        if (roundtrip[i] != input[i]) {
            std::cerr << "Round-trip mismatch at index " << i << ": got " << roundtrip[i] << ", expected " << input[i]
                      << "\n";
            return false;
        }
    }
    return true;
}

} // namespace

int main()
{
    Check(ascend_ntt_init(0), "ascend_ntt_init");
    constexpr uint64_t kN = 65536;
    constexpr uint64_t kBatch = 2;
    const std::vector<uint32_t> primes = {786433U, 31326209U, 1092616193U, 2147352577U};
    const uint64_t limbs = primes.size();
    RootTables tables;
    const char* err = nullptr;
    if (BuildRootTables(kN, primes, tables, &err) != Status::Success) {
        std::cerr << "BuildRootTables failed: " << (err ? err : "unknown") << "\n";
        return 1;
    }
    const auto input = BuildSampleInput(kBatch, kN, primes);
    const ExampleBuffers buf = AllocAndUpload(input, primes, tables);
    const bool ok = VerifyRoundtrip(buf, input, kBatch, limbs);
    FreeBuffers(buf);
    if (!ok) {
        return 1;
    }
    std::cout << "[OK] Ascend 31-bit negacyclic NTT/INTT example passed (N=" << kN << ", batch=" << kBatch
              << ", limbs=" << limbs << ", mode=" << (ascend_ntt_is_simulation() ? "HOST_SIM" : "ASCEND_NPU") << ").\n";
    return 0;
}
