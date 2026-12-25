/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "../ntt_fhe_test_ref.h"
#include "ntt_fhe_internal.h"

namespace {

using namespace cann_crypto::ntt_fhe;
using namespace cann_crypto::ntt_fhe::test_util;

void CheckRc(int rc, const char* what)
{
    if (rc != 0) {
        std::cerr << "[FAIL] " << what << " rc=" << rc << ": " << ascend_ntt_last_error() << "\n";
        std::exit(1);
    }
}

struct DevMem {
    void* ptr = nullptr;
    explicit DevMem(size_t bytes) { CheckRc(ascend_ntt_alloc(&ptr, bytes), "ascend_ntt_alloc"); }
    ~DevMem()
    {
        if (ptr) {
            ascend_ntt_free(ptr);
        }
    }
    template <typename T>
    void Upload(const std::vector<T>& src)
    {
        CheckRc(ascend_ntt_copy(ptr, src.data(), src.size() * sizeof(T), 1), "H2D");
    }
    template <typename T>
    void Download(std::vector<T>& dst) const
    {
        CheckRc(ascend_ntt_copy(dst.data(), ptr, dst.size() * sizeof(T), 2), "D2H");
    }
};

void AssertEqual(const std::vector<uint32_t>& actual, const std::vector<uint32_t>& expected, const std::string& tag)
{
    if (actual != expected) {
        for (size_t i = 0; i < std::min(actual.size(), expected.size()); ++i) {
            if (actual[i] != expected[i]) {
                std::cerr << "[FAIL] " << tag << " mismatch at " << i << ": got " << actual[i] << ", expected "
                          << expected[i] << "\n";
                break;
            }
        }
        std::exit(1);
    }
}

void VerifyStridedInttDevice(
    const std::vector<uint32_t>& expected, const std::vector<uint32_t>& input, const DevMem& dQ, const DevMem& dMu,
    const DevMem& dInvR, const DevMem& dInvS, uint32_t batch, uint32_t limbs, uint32_t n)
{
    const uint32_t inputLimbs = limbs + 2U;
    const auto strided = PackStridedInput(expected, batch, limbs, inputLimbs, n);
    DevMem dStridedIn(strided.size() * sizeof(uint32_t));
    DevMem dStridedOut(input.size() * sizeof(uint32_t));
    dStridedIn.Upload(strided);
    CheckRc(
        ascend_intt_from_u32(
            static_cast<const uint32_t*>(dStridedIn.ptr), static_cast<uint32_t*>(dStridedOut.ptr),
            static_cast<const uint32_t*>(dQ.ptr), static_cast<const uint64_t*>(dMu.ptr),
            static_cast<const uint32_t*>(dInvR.ptr), static_cast<const uint32_t*>(dInvS.ptr), batch, limbs, n,
            inputLimbs),
        "device strided INTT");
    std::vector<uint32_t> got(input.size());
    dStridedOut.Download(got);
    AssertEqual(got, input, "Device strided INTT N=" + std::to_string(n));
}

void TestButterflyDevice(uint32_t n, uint32_t batch, const std::vector<uint32_t>& primes, int optimized)
{
    const uint32_t limbs = static_cast<uint32_t>(primes.size());
    RootTables tables;
    if (BuildRootTables(n, primes, tables) != Status::Success) {
        std::cerr << "[FAIL] BuildRootTables\n";
        std::exit(1);
    }
    const auto input = MakeTestInput(batch, primes, n, 1000ULL + n + optimized, false);
    const auto expected = ReferenceNtt(input, primes, batch, n, false);

    DevMem dData(input.size() * sizeof(uint32_t));
    DevMem dQ(primes.size() * sizeof(uint32_t));
    DevMem dMu(tables.mu.size() * sizeof(uint64_t));
    DevMem dFwdR(tables.fwdRoots.size() * sizeof(uint32_t));
    DevMem dFwdS(tables.fwdShoup.size() * sizeof(uint32_t));
    DevMem dInvR(tables.invRoots.size() * sizeof(uint32_t));
    DevMem dInvS(tables.invShoup.size() * sizeof(uint32_t));
    dData.Upload(input);
    dQ.Upload(primes);
    dMu.Upload(tables.mu);
    dFwdR.Upload(tables.fwdRoots);
    dFwdS.Upload(tables.fwdShoup);
    dInvR.Upload(tables.invRoots);
    dInvS.Upload(tables.invShoup);

    CheckRc(
        ascend_ntt_u32(
            static_cast<uint32_t*>(dData.ptr), static_cast<const uint32_t*>(dQ.ptr),
            static_cast<const uint64_t*>(dMu.ptr), static_cast<const uint32_t*>(dFwdR.ptr),
            static_cast<const uint32_t*>(dFwdS.ptr), batch, limbs, n, 0, optimized),
        "device fwd NTT");
    std::vector<uint32_t> got(input.size());
    dData.Download(got);
    AssertEqual(got, expected, "Device NTT N=" + std::to_string(n) + " opt=" + std::to_string(optimized));

    CheckRc(
        ascend_ntt_u32(
            static_cast<uint32_t*>(dData.ptr), static_cast<const uint32_t*>(dQ.ptr),
            static_cast<const uint64_t*>(dMu.ptr), static_cast<const uint32_t*>(dInvR.ptr),
            static_cast<const uint32_t*>(dInvS.ptr), batch, limbs, n, 1, optimized),
        "device inv INTT");
    dData.Download(got);
    AssertEqual(got, input, "Device INTT(NTT(x)) N=" + std::to_string(n) + " opt=" + std::to_string(optimized));
    if (n >= 256U) {
        VerifyStridedInttDevice(expected, input, dQ, dMu, dInvR, dInvS, batch, limbs, n);
    }
    std::cout << "[PASS] Device Butterfly NTT/INTT N=" << n << " opt=" << optimized << "\n";
}

void RunCubeMatrixRoundtrip(
    const DevMem& dIn, const DevMem& dQ, const DevMem& dMu, const DevMem& dFwdR, const DevMem& dInvR,
    const std::vector<uint32_t>& input, const std::vector<uint32_t>& expected, uint32_t batch, uint32_t limbs)
{
    DevMem dNtt(input.size() * sizeof(uint32_t));
    DevMem dRt(input.size() * sizeof(uint32_t));
    void* fwdPlan = nullptr;
    void* invPlan = nullptr;
    CheckRc(
        ascend_matrix_ntt_plan_create(
            &fwdPlan, static_cast<const uint32_t*>(dQ.ptr), static_cast<const uint64_t*>(dMu.ptr),
            static_cast<const uint32_t*>(dFwdR.ptr), limbs, 0),
        "matrix fwd plan");
    CheckRc(
        ascend_matrix_ntt_plan_create(
            &invPlan, static_cast<const uint32_t*>(dQ.ptr), static_cast<const uint64_t*>(dMu.ptr),
            static_cast<const uint32_t*>(dInvR.ptr), limbs, 1),
        "matrix inv plan");
    CheckRc(
        ascend_matrix_ntt_run(
            fwdPlan, static_cast<const uint32_t*>(dIn.ptr), static_cast<uint32_t*>(dNtt.ptr), batch, limbs),
        "matrix fwd run");
    std::vector<uint32_t> got(input.size());
    dNtt.Download(got);
    AssertEqual(got, expected, "Device Cube Matrix forward NTT N=65536");
    CheckRc(
        ascend_matrix_ntt_run(
            invPlan, static_cast<const uint32_t*>(dNtt.ptr), static_cast<uint32_t*>(dRt.ptr), batch, limbs),
        "matrix inv run");
    dRt.Download(got);
    AssertEqual(got, input, "Device Cube Matrix INTT(NTT(x)) N=65536");
    CheckRc(ascend_matrix_ntt_plan_destroy(fwdPlan), "destroy fwd plan");
    CheckRc(ascend_matrix_ntt_plan_destroy(invPlan), "destroy inv plan");
}

void TestCubeMatrixDevice()
{
    constexpr uint32_t kN = 65536U;
    constexpr uint32_t kBatch = 2U;
    const std::vector<uint32_t> primes = {786433U, 31326209U, 1092616193U, 2147352577U};
    const uint32_t limbs = static_cast<uint32_t>(primes.size());
    RootTables tables;
    if (BuildRootTables(kN, primes, tables) != Status::Success) {
        std::cerr << "[FAIL] BuildRootTables N=65536\n";
        std::exit(1);
    }
    const auto input = MakeTestInput(kBatch, primes, kN, 20261223ULL, false);
    const auto expected = ReferenceNtt(input, primes, kBatch, kN, false);
    DevMem dIn(input.size() * sizeof(uint32_t));
    DevMem dQ(primes.size() * sizeof(uint32_t));
    DevMem dMu(tables.mu.size() * sizeof(uint64_t));
    DevMem dFwdR(tables.fwdRoots.size() * sizeof(uint32_t));
    DevMem dInvR(tables.invRoots.size() * sizeof(uint32_t));
    dIn.Upload(input);
    dQ.Upload(primes);
    dMu.Upload(tables.mu);
    dFwdR.Upload(tables.fwdRoots);
    dInvR.Upload(tables.invRoots);
    RunCubeMatrixRoundtrip(dIn, dQ, dMu, dFwdR, dInvR, input, expected, kBatch, limbs);
    std::cout << "[PASS] Device Cube 4-Step Matrix NTT/INTT N=65536 (4 primes up to 2^31)\n";
}

} // namespace

int main()
{
    CheckRc(ascend_ntt_init(0), "ascend_ntt_init");
    if (ascend_ntt_is_simulation() != 0) {
        std::cerr << "[FAIL] Device ST must run against real Ascend NPU runtime, not simulation\n";
        return 1;
    }
    const std::vector<uint32_t> smallPrimes = {65537U, 786433U, 1092616193U, 2147352577U};
    TestButterflyDevice(32, 2, smallPrimes, 0);
    TestButterflyDevice(64, 2, smallPrimes, 0);
    TestButterflyDevice(256, 2, smallPrimes, 0);
    TestButterflyDevice(256, 2, smallPrimes, 1);
    TestButterflyDevice(1024, 2, smallPrimes, 1);
    TestButterflyDevice(4096, 2, smallPrimes, 1);
    TestButterflyDevice(16384, 1, smallPrimes, 1);
    TestCubeMatrixDevice();
    CheckRc(ascend_ntt_synchronize(), "ascend_ntt_synchronize");
    std::cout << "All ntt_fhe Device STs PASSED (ASCEND_NPU).\n";
    return 0;
}
