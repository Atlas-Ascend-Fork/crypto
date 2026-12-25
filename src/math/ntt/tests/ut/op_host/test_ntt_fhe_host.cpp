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
#include <random>
#include <string>
#include <vector>

#include "../../ntt_fhe_test_ref.h"
#include "ntt_fhe_internal.h"
#include "ntt_representation_config.h"
#include "ntt_tile_config.h"

#define TURBOFHE_NPU_NTT_ROWS 8
namespace turbofhe_npu {
// Matches op_kernel/generated/ntt_schedule.h and middle_schedule.h; dynamically
// cross-checked against freshly generated headers by test_ntt_fhe_codegen.py.
constexpr uint32_t ntt_work_vectors = 7;
constexpr uint32_t middle_work_vectors = 9;
constexpr uint32_t middle_invariant_vectors = 0;
} // namespace turbofhe_npu
#include "ntt_layout.h"

namespace {

static_assert(turbofhe_npu::ntt_compiled_rows == 8U, "default compiled tile rows is R8");
static_assert(turbofhe_npu::ntt_signed_digits, "default generated layout uses signed balanced digits");
static_assert(turbofhe_npu::ntt_byte_major, "default generated layout uses byte-major Cube planes");
static_assert(turbofhe_npu::ntt_extra_input_slot + 2 <= turbofhe_npu::ntt_middle_input_vectors, "middle slot bounds");
static_assert(turbofhe_npu::ntt_extra_input_slot + 1 <= turbofhe_npu::ntt_rescale_input_vectors, "rescale slot bounds");
static_assert(turbofhe_npu::ntt_scratch_vectors >= 7, "direct byte pack requires >= 7 scratch vectors");
static_assert(
    (turbofhe_npu::ntt_total_scratch_vectors + 1 +
     turbofhe_npu::ntt_input_slots * turbofhe_npu::ntt_middle_input_vectors + 1) *
                turbofhe_npu::ntt_tile_rows * 256U * 4U +
            (turbofhe_npu::ntt_tile_rows / 4U) * 256U * 4U <=
        192U * 1024U,
    "R8 middle_pack UB allocation must fit 192 KiB Ascend910B3 UB budget");

using namespace cann_crypto::ntt_fhe;
using namespace cann_crypto::ntt_fhe::test_util;

void AssertTrue(bool cond, const std::string& msg)
{
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        std::exit(1);
    }
}

std::vector<uint32_t> ReferenceNegacyclicMul(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b, uint32_t q)
{
    const size_t n = a.size();
    std::vector<uint32_t> out(n, 0U);
    if (q == 0U) {
        return out;
    }
    for (size_t i = 0; i < n; ++i) {
        const uint64_t ai = a[i];
        for (size_t j = 0; j < n; ++j) {
            const uint64_t prod = (ai * b[j]) % q;
            if (i + j < n) {
                out[i + j] = static_cast<uint32_t>((static_cast<uint64_t>(out[i + j]) + prod) % q);
            } else {
                const size_t k = i + j - n;
                out[k] = static_cast<uint32_t>((static_cast<uint64_t>(out[k]) + q - prod) % q);
            }
        }
    }
    return out;
}

void TestParameterValidationAndRouting()
{
    const char* err = nullptr;
    NttFheParams p{};
    NttFhePlan plan{};

    p.n = 65536;
    p.batch = 4;
    p.limbs = 2;
    p.primes = {786433U, 2147352577U};
    AssertTrue(PreparePlan(p, plan, &err) == Status::Success, "valid N=65536 plan");
    AssertTrue(plan.path == ExecutionPath::CubeMatrix4Step, "N=65536 routes to CubeMatrix4Step");
    AssertTrue(plan.workspaceBytes > 0, "CubeMatrix4Step computes nonzero workspace");

    p.n = 1024;
    AssertTrue(PreparePlan(p, plan, &err) == Status::Success, "valid N=1024 plan");
    AssertTrue(plan.path == ExecutionPath::VectorButterfly, "N=1024 routes to VectorButterfly");

    p.n = 64;
    AssertTrue(PreparePlan(p, plan, &err) == Status::Success, "valid N=64 plan");
    AssertTrue(plan.path == ExecutionPath::ScalarFallback, "N=64 routes to ScalarFallback");

    p.n = 300;
    AssertTrue(ValidateParams(p, &err) == Status::InvalidShape, "reject non-power-of-two N");

    p.n = 256;
    p.limbs = 1;
    p.primes = {0x80000001U};
    AssertTrue(ValidateParams(p, &err) == Status::InvalidModulus, "reject modulus >= 2^31");

    p.primes = {65537U * 3U};
    AssertTrue(ValidateParams(p, &err) == Status::InvalidModulus, "reject composite modulus");

    p.n = 65536;
    p.primes = {65537U};
    AssertTrue(ValidateParams(p, &err) == Status::InvalidModulus, "reject q != 1 mod 2N");

    p.n = 256;
    p.limbs = 2;
    p.primes = {65537U, 65537U};
    AssertTrue(ValidateParams(p, &err) == Status::InvalidModulus, "reject duplicate RNS moduli");

    AssertTrue(ascend_ntt_u32(nullptr, nullptr, nullptr, nullptr, nullptr, 1, 1, 256, 0, 1) != 0, "reject null ABI");
    AssertTrue(ascend_ntt_copy(nullptr, nullptr, 16, 99) != 0, "reject invalid copy kind");
    std::cout << "[PASS] Host parameter validation & routing\n";
}

void VerifyButterflyShape(uint32_t n, const std::vector<uint32_t>& primes)
{
    constexpr uint32_t kBatch = 2U;
    const uint32_t limbs = static_cast<uint32_t>(primes.size());
    RootTables tables;
    AssertTrue(BuildRootTables(n, primes, tables) == Status::Success, "BuildRootTables");

    const auto x = MakeTestInput(kBatch, primes, n, 9000ULL + n, true);
    const auto expNtt = ReferenceNtt(x, primes, kBatch, n, false);
    std::vector<uint32_t> buf = x;
    AssertTrue(
        ascend_ntt_u32(
            buf.data(), primes.data(), tables.mu.data(), tables.fwdRoots.data(), tables.fwdShoup.data(), kBatch, limbs,
            n, 0, n >= 256U ? 1 : 0) == 0,
        "forward NTT");
    AssertTrue(buf == expNtt, "forward NTT exact match N=" + std::to_string(n));

    AssertTrue(
        ascend_ntt_u32(
            buf.data(), primes.data(), tables.mu.data(), tables.invRoots.data(), tables.invShoup.data(), kBatch, limbs,
            n, 1, n >= 256U ? 1 : 0) == 0,
        "inverse INTT");
    AssertTrue(buf == x, "INTT(NTT(x)) == x N=" + std::to_string(n));

    if (n >= 256U) {
        const uint32_t inputLimbs = limbs + 2U;
        const auto strided = PackStridedInput(expNtt, kBatch, limbs, inputLimbs, n);
        std::vector<uint32_t> out(x.size(), 0U);
        AssertTrue(
            ascend_intt_from_u32(
                strided.data(), out.data(), primes.data(), tables.mu.data(), tables.invRoots.data(),
                tables.invShoup.data(), kBatch, limbs, n, inputLimbs) == 0,
            "strided ascend_intt_from_u32");
        AssertTrue(out == x, "strided INTT exact match");
    }
}

void TestNegacyclicConvolution()
{
    constexpr uint32_t kConvN = 256U;
    constexpr uint32_t kQ = 2147352577U;
    const std::vector<uint32_t> qVec = {kQ};
    RootTables tables;
    AssertTrue(BuildRootTables(kConvN, qVec, tables) == Status::Success, "conv tables");
    std::mt19937_64 rng(20261223ULL);
    std::uniform_int_distribution<uint32_t> dist(0U, kQ - 1U);
    std::vector<uint32_t> a(kConvN);
    std::vector<uint32_t> b(kConvN);
    for (uint32_t i = 0U; i < kConvN; ++i) {
        a[i] = dist(rng);
        b[i] = dist(rng);
    }
    const auto expMul = ReferenceNegacyclicMul(a, b, kQ);
    AssertTrue(
        ascend_ntt_u32(
            a.data(), qVec.data(), tables.mu.data(), tables.fwdRoots.data(), tables.fwdShoup.data(), 1, 1, kConvN, 0,
            1) == 0,
        "NTT(a)");
    AssertTrue(
        ascend_ntt_u32(
            b.data(), qVec.data(), tables.mu.data(), tables.fwdRoots.data(), tables.fwdShoup.data(), 1, 1, kConvN, 0,
            1) == 0,
        "NTT(b)");
    std::vector<uint32_t> c(kConvN);
    for (uint32_t i = 0U; i < kConvN; ++i) {
        c[i] = static_cast<uint32_t>((static_cast<uint64_t>(a[i]) * b[i]) % kQ);
    }
    AssertTrue(
        ascend_ntt_u32(
            c.data(), qVec.data(), tables.mu.data(), tables.invRoots.data(), tables.invShoup.data(), 1, 1, kConvN, 1,
            1) == 0,
        "INTT(c)");
    AssertTrue(c == expMul, "negacyclic convolution exact match");
}

void TestButterflyAndConvolution()
{
    AssertTrue(ascend_ntt_init(0) == 0, "ascend_ntt_init");
    AssertTrue(ascend_ntt_is_simulation() == 1, "Host UT links simulation runtime");
    const std::vector<uint32_t> primes = {65537U, 786433U, 1092616193U, 2147352577U};
    for (uint32_t n : {32U, 64U, 256U, 1024U, 4096U}) {
        VerifyButterflyShape(n, primes);
    }
    TestNegacyclicConvolution();
    std::cout << "[PASS] Butterfly NTT/INTT, strided INTT & negacyclic convolution\n";
}

void TestCubeMatrix4StepN65536()
{
    constexpr uint32_t kN = 65536U;
    constexpr uint32_t kBatch = 1U;
    const std::vector<uint32_t> primes = {786433U, 2147352577U};
    const uint32_t limbs = static_cast<uint32_t>(primes.size());
    RootTables tables;
    AssertTrue(BuildRootTables(kN, primes, tables) == Status::Success, "N=65536 tables");

    const auto x = MakeTestInput(kBatch, primes, kN, 65536ULL, true);
    const auto expNtt = ReferenceNtt(x, primes, kBatch, kN, false);

    void* fwdPlan = nullptr;
    void* invPlan = nullptr;
    AssertTrue(
        ascend_matrix_ntt_plan_create(&fwdPlan, primes.data(), tables.mu.data(), tables.fwdRoots.data(), limbs, 0) == 0,
        "matrix fwd plan");
    AssertTrue(
        ascend_matrix_ntt_plan_create(&invPlan, primes.data(), tables.mu.data(), tables.invRoots.data(), limbs, 1) == 0,
        "matrix inv plan");

    std::vector<uint32_t> nttOut(x.size(), 0U);
    std::vector<uint32_t> rtOut(x.size(), 0U);
    AssertTrue(ascend_matrix_ntt_run(fwdPlan, x.data(), nttOut.data(), kBatch, limbs) == 0, "matrix fwd run");
    AssertTrue(nttOut == expNtt, "4-step balanced-INT8 matrix forward NTT exact match");
    AssertTrue(ascend_matrix_ntt_run(invPlan, nttOut.data(), rtOut.data(), kBatch, limbs) == 0, "matrix inv run");
    AssertTrue(rtOut == x, "4-step balanced-INT8 matrix INTT(NTT(x)) == x");

    AssertTrue(ascend_matrix_ntt_plan_destroy(fwdPlan) == 0, "destroy fwd");
    AssertTrue(ascend_matrix_ntt_plan_destroy(invPlan) == 0, "destroy inv");
    std::cout << "[PASS] Cube 4-Step balanced-INT8 Matrix NTT/INTT N=65536 simulation\n";
}

} // namespace

int main()
{
    TestParameterValidationAndRouting();
    TestButterflyAndConvolution();
    TestCubeMatrix4StepN65536();
    std::cout << "All ntt_fhe Host UTs PASSED.\n";
    return 0;
}
