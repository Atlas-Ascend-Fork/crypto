/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "rns_poly_fhe_internal.h"
#include "rns_poly_fhe_test_ref.h"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace cann_crypto::rns_poly_fhe;
using namespace cann_crypto::rns_poly_fhe::test_ref;

void Expect(bool cond, const std::string& msg)
{
    if (!cond) {
        throw std::runtime_error("FAIL: " + msg);
    }
}

void TestModuliAndConstants()
{
    const char* err = nullptr;
    Expect(!IsValidRnsModulus(0U) && !IsValidRnsModulus(1U) && !IsValidRnsModulus(2U), "small invalid moduli");
    Expect(!IsValidRnsModulus(4U) && !IsValidRnsModulus(0x80000000U), "even or >= 2^31 rejected");
    Expect(IsValidRnsModulus(3U) && IsValidRnsModulus(2147483647U), "boundary odd moduli valid");

    Expect(ValidateModuli({}, &err) == Status::InvalidModulus, "empty moduli rejected");
    Expect(ValidateModuli({15U, 21U}, &err) == Status::InvalidModulus, "non-coprime moduli rejected");
    Expect(ValidateModuli({17U, 17U}, &err) == Status::InvalidModulus, "duplicate moduli rejected");
    Expect(ValidateModuli(BoundaryModuli(), &err) == Status::Success, "boundary moduli valid");

    std::vector<uint64_t> mu;
    Expect(BuildBarrettMuTable(BoundaryModuli(), mu, &err) == Status::Success, "BuildBarrettMuTable");
    Expect(mu[0] == 0x5555555555555555ULL, "mu(3) exact");
    Expect(ComputeBarrettMu(2147483647U) == 0x200000004ULL, "mu(2^31 - 1) exact");
    Expect(ComputeShoupConstant(1U, 3U) == 0x55555555U, "shoup(1, 3) exact");
    Expect(ComputeShoupConstant(10U, 10U) == 0U, "shoup rejects value >= q");
    Expect(LazyChunkLimit(268369921U) == 256U && LazyChunkLimit(536870909U) == 64U, "chunk limits <= 2^29");
    Expect(LazyChunkLimit(1073479681U) == 16U && LazyChunkLimit(2147483647U) == 4U, "chunk limits > 2^29");
}

void TestRoutingPlans()
{
    const char* err = nullptr;
    BinaryPlan bplan{};
    Expect(PrepareBinaryPlan(2ULL, 4ULL, 17ULL, 2ULL, 1ULL, 1ULL, 2, bplan, &err) == Status::Success, "scalar binary");
    Expect(bplan.path == ExecutionPath::ScalarFallback && bplan.scalarBroadcast, "scalar route");
    Expect(PrepareBinaryPlan(2ULL, 4ULL, 512ULL, 2ULL, 2ULL, 512ULL, 0, bplan, &err) == Status::Success, "256 binary");
    Expect(bplan.path == ExecutionPath::VectorTile256 && bplan.tileSize == 256U, "tile256 route");
    Expect(
        PrepareBinaryPlan(2ULL, 4ULL, 4096ULL, 1ULL, 2ULL, 4096ULL, 1, bplan, &err) == Status::Success, "1024 binary");
    Expect(bplan.path == ExecutionPath::VectorTile1024 && bplan.tileSize == 1024U, "tile1024 route");
    Expect(PrepareBinaryPlan(2ULL, 4ULL, 4096ULL, 3ULL, 2ULL, 4096ULL, 0, bplan, &err) != Status::Success, "bad ab");
    Expect(PrepareBinaryPlan(2ULL, 4ULL, 4096ULL, 2ULL, 2ULL, 4096ULL, 9, bplan, &err) != Status::Success, "bad op");

    CiphertextMulPlan cplan{};
    Expect(PrepareCiphertextMulPlan(2ULL, 4ULL, 1024ULL, true, cplan, &err) == Status::Success, "ct square plan");
    Expect(cplan.path == ExecutionPath::VectorTile1024 && cplan.isSquare, "ct square route");

    MacPlan mplan{};
    const std::vector<uint32_t> small_q = {268369921U, 536870909U};
    const std::vector<uint32_t> large_q = {268369921U, 2147483647U};
    Expect(PrepareMacPlan(8ULL, 2ULL, 1024ULL, small_q, mplan, &err) == Status::Success, "small mac plan");
    Expect(mplan.path == ExecutionPath::VectorSmallMac1024 && mplan.useSmallMac, "small mac route");
    Expect(PrepareMacPlan(9ULL, 2ULL, 1024ULL, small_q, mplan, &err) == Status::Success, "9-term general mac");
    Expect(mplan.path == ExecutionPath::VectorTile1024 && !mplan.useSmallMac, "9-term disables small mac");
    Expect(PrepareMacPlan(4ULL, 2ULL, 1024ULL, large_q, mplan, &err) == Status::Success, "31-bit general mac");
    Expect(!mplan.useSmallMac, "31-bit prime disables small mac");
    Expect(
        PrepareKeySwitchIpPlan(1ULL, 4ULL, 1024ULL, 2ULL, 4ULL, 3ULL, 2ULL, false, 0ULL, {}, mplan, &err) !=
            Status::Success,
        "special_offset < current_limbs rejected");
    Expect(
        PrepareKeySwitchIpPlan(1ULL, 4ULL, 1024ULL, 2ULL, 6ULL, 3ULL, 4ULL, true, 2ULL, {}, mplan, &err) !=
            Status::Success,
        "original_limbs < current_limbs rejected");
}

void TestBinaryAndBroadcast(const std::vector<uint32_t>& primes, const std::vector<uint64_t>& mu)
{
    const uint64_t batch = 3ULL;
    const uint64_t limbs = primes.size();
    for (uint64_t n : {1ULL, 17ULL, 256ULL, 1024ULL}) {
        auto a_full = FillRnsTensor(batch, primes, n, 101ULL + n);
        auto b_full = FillRnsTensor(batch, primes, n, 202ULL + n);
        auto a_one = FillRnsTensor(1ULL, primes, n, 303ULL + n);
        auto b_one = FillRnsTensor(1ULL, primes, n, 404ULL + n);
        auto b_sc = FillRnsTensor(1ULL, primes, 1ULL, 505ULL + n);
        std::vector<uint32_t> out(a_full.size(), 0U);
        for (int32_t op = 0; op <= 2; ++op) {
            AscendRnsBinaryDesc d1{a_full.data(), b_full.data(), out.data(), primes.data(),
                                   mu.data(),     batch,         limbs,      n,
                                   batch,         batch,         n,          op};
            Expect(ascend_rns_poly_binary_u32(&d1) == 0, "binary full");
            Expect(out == RefBinary(a_full, b_full, primes, batch, n, batch, batch, n, op), "binary full mismatch");
            AscendRnsBinaryDesc d2{
                a_one.data(), b_full.data(), out.data(), primes.data(), mu.data(), batch, limbs, n, 1ULL, batch, n, op};
            Expect(ascend_rns_poly_binary_u32(&d2) == 0, "binary a_batch=1");
            Expect(out == RefBinary(a_one, b_full, primes, batch, n, 1ULL, batch, n, op), "a_batch=1 mismatch");
            AscendRnsBinaryDesc d3{
                a_full.data(), b_one.data(), out.data(), primes.data(), mu.data(), batch, limbs, n, batch, 1ULL, n, op};
            Expect(ascend_rns_poly_binary_u32(&d3) == 0, "binary b_batch=1");
            Expect(out == RefBinary(a_full, b_one, primes, batch, n, batch, 1ULL, n, op), "b_batch=1 mismatch");
            AscendRnsBinaryDesc d4{a_full.data(), b_sc.data(), out.data(), primes.data(), mu.data(), batch,
                                   limbs,         n,           batch,      1ULL,          1ULL,      op};
            Expect(ascend_rns_poly_binary_u32(&d4) == 0, "binary scalar b_n=1");
            Expect(out == RefBinary(a_full, b_sc, primes, batch, n, batch, 1ULL, 1ULL, op), "b_n=1 mismatch");
        }
        Expect(
            ascend_rns_poly_mul_scalar_u32(
                a_full.data(), b_sc.data(), out.data(), primes.data(), mu.data(), batch, limbs, n, 1ULL) == 0,
            "mul_scalar wrapper");
        Expect(out == RefBinary(a_full, b_sc, primes, batch, n, batch, 1ULL, 1ULL, 2), "mul_scalar mismatch");
    }
}

void TestCiphertextOpsAndInvariants(const std::vector<uint32_t>& primes, const std::vector<uint64_t>& mu)
{
    const uint64_t batch = 2ULL;
    const uint64_t limbs = primes.size();
    const uint64_t n = 1024ULL;
    auto a0 = FillRnsTensor(batch, primes, n, 11ULL);
    auto a1 = FillRnsTensor(batch, primes, n, 12ULL);
    auto b0 = FillRnsTensor(batch, primes, n, 13ULL);
    auto b1 = FillRnsTensor(batch, primes, n, 14ULL);
    std::vector<uint32_t> s0(a0.size()), s1(a0.size()), d0(a0.size()), d1(a0.size());
    AscendRnsCiphertextBinaryDesc add_d{a0.data(), a1.data(),     b0.data(), b1.data(), s0.data(), s1.data(),
                                        nullptr,   primes.data(), mu.data(), batch,     limbs,     n};
    Expect(ascend_rns_ct_add_u32(&add_d) == 0, "ct_add");
    AscendRnsCiphertextBinaryDesc sub_d{s0.data(), s1.data(),     b0.data(), b1.data(), d0.data(), d1.data(),
                                        nullptr,   primes.data(), mu.data(), batch,     limbs,     n};
    Expect(ascend_rns_ct_sub_u32(&sub_d) == 0, "ct_sub");
    Expect(d0 == a0 && d1 == a1, "(a + b) - b == a invariant");

    std::vector<uint32_t> o0(a0.size()), o1(a0.size()), o2(a0.size()), r0, r1, r2;
    AscendRnsCiphertextBinaryDesc mul_d{a0.data(), a1.data(),     b0.data(), b1.data(), o0.data(), o1.data(),
                                        o2.data(), primes.data(), mu.data(), batch,     limbs,     n};
    Expect(ascend_rns_ct_mul_no_relin_u32(&mul_d) == 0, "ct_mul_no_relin");
    RefCtMul(a0, a1, b0, b1, primes, batch, n, r0, r1, r2);
    Expect(o0 == r0 && o1 == r1 && o2 == r2, "ct_mul_no_relin exact match");

    AscendRnsCiphertextBinaryDesc sq_d{a0.data(), a1.data(),     a0.data(), a1.data(), o0.data(), o1.data(),
                                       o2.data(), primes.data(), mu.data(), batch,     limbs,     n};
    Expect(ascend_rns_ct_mul_no_relin_u32(&sq_d) == 0, "ct_square");
    RefCtMul(a0, a1, a0, a1, primes, batch, n, r0, r1, r2);
    Expect(o0 == r0 && o1 == r1 && o2 == r2, "ct_square exact match");

    AscendRnsCiphertextBinaryDesc bad_alias{a0.data(), a1.data(),     b0.data(), b1.data(), o0.data(), o0.data(),
                                            o2.data(), primes.data(), mu.data(), batch,     limbs,     n};
    Expect(ascend_rns_ct_mul_no_relin_u32(&bad_alias) != 0, "aliased outputs rejected");
}

void TestPolyMac(const std::vector<uint32_t>& primes, const std::vector<uint64_t>& mu)
{
    const uint64_t limbs = primes.size();
    const uint64_t n = 256ULL;
    for (uint64_t terms : {1ULL, 4ULL, 8ULL, 9ULL}) {
        auto x = FillRnsTensor(terms * 2ULL, primes, n, 700ULL + terms);
        auto p = FillRnsTensor(terms, primes, n, 800ULL + terms);
        std::vector<uint32_t> out(static_cast<size_t>(2ULL * limbs * n), 0U);
        Expect(
            ascend_rns_poly_mac_u32(x.data(), p.data(), out.data(), primes.data(), mu.data(), terms, limbs, n) == 0,
            "poly_mac");
        Expect(out == RefMac(x, p, primes, terms, n), "poly_mac mismatch");
    }
}

void TestKeySwitchIp(const std::vector<uint32_t>& primes, const std::vector<uint64_t>& mu)
{
    const uint64_t limbs = primes.size();
    const uint64_t n = 256ULL;
    const uint64_t batch = 2ULL;
    const uint64_t digits = 5ULL;
    const uint64_t current = 6ULL;
    const uint64_t special = 8ULL;
    const uint64_t key_limbs = special + (limbs - current);
    const uint64_t orig_limbs = current + 1ULL;
    auto kx = FillRnsTensor(batch * digits, primes, n, 901ULL);
    std::vector<uint32_t> key_primes(static_cast<size_t>(key_limbs), primes[0]);
    for (uint64_t l = 0ULL; l < limbs; ++l) {
        key_primes[static_cast<size_t>(l < current ? l : (l + special - current))] = primes[static_cast<size_t>(l)];
    }
    auto k0 = FillRnsTensor(digits, key_primes, n, 902ULL);
    auto k1 = FillRnsTensor(digits, key_primes, n, 903ULL);
    std::vector<uint32_t> orig_primes(primes.begin(), primes.begin() + static_cast<ptrdiff_t>(orig_limbs));
    auto orig0 = FillRnsTensor(batch, orig_primes, n, 904ULL);
    auto orig1 = FillRnsTensor(batch, orig_primes, n, 905ULL);
    std::vector<uint32_t> factors(static_cast<size_t>(current), 0U);
    uint64_t rng = 906ULL;
    for (uint64_t l = 0ULL; l < current; ++l) {
        factors[static_cast<size_t>(l)] = BoundaryValue(l + 1ULL, primes[static_cast<size_t>(l)], rng);
    }
    std::vector<uint32_t> out(static_cast<size_t>(2ULL * batch * limbs * n), 0U);
    AscendRnsKeySwitchIpDesc desc{kx.data(), k0.data(), k1.data(), out.data(), primes.data(), mu.data(),
                                  nullptr,   nullptr,   nullptr,   batch,      limbs,         n,
                                  digits,    key_limbs, current,   special,    0ULL};
    Expect(ascend_rns_keyswitch_inner_product_u32(&desc) == 0, "ks_ip plain");
    Expect(
        out == RefKsIp(kx, k0, k1, primes, nullptr, nullptr, nullptr, batch, n, digits, key_limbs, current, special, 0),
        "ks_ip plain mismatch");
    desc.original0 = orig0.data();
    desc.original1 = orig1.data();
    desc.factors = factors.data();
    desc.original_limbs = orig_limbs;
    Expect(ascend_rns_keyswitch_inner_product_u32(&desc) == 0, "ks_ip affine");
    Expect(
        out == RefKsIp(
                   kx, k0, k1, primes, &orig0, &orig1, &factors, batch, n, digits, key_limbs, current, special,
                   orig_limbs),
        "ks_ip affine mismatch");
    desc.factors = nullptr;
    Expect(ascend_rns_keyswitch_inner_product_u32(&desc) != 0, "partial affine rejected");
}

void TestRuntimeMemoryHelpers()
{
    Expect(ascend_rns_poly_is_simulation() == 1, "host lib runs in simulation mode");
    Expect(ascend_rns_poly_init(0) == 0 && ascend_rns_poly_synchronize() == 0, "init/sync");
    Expect(ascend_rns_poly_init(-1) != 0, "negative device_id rejected");
    void* buf = nullptr;
    Expect(ascend_rns_poly_alloc(&buf, 16U) == 0 && buf != nullptr, "alloc");
    uint32_t src[4] = {1U, 2U, 3U, 4U};
    uint32_t dst[4] = {0U, 0U, 0U, 0U};
    Expect(ascend_rns_poly_copy(buf, src, sizeof(src), 1) == 0, "copy H2D");
    Expect(ascend_rns_poly_copy(dst, buf, sizeof(dst), 2) == 0, "copy D2H");
    Expect(dst[0] == 1U && dst[3] == 4U, "copy roundtrip");
    Expect(ascend_rns_poly_copy(dst, src, sizeof(src), 9) != 0, "invalid copy kind rejected");
    Expect(ascend_rns_poly_free(buf) == 0, "free");
}

} // namespace

int main()
{
    try {
        TestRuntimeMemoryHelpers();
        TestModuliAndConstants();
        TestRoutingPlans();
        const auto primes = BoundaryModuli();
        std::vector<uint64_t> mu;
        Expect(BuildBarrettMuTable(primes, mu) == Status::Success, "BuildBarrettMuTable");
        TestBinaryAndBroadcast(primes, mu);
        TestCiphertextOpsAndInvariants(primes, mu);
        TestPolyMac(primes, mu);
        TestKeySwitchIp(primes, mu);
        std::cout << "rns_poly_fhe_host_ut: ALL PASSED\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << "\n";
        return 1;
    }
}
