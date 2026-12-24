/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "rns_poly_fhe_internal.h"
#include "rns_poly_fhe_ops.h"
#include "rns_poly_fhe_test_ref.h"

namespace {

using namespace cann_crypto::rns_poly_fhe;
using namespace cann_crypto::rns_poly_fhe::test_ref;

constexpr int kCopyH2D = 1;
constexpr int kCopyD2H = 2;

void Expect(bool cond, const std::string& msg)
{
    if (!cond) {
        throw std::runtime_error("DEVICE ST FAIL: " + msg + " (" + ascend_rns_poly_last_error() + ")");
    }
}

struct DevBuf {
    void* ptr = nullptr;
    ~DevBuf()
    {
        if (ptr != nullptr) {
            (void)ascend_rns_poly_free(ptr);
        }
    }
    void Alloc(size_t bytes) { Expect(ascend_rns_poly_alloc(&ptr, bytes) == 0, "alloc"); }
    void Upload(const void* src, size_t bytes)
    {
        Alloc(bytes);
        Expect(ascend_rns_poly_copy(ptr, src, bytes, kCopyH2D) == 0, "H2D");
    }
    void Download(void* dst, size_t bytes) const
    {
        Expect(ascend_rns_poly_copy(dst, ptr, bytes, kCopyD2H) == 0, "D2H");
    }
};

template <class T>
T* Ptr(const DevBuf& buf)
{
    return static_cast<T*>(buf.ptr);
}

void RunAndCheckBinary(
    const DevBuf& da, const DevBuf& db, DevBuf& dout, const DevBuf& dq, const DevBuf& dmu,
    const std::vector<uint32_t>& a, const std::vector<uint32_t>& b, const std::vector<uint32_t>& primes, uint64_t batch,
    uint64_t n, uint64_t bBatch, uint64_t bN, int32_t op)
{
    AscendRnsBinaryDesc desc{
        Ptr<const uint32_t>(da),
        Ptr<const uint32_t>(db),
        Ptr<uint32_t>(dout),
        Ptr<const uint32_t>(dq),
        Ptr<const uint64_t>(dmu),
        batch,
        primes.size(),
        n,
        batch,
        bBatch,
        bN,
        op};
    Expect(ascend_rns_poly_binary_u32(&desc) == 0, "device binary");
    std::vector<uint32_t> got(a.size(), 0U);
    dout.Download(got.data(), got.size() * sizeof(uint32_t));
    Expect(got == RefBinary(a, b, primes, batch, n, batch, bBatch, bN, op), "device binary mismatch");
}

void VerifyBinaryOnDevice(const std::vector<uint32_t>& primes, const std::vector<uint64_t>& mu)
{
    DevBuf dq, dmu;
    dq.Upload(primes.data(), primes.size() * sizeof(uint32_t));
    dmu.Upload(mu.data(), mu.size() * sizeof(uint64_t));
    const uint64_t batch = 2ULL;
    for (uint64_t n : {17ULL, 256ULL, 768ULL, 1024ULL, 4096ULL}) {
        auto a = FillRnsTensor(batch, primes, n, 1001ULL + n);
        auto b = FillRnsTensor(batch, primes, n, 2002ULL + n);
        auto b_one = FillRnsTensor(1ULL, primes, n, 3003ULL + n);
        auto b_sc = FillRnsTensor(1ULL, primes, 1ULL, 4004ULL + n);
        DevBuf da, db, db1, dbsc, dout;
        da.Upload(a.data(), a.size() * sizeof(uint32_t));
        db.Upload(b.data(), b.size() * sizeof(uint32_t));
        db1.Upload(b_one.data(), b_one.size() * sizeof(uint32_t));
        dbsc.Upload(b_sc.data(), b_sc.size() * sizeof(uint32_t));
        dout.Alloc(a.size() * sizeof(uint32_t));
        for (int32_t op = 0; op <= 2; ++op) {
            RunAndCheckBinary(da, db, dout, dq, dmu, a, b, primes, batch, n, batch, n, op);
            RunAndCheckBinary(da, db1, dout, dq, dmu, a, b_one, primes, batch, n, 1ULL, n, op);
            RunAndCheckBinary(da, dbsc, dout, dq, dmu, a, b_sc, primes, batch, n, 1ULL, 1ULL, op);
        }
    }
    std::cout << "[PASS] Device binary add/sub/mul/scalar across N={17,256,768,1024,4096} and 9 boundary primes\n";
}

AscendRnsCiphertextBinaryDesc MakeCtDesc(
    const DevBuf& da0, const DevBuf& da1, const DevBuf& db0, const DevBuf& db1, const DevBuf& do0, const DevBuf& do1,
    const DevBuf& do2, const DevBuf& dq, const DevBuf& dmu, uint64_t batch, uint64_t limbs, uint64_t n)
{
    return AscendRnsCiphertextBinaryDesc{
        Ptr<const uint32_t>(da0),
        Ptr<const uint32_t>(da1),
        Ptr<const uint32_t>(db0),
        Ptr<const uint32_t>(db1),
        Ptr<uint32_t>(do0),
        Ptr<uint32_t>(do1),
        Ptr<uint32_t>(do2),
        Ptr<const uint32_t>(dq),
        Ptr<const uint64_t>(dmu),
        batch,
        limbs,
        n};
}

void CheckCtOutputs(
    const DevBuf& do0, const DevBuf& do1, const DevBuf& do2, const std::vector<uint32_t>& r0,
    const std::vector<uint32_t>& r1, const std::vector<uint32_t>& r2, const std::string& label)
{
    const size_t bytes = r0.size() * sizeof(uint32_t);
    std::vector<uint32_t> g0(r0.size()), g1(r0.size()), g2(r0.size());
    do0.Download(g0.data(), bytes);
    do1.Download(g1.data(), bytes);
    do2.Download(g2.data(), bytes);
    Expect(g0 == r0 && g1 == r1 && g2 == r2, label);
}

void VerifyCtMulOnDevice(const std::vector<uint32_t>& primes, const std::vector<uint64_t>& mu)
{
    DevBuf dq, dmu;
    dq.Upload(primes.data(), primes.size() * sizeof(uint32_t));
    dmu.Upload(mu.data(), mu.size() * sizeof(uint64_t));
    const uint64_t batch = 2ULL;
    for (uint64_t n : {33ULL, 256ULL, 1024ULL, 4096ULL}) {
        auto a0 = FillRnsTensor(batch, primes, n, 51ULL + n);
        auto a1 = FillRnsTensor(batch, primes, n, 52ULL + n);
        auto b0 = FillRnsTensor(batch, primes, n, 53ULL + n);
        auto b1 = FillRnsTensor(batch, primes, n, 54ULL + n);
        const size_t bytes = a0.size() * sizeof(uint32_t);
        DevBuf da0, da1, db0, db1, do0, do1, do2;
        da0.Upload(a0.data(), bytes);
        da1.Upload(a1.data(), bytes);
        db0.Upload(b0.data(), bytes);
        db1.Upload(b1.data(), bytes);
        do0.Alloc(bytes);
        do1.Alloc(bytes);
        do2.Alloc(bytes);
        std::vector<uint32_t> r0, r1, r2;
        auto mul_d = MakeCtDesc(da0, da1, db0, db1, do0, do1, do2, dq, dmu, batch, primes.size(), n);
        Expect(ascend_rns_ct_mul_no_relin_u32(&mul_d) == 0, "device ct_mul");
        RefCtMul(a0, a1, b0, b1, primes, batch, n, r0, r1, r2);
        CheckCtOutputs(do0, do1, do2, r0, r1, r2, "device ct_mul mismatch");
        auto sq_d = MakeCtDesc(da0, da1, da0, da1, do0, do1, do2, dq, dmu, batch, primes.size(), n);
        Expect(ascend_rns_ct_mul_no_relin_u32(&sq_d) == 0, "device ct_square");
        RefCtMul(a0, a1, a0, a1, primes, batch, n, r0, r1, r2);
        CheckCtOutputs(do0, do1, do2, r0, r1, r2, "device ct_square mismatch");
    }
    std::cout << "[PASS] Device ct_mul_no_relin & ct_square across N={33,256,1024,4096} and 9 boundary primes\n";
}

void RunMacCase(const std::vector<uint32_t>& primes, uint64_t terms, uint64_t n)
{
    std::vector<uint64_t> mu;
    Expect(BuildBarrettMuTable(primes, mu) == Status::Success, "BuildBarrettMuTable");
    const uint64_t limbs = primes.size();
    auto x = FillRnsTensor(terms * 2ULL, primes, n, 710ULL + terms + n);
    auto p = FillRnsTensor(terms, primes, n, 810ULL + terms + n);
    DevBuf dx, dp, dout, dq, dmu;
    dx.Upload(x.data(), x.size() * sizeof(uint32_t));
    dp.Upload(p.data(), p.size() * sizeof(uint32_t));
    dout.Alloc(static_cast<size_t>(2ULL * limbs * n) * sizeof(uint32_t));
    dq.Upload(primes.data(), primes.size() * sizeof(uint32_t));
    dmu.Upload(mu.data(), mu.size() * sizeof(uint64_t));
    Expect(
        ascend_rns_poly_mac_u32(
            Ptr<const uint32_t>(dx), Ptr<const uint32_t>(dp), Ptr<uint32_t>(dout), Ptr<const uint32_t>(dq),
            Ptr<const uint64_t>(dmu), terms, limbs, n) == 0,
        "device mac");
    std::vector<uint32_t> got(static_cast<size_t>(2ULL * limbs * n), 0U);
    dout.Download(got.data(), got.size() * sizeof(uint32_t));
    Expect(got == RefMac(x, p, primes, terms, n), "device mac mismatch");
}

struct KsHostCase {
    std::vector<uint32_t> x, k0, k1, orig0, orig1, factors;
    std::vector<uint64_t> mu;
    uint64_t current = 0;
    uint64_t special = 0;
    uint64_t keyLimbs = 0;
    uint64_t origLimbs = 0;
};

KsHostCase BuildKsHostCase(const std::vector<uint32_t>& primes, uint64_t batch, uint64_t digits, uint64_t n)
{
    KsHostCase c;
    Expect(BuildBarrettMuTable(primes, c.mu) == Status::Success, "BuildBarrettMuTable");
    const uint64_t limbs = primes.size();
    c.current = limbs > 2ULL ? (limbs - 2ULL) : limbs;
    c.special = c.current + 1ULL;
    c.keyLimbs = c.special + (limbs - c.current);
    c.origLimbs = c.current + 1ULL;
    c.x = FillRnsTensor(batch * digits, primes, n, 910ULL + digits + n);
    std::vector<uint32_t> key_primes(static_cast<size_t>(c.keyLimbs), primes[0]);
    for (uint64_t l = 0ULL; l < limbs; ++l) {
        key_primes[static_cast<size_t>(l < c.current ? l : (l + c.special - c.current))] = primes[l];
    }
    c.k0 = FillRnsTensor(digits, key_primes, n, 920ULL + digits);
    c.k1 = FillRnsTensor(digits, key_primes, n, 930ULL + digits);
    std::vector<uint32_t> orig_primes(primes.begin(), primes.begin() + static_cast<ptrdiff_t>(c.origLimbs));
    c.orig0 = FillRnsTensor(batch, orig_primes, n, 940ULL);
    c.orig1 = FillRnsTensor(batch, orig_primes, n, 950ULL);
    c.factors.assign(static_cast<size_t>(c.current), 0U);
    uint64_t rng = 960ULL;
    for (uint64_t l = 0ULL; l < c.current; ++l) {
        c.factors[static_cast<size_t>(l)] = BoundaryValue(l + 2ULL, primes[l], rng);
    }
    return c;
}

void RunKsIpCase(const std::vector<uint32_t>& primes, uint64_t batch, uint64_t digits, uint64_t n, bool withAffine)
{
    const KsHostCase c = BuildKsHostCase(primes, batch, digits, n);
    const uint64_t limbs = primes.size();
    DevBuf dx, dk0, dk1, dout, dq, dmu, do0, do1, dfac;
    dx.Upload(c.x.data(), c.x.size() * sizeof(uint32_t));
    dk0.Upload(c.k0.data(), c.k0.size() * sizeof(uint32_t));
    dk1.Upload(c.k1.data(), c.k1.size() * sizeof(uint32_t));
    dout.Alloc(static_cast<size_t>(2ULL * batch * limbs * n) * sizeof(uint32_t));
    dq.Upload(primes.data(), primes.size() * sizeof(uint32_t));
    dmu.Upload(c.mu.data(), c.mu.size() * sizeof(uint64_t));
    if (withAffine) {
        do0.Upload(c.orig0.data(), c.orig0.size() * sizeof(uint32_t));
        do1.Upload(c.orig1.data(), c.orig1.size() * sizeof(uint32_t));
        dfac.Upload(c.factors.data(), c.factors.size() * sizeof(uint32_t));
    }
    AscendRnsKeySwitchIpDesc desc{
        Ptr<const uint32_t>(dx),
        Ptr<const uint32_t>(dk0),
        Ptr<const uint32_t>(dk1),
        Ptr<uint32_t>(dout),
        Ptr<const uint32_t>(dq),
        Ptr<const uint64_t>(dmu),
        withAffine ? Ptr<const uint32_t>(do0) : nullptr,
        withAffine ? Ptr<const uint32_t>(do1) : nullptr,
        withAffine ? Ptr<const uint32_t>(dfac) : nullptr,
        batch,
        limbs,
        n,
        digits,
        c.keyLimbs,
        c.current,
        c.special,
        withAffine ? c.origLimbs : 0ULL};
    Expect(ascend_rns_keyswitch_inner_product_u32(&desc) == 0, "device ks_ip");
    std::vector<uint32_t> got(static_cast<size_t>(2ULL * batch * limbs * n), 0U);
    dout.Download(got.data(), got.size() * sizeof(uint32_t));
    auto exp = RefKsIp(
        c.x, c.k0, c.k1, primes, withAffine ? &c.orig0 : nullptr, withAffine ? &c.orig1 : nullptr,
        withAffine ? &c.factors : nullptr, batch, n, digits, c.keyLimbs, c.current, c.special,
        withAffine ? c.origLimbs : 0ULL);
    Expect(got == exp, "device ks_ip mismatch");
}

void VerifyMacAndKsIpOnDevice(const std::vector<uint32_t>& allPrimes)
{
    const std::vector<uint32_t> small_q = {3U, 65537U, 268369921U, 536870909U};
    for (uint64_t n : {19ULL, 256ULL, 1024ULL}) {
        RunMacCase(small_q, 4ULL, n);
        RunMacCase(small_q, 8ULL, n);
        RunMacCase(allPrimes, 5ULL, n);
        RunMacCase(allPrimes, 17ULL, n);
        RunKsIpCase(small_q, 2ULL, 4ULL, n, false);
        RunKsIpCase(small_q, 2ULL, 8ULL, n, true);
        RunKsIpCase(allPrimes, 2ULL, 5ULL, n, false);
        RunKsIpCase(allPrimes, 2ULL, 9ULL, n, true);
    }
    std::cout << "[PASS] Device MAC & KeySwitch inner product (SmallMac + chunked Wide + affine + scalar)\n";
}

double MeasureMs(int warmup, int iters, const std::function<void()>& fn)
{
    for (int i = 0; i < warmup; ++i) {
        fn();
    }
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        fn();
    }
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(iters);
}

void RunUnfusedCtMul(
    const DevBuf& da0, const DevBuf& da1, const DevBuf& db0, const DevBuf& db1, DevBuf& do0, DevBuf& do1, DevBuf& do2,
    DevBuf& dt0, DevBuf& dt1, const DevBuf& dq, const DevBuf& dmu, uint64_t batch, uint64_t limbs, uint64_t n)
{
    auto q = Ptr<const uint32_t>(dq);
    auto mu = Ptr<const uint64_t>(dmu);
    Expect(
        ascend_rns_poly_mul_u32(
            Ptr<const uint32_t>(da0), Ptr<const uint32_t>(db0), Ptr<uint32_t>(do0), q, mu, batch, limbs, n) == 0,
        "u0");
    Expect(
        ascend_rns_poly_mul_u32(
            Ptr<const uint32_t>(da0), Ptr<const uint32_t>(db1), Ptr<uint32_t>(dt0), q, mu, batch, limbs, n) == 0,
        "u1");
    Expect(
        ascend_rns_poly_mul_u32(
            Ptr<const uint32_t>(da1), Ptr<const uint32_t>(db0), Ptr<uint32_t>(dt1), q, mu, batch, limbs, n) == 0,
        "u2");
    Expect(
        ascend_rns_poly_add_u32(
            Ptr<const uint32_t>(dt0), Ptr<const uint32_t>(dt1), Ptr<uint32_t>(do1), q, mu, batch, limbs, n) == 0,
        "u3");
    Expect(
        ascend_rns_poly_mul_u32(
            Ptr<const uint32_t>(da1), Ptr<const uint32_t>(db1), Ptr<uint32_t>(do2), q, mu, batch, limbs, n) == 0,
        "u4");
}

std::vector<uint32_t> BenchPrimes28()
{
    return {268042241U, 265420801U, 264634369U, 263454721U, 263323649U, 261881857U, 261488641U, 260702209U,
            260571137U, 258605057U, 257949697U, 256770049U, 256376833U, 254279681U, 253493249U, 253100033U};
}

void BenchmarkBinaryAndCt(
    const DevBuf& da0, const DevBuf& da1, const DevBuf& db0, const DevBuf& db1, DevBuf& do0, DevBuf& do1, DevBuf& do2,
    DevBuf& dt0, DevBuf& dt1, const DevBuf& dsc, const DevBuf& dq, const DevBuf& dmu, uint64_t batch, uint64_t limbs,
    uint64_t n)
{
    auto q = Ptr<const uint32_t>(dq);
    auto mu = Ptr<const uint64_t>(dmu);
    auto ct_mul = MakeCtDesc(da0, da1, db0, db1, do0, do1, do2, dq, dmu, batch, limbs, n);
    auto ct_sq = MakeCtDesc(da0, da1, da0, da1, do0, do1, do2, dq, dmu, batch, limbs, n);
    auto add_fn = [&] {
        Expect(
            ascend_rns_poly_add_u32(
                Ptr<const uint32_t>(da0), Ptr<const uint32_t>(db0), Ptr<uint32_t>(do0), q, mu, batch, limbs, n) == 0,
            "add");
    };
    auto mul_fn = [&] {
        Expect(
            ascend_rns_poly_mul_u32(
                Ptr<const uint32_t>(da0), Ptr<const uint32_t>(db0), Ptr<uint32_t>(do0), q, mu, batch, limbs, n) == 0,
            "mul");
    };
    auto sc_fn = [&] {
        Expect(
            ascend_rns_poly_mul_scalar_u32(
                Ptr<const uint32_t>(da0), Ptr<const uint32_t>(dsc), Ptr<uint32_t>(do0), q, mu, batch, limbs, n, 1ULL) ==
                0,
            "mul_scalar");
    };
    auto unfused_fn = [&] { RunUnfusedCtMul(da0, da1, db0, db1, do0, do1, do2, dt0, dt1, dq, dmu, batch, limbs, n); };
    auto fused_fn = [&] { Expect(ascend_rns_ct_mul_no_relin_u32(&ct_mul) == 0, "ct_mul"); };
    auto sq_fn = [&] { Expect(ascend_rns_ct_mul_no_relin_u32(&ct_sq) == 0, "ct_sq"); };
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "[BENCH] Device-resident N=65536 limbs=16 batch=4 (28-bit primes):\n";
    std::cout << "  poly_add:          " << MeasureMs(3, 15, add_fn) << " ms\n";
    std::cout << "  poly_mul:          " << MeasureMs(3, 15, mul_fn) << " ms\n";
    std::cout << "  poly_mul_scalar:   " << MeasureMs(3, 15, sc_fn) << " ms\n";
    std::cout << "  ct_mul_unfused(5): " << MeasureMs(3, 15, unfused_fn) << " ms\n";
    std::cout << "  ct_mul_fused(1):   " << MeasureMs(3, 15, fused_fn) << " ms\n";
    std::cout << "  ct_square_fused:   " << MeasureMs(3, 15, sq_fn) << " ms\n";
}

void BenchmarkKsIp(const std::vector<uint32_t>& primes, const std::vector<uint64_t>& mu)
{
    const uint64_t batch = 4ULL;
    const uint64_t limbs = primes.size();
    const uint64_t n = 65536ULL;
    const uint64_t digits = 4ULL;
    auto x = FillRnsTensor(batch * digits, primes, n, 7777ULL);
    auto k0 = FillRnsTensor(digits, primes, n, 8888ULL);
    auto k1 = FillRnsTensor(digits, primes, n, 9999ULL);
    DevBuf dx, dk0, dk1, dout, dq, dmu;
    dx.Upload(x.data(), x.size() * sizeof(uint32_t));
    dk0.Upload(k0.data(), k0.size() * sizeof(uint32_t));
    dk1.Upload(k1.data(), k1.size() * sizeof(uint32_t));
    dout.Alloc(static_cast<size_t>(2ULL * batch * limbs * n) * sizeof(uint32_t));
    dq.Upload(primes.data(), primes.size() * sizeof(uint32_t));
    dmu.Upload(mu.data(), mu.size() * sizeof(uint64_t));
    AscendRnsKeySwitchIpDesc desc{
        Ptr<const uint32_t>(dx),
        Ptr<const uint32_t>(dk0),
        Ptr<const uint32_t>(dk1),
        Ptr<uint32_t>(dout),
        Ptr<const uint32_t>(dq),
        Ptr<const uint64_t>(dmu),
        nullptr,
        nullptr,
        nullptr,
        batch,
        limbs,
        n,
        digits,
        limbs,
        limbs,
        limbs,
        0ULL};
    auto ks_fn = [&] { Expect(ascend_rns_keyswitch_inner_product_u32(&desc) == 0, "bench ks_ip"); };
    std::cout << "  ks_ip(digits=4):   " << MeasureMs(3, 15, ks_fn) << " ms\n";
}

void BenchmarkMac(const std::vector<uint32_t>& primes, const std::vector<uint64_t>& mu)
{
    const uint64_t limbs = primes.size();
    const uint64_t n = 65536ULL;
    const uint64_t terms = 8ULL;
    auto x = FillRnsTensor(terms * 2ULL, primes, n, 5555ULL);
    auto p = FillRnsTensor(terms, primes, n, 6666ULL);
    DevBuf dx, dp, dout, dq, dmu;
    dx.Upload(x.data(), x.size() * sizeof(uint32_t));
    dp.Upload(p.data(), p.size() * sizeof(uint32_t));
    dout.Alloc(static_cast<size_t>(2ULL * limbs * n) * sizeof(uint32_t));
    dq.Upload(primes.data(), primes.size() * sizeof(uint32_t));
    dmu.Upload(mu.data(), mu.size() * sizeof(uint64_t));
    auto mac_fn = [&] {
        Expect(
            ascend_rns_poly_mac_u32(
                Ptr<const uint32_t>(dx), Ptr<const uint32_t>(dp), Ptr<uint32_t>(dout), Ptr<const uint32_t>(dq),
                Ptr<const uint64_t>(dmu), terms, limbs, n) == 0,
            "bench mac");
    };
    std::cout << "  poly_mac(terms=8): " << MeasureMs(3, 15, mac_fn) << " ms\n";
}

void BenchmarkOnDevice()
{
    const char* opt = std::getenv("CANN_RNS_POLY_FHE_OPTIMIZED");
    if (opt != nullptr && std::strcmp(opt, "0") == 0) {
        return;
    }
    const auto primes = BenchPrimes28();
    std::vector<uint64_t> mu;
    Expect(BuildBarrettMuTable(primes, mu) == Status::Success, "bench mu");
    const uint64_t batch = 4ULL;
    const uint64_t limbs = primes.size();
    const uint64_t n = 65536ULL;
    const size_t bytes = static_cast<size_t>(batch * limbs * n) * sizeof(uint32_t);
    auto a0 = FillRnsTensor(batch, primes, n, 1111ULL);
    auto a1 = FillRnsTensor(batch, primes, n, 2222ULL);
    auto b0 = FillRnsTensor(batch, primes, n, 3333ULL);
    auto b1 = FillRnsTensor(batch, primes, n, 4444ULL);
    auto sc = FillRnsTensor(1ULL, primes, 1ULL, 4545ULL);
    DevBuf dq, dmu, da0, da1, db0, db1, dsc, do0, do1, do2, dt0, dt1;
    dq.Upload(primes.data(), primes.size() * sizeof(uint32_t));
    dmu.Upload(mu.data(), mu.size() * sizeof(uint64_t));
    da0.Upload(a0.data(), bytes);
    da1.Upload(a1.data(), bytes);
    db0.Upload(b0.data(), bytes);
    db1.Upload(b1.data(), bytes);
    dsc.Upload(sc.data(), sc.size() * sizeof(uint32_t));
    do0.Alloc(bytes);
    do1.Alloc(bytes);
    do2.Alloc(bytes);
    dt0.Alloc(bytes);
    dt1.Alloc(bytes);
    BenchmarkBinaryAndCt(da0, da1, db0, db1, do0, do1, do2, dt0, dt1, dsc, dq, dmu, batch, limbs, n);
    BenchmarkMac(primes, mu);
    BenchmarkKsIp(primes, mu);
}

} // namespace

int main()
{
    try {
        Expect(ascend_rns_poly_init(0) == 0, "init");
        Expect(ascend_rns_poly_is_simulation() == 0, "device ST must run on real NPU");
        const auto primes = BoundaryModuli();
        std::vector<uint64_t> mu;
        Expect(BuildBarrettMuTable(primes, mu) == Status::Success, "BuildBarrettMuTable");
        VerifyBinaryOnDevice(primes, mu);
        VerifyCtMulOnDevice(primes, mu);
        VerifyMacAndKsIpOnDevice(primes);
        BenchmarkOnDevice();
        std::cout << "rns_poly_fhe_device_st: ALL PASSED\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << "\n";
        return 1;
    }
}
