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
#include <iostream>
#include <vector>

#include "rns_poly_fhe_internal.h"
#include "rns_poly_fhe_ops.h"

namespace {

constexpr int kCopyH2D = 1;
constexpr int kCopyD2H = 2;
constexpr uint64_t kDemoBatch = 2ULL;
constexpr uint64_t kDemoN = 4096ULL;

struct DeviceBuffer {
    void* ptr = nullptr;
    ~DeviceBuffer()
    {
        if (ptr != nullptr) {
            (void)ascend_rns_poly_free(ptr);
        }
    }
};

struct DemoInputs {
    std::vector<uint32_t> a0;
    std::vector<uint32_t> a1;
    std::vector<uint32_t> b0;
    std::vector<uint32_t> b1;
};

bool Upload(DeviceBuffer& buf, const void* src, size_t bytes)
{
    return ascend_rns_poly_alloc(&buf.ptr, bytes) == 0 && ascend_rns_poly_copy(buf.ptr, src, bytes, kCopyH2D) == 0;
}

bool Download(void* dst, const DeviceBuffer& buf, size_t bytes)
{
    return ascend_rns_poly_copy(dst, buf.ptr, bytes, kCopyD2H) == 0;
}

DemoInputs BuildDemoInputs(const std::vector<uint32_t>& primes)
{
    const uint64_t limbs = primes.size();
    const size_t total = static_cast<size_t>(kDemoBatch * limbs * kDemoN);
    DemoInputs in{
        std::vector<uint32_t>(total), std::vector<uint32_t>(total), std::vector<uint32_t>(total),
        std::vector<uint32_t>(total)};
    if (limbs == 0ULL) {
        return in;
    }
    for (uint64_t idx = 0ULL; idx < total; ++idx) {
        const uint32_t q = primes[(idx / kDemoN) % limbs];
        if (q == 0U) {
            continue;
        }
        in.a0[idx] = static_cast<uint32_t>((idx * 17ULL + 3ULL) % q);
        in.a1[idx] = static_cast<uint32_t>((idx * 31ULL + 5ULL) % q);
        in.b0[idx] = static_cast<uint32_t>((idx * 43ULL + 7ULL) % q);
        in.b1[idx] = static_cast<uint32_t>((idx * 59ULL + 11ULL) % q);
    }
    return in;
}

bool VerifyDemoOutputs(
    const DemoInputs& in, const std::vector<uint32_t>& o0, const std::vector<uint32_t>& o1,
    const std::vector<uint32_t>& o2, const std::vector<uint32_t>& primes)
{
    const uint64_t limbs = primes.size();
    if (limbs == 0ULL) {
        return false;
    }
    for (uint64_t idx = 0ULL; idx < o0.size(); ++idx) {
        const uint64_t q = primes[(idx / kDemoN) % limbs];
        if (q == 0ULL) {
            return false;
        }
        const uint64_t e0 = (static_cast<uint64_t>(in.a0[idx]) * in.b0[idx]) % q;
        const uint64_t e1 =
            ((static_cast<uint64_t>(in.a0[idx]) * in.b1[idx]) + (static_cast<uint64_t>(in.a1[idx]) * in.b0[idx])) % q;
        const uint64_t e2 = (static_cast<uint64_t>(in.a1[idx]) * in.b1[idx]) % q;
        if (o0[idx] != e0 || o1[idx] != e1 || o2[idx] != e2) {
            std::cerr << "Mismatch at index " << idx << "\n";
            return false;
        }
    }
    return true;
}

bool RunCiphertextDemo(const std::vector<uint32_t>& primes, const std::vector<uint64_t>& mu)
{
    const uint64_t limbs = primes.size();
    const DemoInputs in = BuildDemoInputs(primes);
    const size_t poly_bytes = in.a0.size() * sizeof(uint32_t);
    DeviceBuffer d_q, d_mu, d_a0, d_a1, d_b0, d_b1, d_o0, d_o1, d_o2;
    bool ok = Upload(d_q, primes.data(), primes.size() * sizeof(uint32_t)) &&
              Upload(d_mu, mu.data(), mu.size() * sizeof(uint64_t)) && Upload(d_a0, in.a0.data(), poly_bytes) &&
              Upload(d_a1, in.a1.data(), poly_bytes) && Upload(d_b0, in.b0.data(), poly_bytes) &&
              Upload(d_b1, in.b1.data(), poly_bytes);
    ok = ok && ascend_rns_poly_alloc(&d_o0.ptr, poly_bytes) == 0 && ascend_rns_poly_alloc(&d_o1.ptr, poly_bytes) == 0 &&
         ascend_rns_poly_alloc(&d_o2.ptr, poly_bytes) == 0;
    if (!ok) {
        return false;
    }
    AscendRnsCiphertextBinaryDesc desc{
        static_cast<const uint32_t*>(d_a0.ptr),
        static_cast<const uint32_t*>(d_a1.ptr),
        static_cast<const uint32_t*>(d_b0.ptr),
        static_cast<const uint32_t*>(d_b1.ptr),
        static_cast<uint32_t*>(d_o0.ptr),
        static_cast<uint32_t*>(d_o1.ptr),
        static_cast<uint32_t*>(d_o2.ptr),
        static_cast<const uint32_t*>(d_q.ptr),
        static_cast<const uint64_t*>(d_mu.ptr),
        kDemoBatch,
        limbs,
        kDemoN};
    if (ascend_rns_ct_mul_no_relin_u32(&desc) != 0) {
        return false;
    }
    std::vector<uint32_t> o0(in.a0.size());
    std::vector<uint32_t> o1(in.a0.size());
    std::vector<uint32_t> o2(in.a0.size());
    if (!Download(o0.data(), d_o0, poly_bytes) || !Download(o1.data(), d_o1, poly_bytes) ||
        !Download(o2.data(), d_o2, poly_bytes)) {
        return false;
    }
    if (!VerifyDemoOutputs(in, o0, o1, o2, primes)) {
        return false;
    }
    std::cout << "rns_poly_fhe_example PASS: ct_mul_no_relin batch=" << kDemoBatch << " limbs=" << limbs
              << " N=" << kDemoN << "\n";
    return true;
}

} // namespace

int main()
{
    if (ascend_rns_poly_init(0) != 0) {
        std::cerr << "Init failed: " << ascend_rns_poly_last_error() << "\n";
        return 1;
    }
    const std::vector<uint32_t> primes = {268369921U, 1073479681U, 2147483647U};
    std::vector<uint64_t> mu;
    const char* err = nullptr;
    if (cann_crypto::rns_poly_fhe::BuildBarrettMuTable(primes, mu, &err) !=
        cann_crypto::rns_poly_fhe::Status::Success) {
        std::cerr << "Barrett table failed: " << (err != nullptr ? err : "unknown") << "\n";
        return 1;
    }
    if (!RunCiphertextDemo(primes, mu)) {
        std::cerr << "Demo failed: " << ascend_rns_poly_last_error() << "\n";
        return 1;
    }
    return 0;
}
