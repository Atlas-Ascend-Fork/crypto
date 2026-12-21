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
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include "acl/acl.h"
#include "op_host/gf2_poly_internal.h"

namespace {
using namespace cann_crypto::gf2_poly;

constexpr size_t kCanaryBytes = 64;
constexpr uint8_t kCanaryPattern = 0x5AU;

#define CHECK_ACL(expr)                                                                                   \
    do {                                                                                                  \
        const aclError _err = (expr);                                                                     \
        if (_err != ACL_SUCCESS) {                                                                        \
            std::fprintf(stderr, "[FAIL] %s:%d: %s returned %d\n", __FILE__, __LINE__, #expr, int(_err)); \
            std::exit(1);                                                                                 \
        }                                                                                                 \
    } while (0)

#define CHECK_ST(cond)                                                             \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

struct DeviceCase {
    int32_t mBits;
    Gf2PolyMode mode;
    int64_t n;
    bool denseModPoly;
    size_t unalignedOffset;
};

struct HostCaseData {
    std::vector<uint8_t> a;
    std::vector<uint8_t> b;
    std::vector<uint8_t> t;
    std::vector<uint8_t> mod;
    std::vector<uint8_t> expected;
};

struct DeviceAllocation {
    void* base = nullptr;
    ~DeviceAllocation()
    {
        if (base != nullptr) {
            (void)aclrtFree(base);
        }
    }
};

void FillModPoly(int32_t mBits, bool dense, std::mt19937& rng, std::vector<uint8_t>& mod)
{
    const size_t w = static_cast<size_t>(mBits >> 3);
    mod.assign(w + 1, 0U);
    mod[w] = 1U;
    if (!dense) {
        if (mBits == 8) {
            mod[0] = 0x1BU; // AES: x^8 + x^4 + x^3 + x + 1
        } else if (mBits == 32) {
            mod[0] = 0x8DU; // x^32 + x^7 + x^3 + x^2 + 1
        } else if (mBits == 64) {
            mod[0] = 0x1BU; // ISO CRC-64: x^64 + x^4 + x^3 + x + 1
        } else if (mBits == 128) {
            mod[0] = 0x87U; // GHASH / XTS-AES: x^128 + x^7 + x^2 + x + 1
        } else {
            mod[0] = 0x25U; // x^256 + x^10 + x^5 + x^2 + 1
            mod[1] = 0x04U;
        }
    } else {
        for (size_t i = 0; i < w; ++i) {
            mod[i] = static_cast<uint8_t>(rng() & 0xFFU);
        }
        mod[0] |= 1U;
    }
}

void FillRandomVec(std::vector<uint8_t>& vec, std::mt19937& rng)
{
    for (auto& v : vec) {
        v = static_cast<uint8_t>(rng() & 0xFFU);
    }
}

void PrepareHostCaseData(const DeviceCase& tc, std::mt19937& rng, HostCaseData& data, Gf2PolyParams& params)
{
    const size_t w = static_cast<size_t>(tc.mBits >> 3);
    const size_t n = static_cast<size_t>(tc.n);
    const size_t aBytes = (tc.mode == Gf2PolyMode::Reduce) ? 0 : (n * w);
    const size_t tBytes = (tc.mode == Gf2PolyMode::Reduce) ? (n * 2 * w) : 0;
    const size_t modBytes = (tc.mode == Gf2PolyMode::Mul) ? 0 : (w + 1);
    const size_t yBytes = (tc.mode == Gf2PolyMode::Mul) ? (n * 2 * w) : (n * w);

    data.a.resize(aBytes);
    data.b.resize(aBytes);
    data.t.resize(tBytes);
    FillRandomVec(data.a, rng);
    FillRandomVec(data.b, rng);
    FillRandomVec(data.t, rng);
    if (modBytes > 0) {
        FillModPoly(tc.mBits, tc.denseModPoly, rng, data.mod);
    }
    data.expected.assign(yBytes, 0U);

    params = {tc.n, tc.mBits, tc.mode, 0, modBytes > 0 ? data.mod.data() : nullptr, modBytes};
    CHECK_ST(
        ComputeGf2PolyReference(
            params, aBytes > 0 ? data.a.data() : nullptr, aBytes > 0 ? data.b.data() : nullptr,
            tBytes > 0 ? data.t.data() : nullptr, modBytes > 0 ? data.mod.data() : nullptr,
            data.expected.data()) == Gf2PolyStatus::Success);
}

Gf2PolyBuffer UploadInputSlice(DeviceAllocation& alloc, const std::vector<uint8_t>& hostVec, size_t offset)
{
    if (hostVec.empty()) {
        return {};
    }
    CHECK_ACL(aclrtMalloc(&alloc.base, hostVec.size() + offset + 64, ACL_MEM_MALLOC_HUGE_FIRST));
    uint8_t* slice = static_cast<uint8_t*>(alloc.base) + offset;
    CHECK_ACL(aclrtMemcpy(slice, hostVec.size(), hostVec.data(), hostVec.size(), ACL_MEMCPY_HOST_TO_DEVICE));
    return Gf2PolyBuffer::ReadOnly(slice, hostVec.size());
}

void RunSingleDeviceCase(const DeviceCase& tc, aclrtStream stream, std::mt19937& rng)
{
    HostCaseData host{};
    Gf2PolyParams params{};
    PrepareHostCaseData(tc, rng, host, params);

    const size_t off = tc.unalignedOffset;
    const size_t yBytes = host.expected.size();
    DeviceAllocation dA;
    DeviceAllocation dB;
    DeviceAllocation dT;
    DeviceAllocation dMod;
    DeviceAllocation dYFull;

    Gf2PolyBuffers bufs{};
    bufs.a = UploadInputSlice(dA, host.a, off);
    bufs.b = UploadInputSlice(dB, host.b, off);
    bufs.t = UploadInputSlice(dT, host.t, off);
    bufs.modPoly = UploadInputSlice(dMod, host.mod, off);

    const size_t yAlloc = kCanaryBytes + off + yBytes + kCanaryBytes;
    std::vector<uint8_t> hYFull(yAlloc, kCanaryPattern);
    CHECK_ACL(aclrtMalloc(&dYFull.base, yAlloc, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(dYFull.base, yAlloc, hYFull.data(), yAlloc, ACL_MEMCPY_HOST_TO_DEVICE));
    bufs.y = Gf2PolyBuffer::ReadWrite(static_cast<uint8_t*>(dYFull.base) + kCanaryBytes + off, yBytes);

    const char* err = nullptr;
    CHECK_ST(LaunchGf2Poly(params, bufs, stream, &err) == Gf2PolyStatus::Success);
    CHECK_ACL(aclrtSynchronizeStream(stream));
    CHECK_ACL(aclrtMemcpy(hYFull.data(), yAlloc, dYFull.base, yAlloc, ACL_MEMCPY_DEVICE_TO_HOST));

    for (size_t i = 0; i < kCanaryBytes + off; ++i) {
        CHECK_ST(hYFull[i] == kCanaryPattern);
    }
    for (size_t i = kCanaryBytes + off + yBytes; i < yAlloc; ++i) {
        CHECK_ST(hYFull[i] == kCanaryPattern);
    }
    CHECK_ST(std::equal(
        host.expected.begin(), host.expected.end(), hYFull.begin() + static_cast<ptrdiff_t>(kCanaryBytes + off)));
}

} // namespace

int main()
{
    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(0));
    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));

    std::mt19937 rng(0xC0FFEE26U);
    std::vector<DeviceCase> suite;

    const int32_t widths[] = {8, 32, 64, 128, 256};
    const Gf2PolyMode modes[] = {Gf2PolyMode::Mul, Gf2PolyMode::MulReduce, Gf2PolyMode::Reduce};
    const int64_t batches[] = {1, 31, 33, 257, 4096, 16384, 65535};

    for (int32_t m : widths) {
        for (Gf2PolyMode mode : modes) {
            for (int64_t n : batches) {
                suite.push_back({m, mode, n, false, 0});
            }
            suite.push_back({m, mode, 513, true, 7});
            suite.push_back({m, mode, 8195, true, 19});
        }
    }
    suite.push_back({8, Gf2PolyMode::Mul, 262144, false, 0});
    suite.push_back({32, Gf2PolyMode::MulReduce, 262144, false, 0});
    suite.push_back({64, Gf2PolyMode::Reduce, 262143, true, 0});
    suite.push_back({128, Gf2PolyMode::MulReduce, 65536, false, 0});
    suite.push_back({256, Gf2PolyMode::MulReduce, 32768, false, 0});

    for (const auto& tc : suite) {
        RunSingleDeviceCase(tc, stream, rng);
    }

    std::printf(
        "[PASS] gf2_poly_device_test verified %zu NPU cases (all m, modes, dense moduli, unaligned GM, canaries).\n",
        suite.size());
    CHECK_ACL(aclrtDestroyStream(stream));
    CHECK_ACL(aclrtResetDevice(0));
    CHECK_ACL(aclFinalize());
    return 0;
}
