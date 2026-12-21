/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <vector>
#include "op_host/gf2_poly_internal.h"

namespace {
using namespace cann_crypto::gf2_poly;

#define CHECK_TRUE(cond)                                                           \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

struct MockContext {
    int calls = 0;
    Gf2PolyPlan lastPlan{};
    void* lastStream = nullptr;
    Gf2PolyStatus returnStatus = Gf2PolyStatus::Success;
};

Gf2PolyStatus MockEnqueue(void* ctxPtr, const Gf2PolyPlan& plan, const Gf2PolyBuffers& buffers, void* stream)
{
    auto* ctx = static_cast<MockContext*>(ctxPtr);
    ctx->calls += 1;
    ctx->lastPlan = plan;
    ctx->lastStream = stream;
    if (ctx->returnStatus != Gf2PolyStatus::Success) {
        return ctx->returnStatus;
    }
    Gf2PolyParams params{};
    params.n = plan.tiling.totalRows;
    params.mBits = plan.tiling.mBits;
    params.mode = static_cast<Gf2PolyMode>(plan.tiling.opMode);
    params.hwCores = 40;
    return ComputeGf2PolyReference(
        params, static_cast<const uint8_t*>(buffers.a.readData), static_cast<const uint8_t*>(buffers.b.readData),
        static_cast<const uint8_t*>(buffers.t.readData), static_cast<const uint8_t*>(buffers.modPoly.readData),
        static_cast<uint8_t*>(buffers.y.writeData));
}

void TestAesRijndaelKat()
{
    // AES Rijndael GF(2^8): 0x57 * 0x83 mod (x^8 + x^4 + x^3 + x + 1) == 0xC1.
    const uint8_t a[1] = {0x57U};
    const uint8_t b[1] = {0x83U};
    const uint8_t mod[2] = {0x1BU, 0x01U};
    uint8_t yMr[1] = {0U};
    uint8_t yMul[2] = {0U, 0U};
    uint8_t yRed[1] = {0U};

    Gf2PolyParams pMr{1, 8, Gf2PolyMode::MulReduce, 40, mod, sizeof(mod)};
    CHECK_TRUE(ComputeGf2PolyReference(pMr, a, b, nullptr, mod, yMr) == Gf2PolyStatus::Success);
    CHECK_TRUE(yMr[0] == 0xC1U);

    Gf2PolyParams pMul{1, 8, Gf2PolyMode::Mul, 40, nullptr, 0};
    CHECK_TRUE(ComputeGf2PolyReference(pMul, a, b, nullptr, nullptr, yMul) == Gf2PolyStatus::Success);

    Gf2PolyParams pRed{1, 8, Gf2PolyMode::Reduce, 40, mod, sizeof(mod)};
    CHECK_TRUE(ComputeGf2PolyReference(pRed, nullptr, nullptr, yMul, mod, yRed) == Gf2PolyStatus::Success);
    CHECK_TRUE(yRed[0] == 0xC1U);
}

void TestAlgebraicIdentityForWidth(int32_t m)
{
    const size_t w = static_cast<size_t>(m >> 3);
    const size_t n = 19;
    std::vector<uint8_t> a(n * w);
    std::vector<uint8_t> b(n * w);
    std::vector<uint8_t> one(n * w, 0U);
    std::vector<uint8_t> mod(w + 1, 0U);
    for (size_t i = 0; i < a.size(); ++i) {
        a[i] = static_cast<uint8_t>((i * 97U + 31U) & 0xFFU);
        b[i] = static_cast<uint8_t>((i * 53U + 149U) & 0xFFU);
    }
    for (size_t r = 0; r < n; ++r) {
        one[r * w] = 1U;
    }
    for (size_t j = 0; j < w; ++j) {
        mod[j] = static_cast<uint8_t>(((j * 37U + 0x87U) & 0xFFU) | 1U);
    }
    mod[w] = 1U;

    std::vector<uint8_t> prod(n * 2 * w, 0U);
    std::vector<uint8_t> rem1(n * w, 0U);
    std::vector<uint8_t> rem2(n * w, 0U);
    std::vector<uint8_t> idOut(n * w, 0U);

    Gf2PolyParams pMul{static_cast<int64_t>(n), m, Gf2PolyMode::Mul, 40, nullptr, 0};
    Gf2PolyParams pRed{static_cast<int64_t>(n), m, Gf2PolyMode::Reduce, 40, mod.data(), mod.size()};
    Gf2PolyParams pMr{static_cast<int64_t>(n), m, Gf2PolyMode::MulReduce, 40, mod.data(), mod.size()};

    CHECK_TRUE(
        ComputeGf2PolyReference(pMul, a.data(), b.data(), nullptr, nullptr, prod.data()) == Gf2PolyStatus::Success);
    CHECK_TRUE(
        ComputeGf2PolyReference(pRed, nullptr, nullptr, prod.data(), mod.data(), rem1.data()) ==
        Gf2PolyStatus::Success);
    CHECK_TRUE(
        ComputeGf2PolyReference(pMr, a.data(), b.data(), nullptr, mod.data(), rem2.data()) == Gf2PolyStatus::Success);
    CHECK_TRUE(rem1 == rem2);

    CHECK_TRUE(
        ComputeGf2PolyReference(pMr, a.data(), one.data(), nullptr, mod.data(), idOut.data()) ==
        Gf2PolyStatus::Success);
    CHECK_TRUE(idOut == a);
}

void TestKnownAnswerVectors()
{
    TestAesRijndaelKat();
    for (int32_t m : {8, 32, 64, 128, 256}) {
        TestAlgebraicIdentityForWidth(m);
    }
}

void TestTilingValidationErrors()
{
    Gf2PolyTilingData td{};
    uint32_t key = 0;
    const char* err = nullptr;

    CHECK_TRUE(
        BuildGf2PolyTiling({16, 16, Gf2PolyMode::Mul, 40, nullptr, 0}, td, key, &err) ==
        Gf2PolyStatus::InvalidArgument);
    CHECK_TRUE(
        BuildGf2PolyTiling({0, 128, Gf2PolyMode::Mul, 40, nullptr, 0}, td, key, &err) == Gf2PolyStatus::InvalidShape);
    CHECK_TRUE(
        BuildGf2PolyTiling({kMaxGf2PolyBatch + 1, 128, Gf2PolyMode::Mul, 40, nullptr, 0}, td, key, &err) ==
        Gf2PolyStatus::InvalidShape);
    CHECK_TRUE(
        BuildGf2PolyTiling({16, 128, Gf2PolyMode::Mul, 0, nullptr, 0}, td, key, &err) ==
        Gf2PolyStatus::InvalidArgument);

    const uint8_t badMod[17] = {0x87U};
    CHECK_TRUE(
        BuildGf2PolyTiling({16, 128, Gf2PolyMode::MulReduce, 40, badMod, sizeof(badMod)}, td, key, &err) ==
        Gf2PolyStatus::InvalidModPoly);
    CHECK_TRUE(
        BuildGf2PolyTiling({16, 128, Gf2PolyMode::MulReduce, 40, badMod, 16}, td, key, &err) ==
        Gf2PolyStatus::InvalidModPoly);
}

void TestValidationAndErrors()
{
    TestTilingValidationErrors();
    const char* err = nullptr;
    std::vector<uint8_t> a(64, 1U);
    std::vector<uint8_t> b(64, 2U);
    std::vector<uint8_t> mod(5, 0U);
    mod[0] = 0xAFU;
    mod[4] = 1U;
    std::vector<uint8_t> y(64, 0U);

    Gf2PolyParams params{16, 32, Gf2PolyMode::MulReduce, 40, mod.data(), mod.size()};
    Gf2PolyBuffers bufs{};
    bufs.a = Gf2PolyBuffer::ReadOnly(a.data(), a.size());
    bufs.b = Gf2PolyBuffer::ReadOnly(b.data(), b.size());
    bufs.modPoly = Gf2PolyBuffer::ReadOnly(mod.data(), mod.size());
    bufs.y = Gf2PolyBuffer::ReadWrite(y.data(), y.size());

    CHECK_TRUE(LaunchGf2Poly(params, bufs, nullptr, nullptr, nullptr, &err) == Gf2PolyStatus::BackendUnavailable);

    MockContext ctx{};
    Gf2PolyBuffers smallBufs = bufs;
    smallBufs.y.bytes = 32;
    CHECK_TRUE(LaunchGf2Poly(params, smallBufs, MockEnqueue, &ctx, nullptr, &err) == Gf2PolyStatus::BufferTooSmall);

    Gf2PolyBuffers overlapBufs = bufs;
    overlapBufs.y = Gf2PolyBuffer::ReadWrite(a.data(), a.size());
    CHECK_TRUE(LaunchGf2Poly(params, overlapBufs, MockEnqueue, &ctx, nullptr, &err) == Gf2PolyStatus::InvalidArgument);

    int dummyStream = 7;
    CHECK_TRUE(LaunchGf2Poly(params, bufs, MockEnqueue, &ctx, &dummyStream, &err) == Gf2PolyStatus::Success);
    CHECK_TRUE(ctx.calls == 1);
    CHECK_TRUE(ctx.lastStream == &dummyStream);
}

void TestMulUsesAvailableCores()
{
    for (int32_t bits : {32, 64}) {
        for (int64_t cores : {24, 40}) {
            Gf2PolyPlan plan{};
            const Gf2PolyParams params{8193, bits, Gf2PolyMode::Mul, cores};
            CHECK_TRUE(PrepareGf2PolyLaunch(params, plan) == Gf2PolyStatus::Success);
            CHECK_TRUE(plan.launchBlockDim == static_cast<uint32_t>(cores));
        }
    }
}

void TestAll24TilingRoutes()
{
    const int32_t widths[] = {8, 32, 64, 128, 256};
    const Gf2PolyMode modes[] = {Gf2PolyMode::Mul, Gf2PolyMode::MulReduce, Gf2PolyMode::Reduce};
    const int64_t batches[] = {1, 31, 33, 64, 256, 4096, 16384, 65535, 65536, 262144, 1048576};

    std::set<uint32_t> observedRoutes;
    for (int32_t m : widths) {
        const size_t w = static_cast<size_t>(m >> 3);
        for (Gf2PolyMode mode : modes) {
            const size_t outRowBytes = (mode == Gf2PolyMode::Mul) ? (2 * w) : w;
            for (int64_t n : batches) {
                Gf2PolyPlan plan{};
                Gf2PolyParams params{n, m, mode, 40, nullptr, 0};
                CHECK_TRUE(PrepareGf2PolyLaunch(params, plan) == Gf2PolyStatus::Success);
                CHECK_TRUE(plan.launchBlockDim >= 1U && plan.launchBlockDim <= 40U);
                CHECK_TRUE(plan.tiling.usedCores == static_cast<int32_t>(plan.launchBlockDim));
                if (plan.launchBlockDim > 1U) {
                    CHECK_TRUE((static_cast<size_t>(plan.tiling.coreAlign) * outRowBytes) % 32U == 0U);
                }
                observedRoutes.insert(plan.routeKey);
            }
        }
    }
    CHECK_TRUE(observedRoutes.size() == 24U);
}

} // namespace

int main()
{
    TestKnownAnswerVectors();
    TestValidationAndErrors();
    TestMulUsesAvailableCores();
    TestAll24TilingRoutes();
    std::printf("[PASS] gf2_poly_host_test passed all KAT, validation, and 24-route tiling checks.\n");
    return 0;
}
