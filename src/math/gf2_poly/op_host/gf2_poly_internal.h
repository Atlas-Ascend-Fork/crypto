/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_GF2_POLY_INTERNAL_H
#define CANN_CRYPTO_GF2_POLY_INTERNAL_H

#include <cstddef>
#include <cstdint>
#include "op_kernel/gf2_poly_tiling_data.h"

namespace cann_crypto::gf2_poly {

// Internal C++17 math engine interface, not the public stable C ABI.
// Operands use little-endian byte order: byte j bit k represents the coefficient of x^(8*j + k).
constexpr int64_t kMaxGf2PolyBatch = 1LL << 20;

enum class Gf2PolyMode : int32_t {
    Mul = 0,
    MulReduce = 1,
    Reduce = 2,
};

enum class Gf2PolyStatus : int32_t {
    Success = 0,
    InvalidArgument = 1,
    InvalidShape = 2,
    InvalidModPoly = 3,
    BufferTooSmall = 4,
    BackendUnavailable = 5,
    LaunchFailed = 6,
};

struct Gf2PolyParams {
    int64_t n = 0;
    int32_t mBits = 128;
    Gf2PolyMode mode = Gf2PolyMode::MulReduce;
    int64_t hwCores = 40;
    const uint8_t* hostModPoly = nullptr;
    size_t hostModPolyBytes = 0;
};

struct Gf2PolyPlan {
    Gf2PolyTilingData tiling{};
    uint32_t launchBlockDim = 0;
    uint32_t routeKey = 0;
    size_t aBytes = 0;
    size_t bBytes = 0;
    size_t tBytes = 0;
    size_t modPolyBytes = 0;
    size_t yBytes = 0;
};

struct Gf2PolyBuffer {
    const void* readData = nullptr;
    void* writeData = nullptr;
    size_t bytes = 0;

    static Gf2PolyBuffer ReadOnly(const void* ptr, size_t size) { return {ptr, nullptr, size}; }

    static Gf2PolyBuffer ReadWrite(void* ptr, size_t size) { return {ptr, ptr, size}; }
};

struct Gf2PolyBuffers {
    Gf2PolyBuffer a{};
    Gf2PolyBuffer b{};
    Gf2PolyBuffer t{};
    Gf2PolyBuffer modPoly{};
    Gf2PolyBuffer y{};
};

using Gf2PolyEnqueue =
    Gf2PolyStatus (*)(void* backendContext, const Gf2PolyPlan& plan, const Gf2PolyBuffers& buffers, void* stream);

Gf2PolyStatus BuildGf2PolyTiling(
    const Gf2PolyParams& params, Gf2PolyTilingData& tiling, uint32_t& routeKey, const char** error = nullptr);

Gf2PolyStatus PrepareGf2PolyLaunch(const Gf2PolyParams& params, Gf2PolyPlan& plan, const char** error = nullptr);

Gf2PolyStatus LaunchGf2Poly(
    const Gf2PolyParams& params, const Gf2PolyBuffers& buffers, Gf2PolyEnqueue enqueue, void* backendContext,
    void* stream, const char** error = nullptr);

// Link cann_crypto_gf2_poly_device for native Ascend C kernel launch.
// Device buffers remain caller-owned until the supplied ACL stream completes; this wrapper never synchronizes.
Gf2PolyStatus LaunchGf2Poly(
    const Gf2PolyParams& params, const Gf2PolyBuffers& buffers, void* stream, const char** error = nullptr);

// Independent Host reference implementation for KAT and differential verification.
Gf2PolyStatus ComputeGf2PolyReference(
    const Gf2PolyParams& params, const uint8_t* a, const uint8_t* b, const uint8_t* t, const uint8_t* modPoly,
    uint8_t* y, const char** error = nullptr);

} // namespace cann_crypto::gf2_poly

#endif
