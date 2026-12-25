/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/**
 * Additional tiling for the ML-KEM Encaps noise fast path, paired with PqcMlkemFlowTiling.
 *
 * Describes noise/cache layout, eta, and per-request task counts for the encnoise / noise_cube
 * kernels. Any change to this structure must stay in sync with host packing and every device copy.
 */
#pragma once
#include <stdint.h>

// Same rule as mlkem_flow_tiling.hpp: only kernel translation units mark these __aicore__.
#if defined(MLKEM_KERNEL_TU) && defined(__aicore__)
#define MLKEM_HOST_DEVICE __aicore__
#else
#define MLKEM_HOST_DEVICE
#endif

// Separate versioned ABI. Never interpret KeyGen noise bits as Encaps caches.
// Modes1/2 raw is [batch][2*k+1][256]; mode4 raw is E-only [batch][k+1][256].
// Rhat is dense [batch*k][256]; mode4 never stores a redundant raw R cache.
// Exactly k polynomials per request can reach the Cube NTT.
struct PqcMlkemEncapsNoiseTiling {
    uint32_t version, descriptorBytes, parameter, batch, blocks, mode, k, rawPer;
    uint64_t totalBytes, krOffset, rawOffset, rhatOffset, krBytes, rawBytes, rhatBytes, reserved;
};
static_assert(sizeof(PqcMlkemEncapsNoiseTiling) == 96, "Encaps noise ABI changed");

namespace pqc_mlkem_encnoise {
constexpr uint32_t kVersion = 1;
constexpr uint64_t kPolyBytes = 1024;
MLKEM_HOST_DEVICE inline bool Add(uint64_t a, uint64_t b, uint64_t& out) {
    if (a > UINT64_MAX - b)
        return false;
    out = a + b;
    return true;
}
MLKEM_HOST_DEVICE inline bool Mul(uint64_t a, uint64_t b, uint64_t& out) {
    if (b == 0) {
        out = 0;
        return true;
    }
    if (a > UINT64_MAX / b)
        return false;
    out = a * b;
    return true;
}
MLKEM_HOST_DEVICE inline bool MakeArgsOk(uint32_t parameter, uint32_t batch, uint32_t blocks, uint32_t mode) {
    if (parameter != 512 && parameter != 768 && parameter != 1024)
        return false;
    if (!batch || batch > 65536)
        return false;
    if (!blocks || blocks > batch || blocks > 2048)
        return false;
    return mode == 1 || mode == 2 || mode == 4;
}
MLKEM_HOST_DEVICE inline bool Make(uint32_t parameter,
                                   uint32_t batch,
                                   uint32_t blocks,
                                   uint32_t mode,
                                   PqcMlkemEncapsNoiseTiling& out) {
    if (!MakeArgsOk(parameter, batch, blocks, mode))
        return false;
    PqcMlkemEncapsNoiseTiling t{};
    t.version = kVersion;
    t.descriptorBytes = sizeof(t);
    t.parameter = parameter;
    t.batch = batch;
    t.blocks = blocks;
    t.mode = mode;
    t.k = parameter == 512 ? 2 : parameter == 768 ? 3 : 4;
    t.rawPer = mode == 4 ? t.k + 1 : 2 * t.k + 1;
    uint64_t polynomials = 0;
    if (!Mul(batch, 64, t.krBytes) || !Mul(batch, t.rawPer, polynomials) ||
        !Mul(polynomials, kPolyBytes, t.rawBytes))
        return false;
    // Mode1 is the split-vector control; mode2 adds only the k R transforms.
    if ((mode == 2 || mode == 4) &&
        (!Mul(batch, t.k, polynomials) || !Mul(polynomials, kPolyBytes, t.rhatBytes)))
        return false;
    t.krOffset = 0;
    t.rawOffset = t.krBytes;
    if (!Add(t.rawOffset, t.rawBytes, t.rhatOffset) ||
        !Add(t.rhatOffset, t.rhatBytes, t.totalBytes))
        return false;
    out = t;
    return true;
}
MLKEM_HOST_DEVICE inline bool Valid(const PqcMlkemEncapsNoiseTiling& t) {
    PqcMlkemEncapsNoiseTiling expected{};
    return Make(t.parameter, t.batch, t.blocks, t.mode, expected) &&
           t.version == expected.version && t.descriptorBytes == expected.descriptorBytes &&
           t.k == expected.k && t.rawPer == expected.rawPer &&
           t.totalBytes == expected.totalBytes && t.krOffset == expected.krOffset &&
           t.rawOffset == expected.rawOffset && t.rhatOffset == expected.rhatOffset &&
           t.krBytes == expected.krBytes && t.rawBytes == expected.rawBytes &&
           t.rhatBytes == expected.rhatBytes && !t.reserved;
}
MLKEM_HOST_DEVICE inline bool NoiseOffset(
    const PqcMlkemEncapsNoiseTiling& t, uint32_t request, int nonce, int eta, uint64_t& offset) {
    if (request >= t.batch || nonce < 0 || uint32_t(nonce) >= 2 * t.k + 1 ||
        eta != (uint32_t(nonce) < t.k && t.k == 2 ? 3 : 2))
        return false;
    if ((t.mode == 2 || t.mode == 4) && uint32_t(nonce) < t.k)
        offset = t.rhatOffset + (uint64_t(request) * t.k + uint32_t(nonce)) * kPolyBytes;
    else
        offset =
            t.rawOffset +
            (uint64_t(request) * t.rawPer + uint32_t(nonce) - (t.mode == 4 ? t.k : 0)) * kPolyBytes;
    return offset <= t.totalBytes && kPolyBytes <= t.totalBytes - offset;
}
MLKEM_HOST_DEVICE inline bool SkipRForward(const PqcMlkemEncapsNoiseTiling& t,
                                           uintptr_t rBase,
                                           uintptr_t polynomial,
                                           bool inverse) {
    return (t.mode == 2 || t.mode == 4) && !inverse && polynomial >= rBase &&
           uint64_t(polynomial - rBase) < uint64_t(t.k) * kPolyBytes &&
           (polynomial - rBase) % kPolyBytes == 0;
}
} // namespace pqc_mlkem_encnoise
