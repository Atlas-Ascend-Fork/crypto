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
 * AscendC tiling / ABI aggregate types (batch host/device contract).
 *
 * Notes:
 *   - structs must stay in the global namespace so the CANN launcher can emit pointer-based host APIs.
 *   - GM layout: tile / AIV / coefficient / lane, so two AIVs do not contend for one cache line.
 *   - 950 batch path: one host API carries tiling fields for batch independent requests.
 * See the component README for the batch contract.
 */
#ifndef ASCEND_PQC_TILING_HPP
#define ASCEND_PQC_TILING_HPP

#include <cstdint>

// GM layout for every input/output is:
//   [tile][AIV=2][coefficient=256][lane=lanesPerAiv]
// The layout is deliberate: a butterfly block is contiguous in GM/UB and the
// two AIVs never contend for a cache line.
//
// Keep this kernel ABI type in the global namespace.  AscendC's launcher
// generator recognizes a global aggregate and emits a forward declaration plus
// a pointer-based host API.  Namespaced aggregates are not supported by the
// CANN 8.5 host-stub generator.
struct PqcPolyTiling {
    int32_t batch;
    int32_t lanesPerAiv;
    int32_t tileCount;
    int32_t coreCount;
    int32_t op;
};

struct PqcPolyvecTiling {
    int32_t batch;
    int32_t lanesPerAiv;
    int32_t vectorLength;
    int32_t tileCount;
    int32_t coreCount;
    int32_t op;
};

// One AIV owns one complete signing candidate in the fused rejection kernel.
// Inputs and outputs are request-major so that s1/s2/t0 stay contiguous while
// the AIV reuses them for both 128-coefficient depth-prior passes.
struct PqcMldsaRejectTiling {
    int32_t batch;
    int32_t k;
    int32_t l;
    int32_t tau;
    int32_t gamma1;
    int32_t gamma2;
    int32_t beta;
    int32_t inputStride;
    int32_t outputStride;
    int32_t coreCount;
};

// A seeded KeyGen stays resident on the device across seven ordered stages.
// Only this compact, public shape descriptor crosses the launch ABI; all
// secret/intermediate offsets are fixed in the kernel workspace layout.
struct PqcMldsaKeygenTiling {
    int32_t parameterSet;
    int32_t k;
    int32_t l;
    int32_t eta;
    int32_t stage;
    int32_t coreCount;
    int32_t publicKeyBytes;
    int32_t secretKeyBytes;
    int32_t etaPackedBytes;
    int32_t batch;
    int32_t shakeStates; // 1: scalar; 2..64: independent states per AIV
};

struct PqcMldsaCubeBridgeTiling {
    int32_t batch;
    int32_t coreCount;
    int32_t k;
    int32_t l;
    int32_t operation; // 0 pack s1; 1 scatter NTT; 2 row sum; 3 round INTT+s2
};

// Complete ML-DSA-44/65/87 Sign/Verify device flow. The public inputs are
// copied once and the shape travels with each launch. status[0:2] returns
// result/attempt information; optional profiling uses the higher slots.
struct PqcMldsaFlowTiling {
    int32_t operation;
    int32_t messageBytes;
    int32_t contextBytes;
    int32_t maxAttempts;
    int32_t coreCount;
    int32_t profile;
    int32_t startAttempt;
    int32_t parameterSet;
    int32_t k;
    int32_t l;
    int32_t eta;
    int32_t tau;
    int32_t gamma1;
    int32_t gamma2;
    int32_t beta;
    int32_t omega;
    int32_t publicKeyBytes;
    int32_t secretKeyBytes;
    int32_t signatureBytes;
    int32_t ctildeBytes;
    int32_t etaPackedBytes;
    int32_t zPackedBytes;
    int32_t w1PackedBytes;
};

static_assert(sizeof(PqcPolyTiling) == 20, "PqcPolyTiling ABI changed");
static_assert(sizeof(PqcPolyvecTiling) == 24, "PqcPolyvecTiling ABI changed");
static_assert(sizeof(PqcMldsaRejectTiling) == 40, "PqcMldsaRejectTiling ABI changed");
static_assert(sizeof(PqcMldsaKeygenTiling) == 44, "PqcMldsaKeygenTiling ABI changed");
static_assert(sizeof(PqcMldsaFlowTiling) == 92, "PqcMldsaFlowTiling ABI changed");

namespace ascend_pqc {

constexpr int32_t kPolynomialDegree = 256;
constexpr int32_t kAivPerAic = 2;

// ML-DSA root payload shared by the host runtime and mldsa_poly kernel.
// The first 256 entries are the ordinary bit-reversed NTT roots used by the
// generic lane-parallel path.  For a one-polynomial-per-AIV latency path, each
// len=8/4/2/1 stage packs its 128 butterfly pairs independently, performs one
// wide SIMD butterfly, and restores natural order before the next stage.  Its
// vector-expanded forward/inverse roots and all byte-offset Gather/restore
// tables are immutable parts of this payload.
constexpr int32_t kMldsaBaseRootCount = 256;
constexpr int32_t kMldsaSmallStageCount = 4;
constexpr int32_t kMldsaSmallStageElements = 128;
constexpr int32_t kMldsaStagePackedElements = kPolynomialDegree;
constexpr int32_t kMldsaForwardSmallRootOffset = kMldsaBaseRootCount;
constexpr int32_t kMldsaInverseSmallRootOffset =
    kMldsaForwardSmallRootOffset + kMldsaSmallStageCount * kMldsaSmallStageElements;
constexpr int32_t kMldsaForwardWideRootOffset =
    kMldsaInverseSmallRootOffset + kMldsaSmallStageCount * kMldsaSmallStageElements;
constexpr int32_t kMldsaInverseWideRootOffset =
    kMldsaForwardWideRootOffset + kMldsaSmallStageCount * kMldsaSmallStageElements;
constexpr int32_t kMldsaRootValueCount = kMldsaInverseWideRootOffset + kMldsaSmallStageCount * kMldsaSmallStageElements;
constexpr int32_t kMldsaBalancedDigitCount = 4;
constexpr int32_t kMldsaBalancedRootOffset = kMldsaRootValueCount;
constexpr int32_t kMldsaGatherLutOffset = kMldsaBalancedRootOffset + kMldsaBalancedDigitCount * kMldsaRootValueCount;
constexpr int32_t kMldsaGatherLutElements = kMldsaSmallStageCount * kMldsaStagePackedElements;
constexpr int32_t kMldsaRestoreLutLocalOffset = kMldsaGatherLutElements;
constexpr int32_t kMldsaStageLutElements = 2 * kMldsaGatherLutElements;
constexpr int32_t kMldsaRejectRotationLutOffset = kMldsaGatherLutOffset + kMldsaStageLutElements;
constexpr int32_t kMldsaRejectRotationLutElements = kPolynomialDegree * kPolynomialDegree;
constexpr int32_t kMldsaKeccakTableOffset = kMldsaRejectRotationLutOffset + kMldsaRejectRotationLutElements;
constexpr int32_t kMldsaKeccakTableElements = 38 * 64;
constexpr int32_t kMldsaRootPayloadElements = kMldsaKeccakTableOffset + kMldsaKeccakTableElements;

enum class PolyOp : int32_t {
    ForwardNtt = 0,
    InverseNtt = 1,
    Pointwise = 2,
    PointwiseInverseNtt = 3,
};

enum class MldsaKeygenStage : int32_t {
    SeedExpand = 0,
    Sample = 1,
    S1Ntt = 2,
    MatrixPointwise = 3,
    MatrixProduct = 4,
    PackT = 5,
    PublicKeyHash = 6,
};

// Fixed device-workspace ABI.  The maximum ML-DSA-87 shapes are reserved so
// one allocation is reused by all parameter sets and every offset is known at
// compile time by both host and kernel.
constexpr int32_t kMldsaKeygenSeedBytes = 128;
constexpr int32_t kMldsaMaximumK = 8;
constexpr int32_t kMldsaMaximumL = 7;
constexpr int32_t kMldsaMaximumMatrixPolys = kMldsaMaximumK * kMldsaMaximumL;
constexpr int32_t kMldsaKeygenSeedOffset = 0;
constexpr int32_t kMldsaKeygenMatrixOffset = kMldsaKeygenSeedBytes;
constexpr int32_t kMldsaKeygenS1Offset =
    kMldsaKeygenMatrixOffset + kMldsaMaximumMatrixPolys * kPolynomialDegree * sizeof(int32_t);
constexpr int32_t kMldsaKeygenS2Offset = kMldsaKeygenS1Offset + kMldsaMaximumL * kPolynomialDegree * sizeof(int32_t);
constexpr int32_t kMldsaKeygenT0Offset = kMldsaKeygenS2Offset + kMldsaMaximumK * kPolynomialDegree * sizeof(int32_t);
constexpr int32_t kMldsaKeygenT1Offset = kMldsaKeygenT0Offset + kMldsaMaximumK * kPolynomialDegree * sizeof(int32_t);
constexpr int32_t kMldsaKeygenWorkspaceBytes =
    kMldsaKeygenT1Offset + kMldsaMaximumK * kPolynomialDegree * sizeof(int32_t);

enum class MldsaFlowOperation : int32_t {
    Sign = 0,
    Verify = 1,
    ExpandMatrix = 2,
    PrepareSign = 3,
    VerifyBatch44 = 4,
    SignIndependent = 5,
    VerifyIndependent = 6,
};

// The full-flow kernel keeps long-lived vectors in GM and operates on one
// coefficient-SIMD polynomial at a time in UB. The layout deliberately uses
// a fixed 128 KiB workspace so no secret-dependent allocation occurs.
// Fixed maximum-shape layout. Smaller parameter sets use prefixes within each
// region, so every parameter set shares one host allocation and kernel ABI.
constexpr int32_t kMldsaFlowMatrixPoly = 0; // 8 * 7 polynomials
constexpr int32_t kMldsaFlowS1Poly = 56;    // 7 polynomials
constexpr int32_t kMldsaFlowS2Poly = 63;    // 8 polynomials
constexpr int32_t kMldsaFlowT0Poly = 71;    // 8 polynomials
constexpr int32_t kMldsaFlowYPoly = 79;     // 7 polynomials
constexpr int32_t kMldsaFlowW0Poly = 86;    // 8 polynomials
constexpr int32_t kMldsaFlowW1Poly = 94;    // 8 polynomials
constexpr int32_t kMldsaFlowCpPoly = 102;   // 1 polynomial
constexpr int32_t kMldsaFlowYHatPoly = 103; // 7 polynomials
constexpr int32_t kMldsaFlowCt0Poly = 110;  // 8 response/hint polynomials
constexpr int32_t kMldsaFlowPolynomialCount = 118;
constexpr int32_t kMldsaFlowSharedSeedOffset = kMldsaFlowPolynomialCount * kPolynomialDegree * sizeof(int32_t);
constexpr int32_t kMldsaFlowSharedSeedBytes = 288;
constexpr int32_t kMldsaFlowPackedW1Offset = kMldsaFlowSharedSeedOffset + kMldsaFlowSharedSeedBytes;
constexpr int32_t kMldsaFlowPackedW1Bytes = kMldsaMaximumK * 192;
constexpr int32_t kMldsaFlowControlOffset = kMldsaFlowPackedW1Offset + kMldsaFlowPackedW1Bytes;
constexpr int32_t kMldsaFlowFlagOffset = kMldsaFlowControlOffset + 32;
constexpr int32_t kMldsaFlowMaximumSignWorkers = 12;
constexpr int32_t kMldsaFlowMaximumResponseTasks = kMldsaMaximumL + 2 * kMldsaMaximumK;
constexpr int32_t kMldsaFlowSyncOffset = kMldsaFlowFlagOffset + kMldsaFlowMaximumResponseTasks * 32;
constexpr int32_t kMldsaFlowMaximumPrepareWorkers = 16;
constexpr int32_t kMldsaFlowWorkspaceBytes = 128 * 1024;
static_assert(
    kMldsaFlowSyncOffset + kMldsaFlowMaximumPrepareWorkers * 32 <= kMldsaFlowWorkspaceBytes,
    "ML-DSA flow workspace layout exceeds 128 KiB");

using PolyTiling = ::PqcPolyTiling;

inline bool IsValid(const PolyTiling& t)
{
    return t.batch > 0 && t.lanesPerAiv > 0 && t.batch == t.tileCount * kAivPerAic * t.lanesPerAiv && t.coreCount > 0 &&
           t.coreCount <= t.tileCount && t.op >= static_cast<int32_t>(PolyOp::ForwardNtt) &&
           t.op <= static_cast<int32_t>(PolyOp::PointwiseInverseNtt);
}

inline int64_t ElementCount(const PolyTiling& t) { return static_cast<int64_t>(t.batch) * kPolynomialDegree; }

} // namespace ascend_pqc

#endif
