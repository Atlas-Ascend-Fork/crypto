/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_NTT_FHE_INTERNAL_H
#define CANN_CRYPTO_NTT_FHE_INTERNAL_H

#include <cstddef>
#include <cstdint>
#include <vector>

#include "ntt_fhe_ops.h"

namespace cann_crypto::ntt_fhe {

constexpr uint64_t kMinN = 32;
constexpr uint64_t kVectorMinN = 256;
constexpr uint64_t kMatrixN = 65536;
constexpr uint64_t kMaxLimbs = 128;
constexpr uint64_t kMaxMatrixBatch = 2047;
constexpr uint32_t kMaxPrimeExclusive = 0x80000000U;

enum class Status : int32_t {
    Success = 0,
    InvalidArgument = 1,
    InvalidShape = 2,
    InvalidModulus = 3,
};

enum class ExecutionPath : uint32_t {
    ScalarFallback = 0,
    VectorButterfly = 1,
    CubeMatrix4Step = 2,
};

struct NttFheParams {
    uint64_t n = 0;
    uint64_t batch = 0;
    uint64_t limbs = 0;
    uint64_t inputLimbs = 0;
    bool inverse = false;
    bool preferCubeMatrix = true;
    std::vector<uint32_t> primes;
};

struct NttFhePlan {
    ExecutionPath path = ExecutionPath::ScalarFallback;
    uint64_t n = 0;
    uint64_t batch = 0;
    uint64_t limbs = 0;
    uint64_t inputLimbs = 0;
    bool inverse = false;
    size_t workspaceBytes = 0;
};

struct RootTables {
    std::vector<uint32_t> fwdRoots;
    std::vector<uint32_t> fwdShoup;
    std::vector<uint32_t> invRoots;
    std::vector<uint32_t> invShoup;
    std::vector<uint64_t> mu;
    std::vector<uint32_t> primitive2nRoots;
};

bool IsPrimeU32(uint32_t value);
uint32_t PowModU32(uint64_t base, uint64_t exp, uint32_t q);
uint32_t InvModU32(uint32_t value, uint32_t q);
uint32_t FindPrimitive2nRoot(uint64_t n, uint32_t q);
uint64_t ComputeBarrettMu(uint32_t q);

Status ValidateParams(const NttFheParams& params, const char** error = nullptr);
Status PreparePlan(const NttFheParams& params, NttFhePlan& plan, const char** error = nullptr);
Status BuildRootTables(
    uint64_t n, const std::vector<uint32_t>& primes, RootTables& tables, const char** error = nullptr);

} // namespace cann_crypto::ntt_fhe

#endif // CANN_CRYPTO_NTT_FHE_INTERNAL_H
