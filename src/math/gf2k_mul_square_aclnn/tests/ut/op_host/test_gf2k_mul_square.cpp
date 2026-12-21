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
#include <cstddef>
#include <cstdint>
#include <iostream>

#include "gf2k_mul_square_scalar.h"
#include "gf2k_mul_square_tiling_data.h"
#include "reference.h"

namespace {

using Gf2kMulSquareRef::Bytes;
using Gf2kMulSquareRef::CarrylessMul;
using Gf2kMulSquareRef::Gf2kModulus;
using Gf2kMulSquareRef::PolyMod;

uint64_t NextRand64(uint64_t& state)
{
    state ^= state << 13U;
    state ^= state >> 7U;
    state ^= state << 17U;
    return state;
}

bool CheckGf256AllPairs()
{
    const Bytes mod8 = Gf2kModulus(8);
    for (uint32_t i = 0U; i < 256U; ++i) {
        const auto a = static_cast<uint8_t>(i);
        const uint8_t sqExp = PolyMod(CarrylessMul(&a, &a, 1U), mod8)[0];
        const uint8_t sqAct = Gf2kScalar::Square8Mod11B(a);
        if (sqAct != sqExp || sqAct != Gf2kScalar::Mul8Mod11B(a, a)) {
            std::cerr << "GF(2^8) square mismatch for " << i << '\n';
            return false;
        }
        for (uint32_t j = 0U; j < 256U; ++j) {
            const auto b = static_cast<uint8_t>(j);
            const uint8_t exp = PolyMod(CarrylessMul(&a, &b, 1U), mod8)[0];
            const uint8_t act = Gf2kScalar::Mul8Mod11B(a, b);
            if (act != exp || (i == 0x57U && j == 0x83U && act != 0xC1U)) {
                std::cerr << "GF(2^8) mul mismatch for " << i << " and " << j << '\n';
                return false;
            }
        }
    }
    return true;
}

void StoreU64Le(uint8_t* dst, uint64_t val)
{
    for (size_t i = 0U; i < 8U; ++i) {
        dst[i] = static_cast<uint8_t>((val >> (8U * i)) & 0xFFULL);
    }
}

uint64_t LoadU64Le(const uint8_t* src)
{
    uint64_t val = 0ULL;
    for (size_t i = 0U; i < 8U; ++i) {
        val |= static_cast<uint64_t>(src[i]) << (8U * i);
    }
    return val;
}

bool CheckOne128Pair(uint64_t a0, uint64_t a1, uint64_t b0, uint64_t b1, const Bytes& mod128)
{
    std::array<uint8_t, 16> aBytes{};
    std::array<uint8_t, 16> bBytes{};
    StoreU64Le(aBytes.data(), a0);
    StoreU64Le(aBytes.data() + 8U, a1);
    StoreU64Le(bBytes.data(), b0);
    StoreU64Le(bBytes.data() + 8U, b1);

    uint64_t mul0 = 0ULL;
    uint64_t mul1 = 0ULL;
    Gf2kScalar::Mul128Mod87(a0, a1, b0, b1, mul0, mul1);
    const Bytes mulRef = PolyMod(CarrylessMul(aBytes.data(), bBytes.data(), 16U), mod128);
    if (mul0 != LoadU64Le(mulRef.data()) || mul1 != LoadU64Le(mulRef.data() + 8U)) {
        return false;
    }

    uint64_t sq0 = 0ULL;
    uint64_t sq1 = 0ULL;
    Gf2kScalar::Square128Mod87(a0, a1, sq0, sq1);
    const Bytes sqRef = PolyMod(CarrylessMul(aBytes.data(), aBytes.data(), 16U), mod128);
    return (sq0 == LoadU64Le(sqRef.data())) && (sq1 == LoadU64Le(sqRef.data() + 8U));
}

bool CheckGf128UnitBits(const Bytes& mod128)
{
    for (uint32_t bit = 0U; bit < 128U; ++bit) {
        const uint64_t a0 = (bit < 64U) ? (1ULL << bit) : 0ULL;
        const uint64_t a1 = (bit >= 64U) ? (1ULL << (bit - 64U)) : 0ULL;
        const uint64_t b0 = (bit < 64U) ? (1ULL << (63U - bit)) : 0x87ULL;
        const uint64_t b1 = (bit >= 64U) ? (1ULL << (127U - bit)) : 0x1ULL;
        if (!CheckOne128Pair(a0, a1, b0, b1, mod128)) {
            std::cerr << "GF(2^128) unit-bit mismatch at bit " << bit << '\n';
            return false;
        }
    }
    return true;
}

bool CheckGf128Vectors()
{
    const Bytes mod128 = Gf2kModulus(128);
    if (!CheckOne128Pair(0ULL, 0ULL, 0ULL, 0ULL, mod128) || !CheckOne128Pair(1ULL, 0ULL, ~0ULL, ~0ULL, mod128) ||
        !CheckOne128Pair(~0ULL, ~0ULL, ~0ULL, ~0ULL, mod128) ||
        !CheckOne128Pair(0ULL, 1ULL << 63U, 0ULL, 1ULL << 63U, mod128)) {
        std::cerr << "GF(2^128) edge vector mismatch\n";
        return false;
    }
    if (!CheckGf128UnitBits(mod128)) {
        return false;
    }
    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    for (uint32_t i = 0U; i < 512U; ++i) {
        const uint64_t a0 = NextRand64(rng);
        const uint64_t a1 = NextRand64(rng);
        const uint64_t b0 = NextRand64(rng);
        const uint64_t b1 = NextRand64(rng);
        if (!CheckOne128Pair(a0, a1, b0, b1, mod128)) {
            std::cerr << "GF(2^128) random vector mismatch at iter " << i << '\n';
            return false;
        }
    }
    return true;
}

struct UnpackedTiling {
    uint32_t totalN = 0U;
    uint32_t chunksPerCore = 0U;
    uint32_t remChunks = 0U;
    uint32_t alignRows = 0U;
};

UnpackedTiling ReadUnpacked(const Gf2kMulSquareTilingData& data)
{
    UnpackedTiling out{};
    Gf2kTiling::UnpackTilingWord(data, out.totalN, out.chunksPerCore, out.remChunks, out.alignRows);
    return out;
}

bool VerifyScheduleCase(int64_t n, int64_t k, bool isSq, uint32_t expectedMode)
{
    Gf2kTiling::SchedulePlan plan{};
    if (!Gf2kTiling::BuildSchedulePlan(n, k, isSq, 40, plan)) {
        return false;
    }
    const UnpackedTiling u = ReadUnpacked(plan.data);
    const uint64_t totalChunks = static_cast<uint64_t>(u.chunksPerCore) * plan.blockDim + u.remChunks;
    if (plan.schMode != expectedMode || u.totalN != static_cast<uint32_t>(n) ||
        totalChunks * u.alignRows < static_cast<uint64_t>(n)) {
        std::cerr << "Schedule mismatch for N=" << n << " k=" << k << '\n';
        return false;
    }
    return true;
}

bool CheckLargeUnpackedSchedule()
{
    const int64_t bigN = (1LL << 24) + 33LL;
    Gf2kTiling::SchedulePlan plan{};
    if (!Gf2kTiling::BuildSchedulePlan(bigN, 8, false, 40, plan) || plan.data.packed0 != 0ULL) {
        return false;
    }
    const UnpackedTiling u = ReadUnpacked(plan.data);
    return (u.totalN == static_cast<uint32_t>(bigN)) && (u.alignRows == 32U);
}

bool CheckTilingAndSafeMath()
{
    static_assert(sizeof(Gf2kMulSquareTilingData) == 24U, "Tiling data size");
    static_assert(offsetof(Gf2kMulSquareTilingData, alignRows) == 20U, "Tiling offset");
    static_assert(Gf2kTiling::SafeDivU32(10U, 0U) == 0U && Gf2kTiling::SafeModU32(10U, 0U) == 0U);
    static_assert(Gf2kTiling::SafeCeilDivU32(10U, 0U) == 0U && Gf2kTiling::SafeCeilDivU32(10U, 3U) == 4U);
    static_assert(Gf2kTiling::SafeDivU64(10ULL, 0ULL) == 0ULL && Gf2kTiling::SafeCeilDivI64(10, 0) == 0);

    Gf2kTiling::SchedulePlan plan{};
    if (Gf2kTiling::BuildSchedulePlan(0, 8, false, 40, plan) ||
        Gf2kTiling::BuildSchedulePlan(16, 64, false, 40, plan) ||
        Gf2kTiling::BuildSchedulePlan(16, 8, false, 0, plan)) {
        return false;
    }

    struct CaseSpec {
        int64_t n;
        int64_t k;
        bool isSq;
        uint32_t expectedMode;
    };
    const CaseSpec cases[11] = {
        {1, 8, false, Gf2kTiling::kModeTinyK8Mul},        {262144, 8, false, Gf2kTiling::kModeK8Mul},
        {524288, 8, true, Gf2kTiling::kModeK8Sq},         {32, 128, false, Gf2kTiling::kModeTinyK128Mul},
        {262144, 128, false, Gf2kTiling::kModeK128Mul},   {32, 128, true, Gf2kTiling::kModeTinyK128Sq},
        {262144, 128, true, Gf2kTiling::kModeK128Sq},     {4096, 128, false, Gf2kTiling::kModeVec32K128Mul},
        {4096, 8, false, Gf2kTiling::kModeK8MulSingle},   {4096, 8, true, Gf2kTiling::kModeK8SqSingle},
        {4096, 128, true, Gf2kTiling::kModeK128SqSingle},
    };
    for (const auto& c : cases) {
        if (!VerifyScheduleCase(c.n, c.k, c.isSq, c.expectedMode)) {
            return false;
        }
    }
    return CheckLargeUnpackedSchedule();
}

} // namespace

int main()
{
    if (!CheckGf256AllPairs() || !CheckGf128Vectors() || !CheckTilingAndSafeMath()) {
        return 1;
    }
    std::cout << "All 65536 GF(2^8) pairs, GF(2^128) vectors, and 11-key tiling invariants passed.\n";
    return 0;
}
