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
#include <array>
#include <cstdint>
#include <iostream>
#include <vector>
#include "bit_plane_transform_scalar.h"
#include "bit_plane_transform_tiling_data.h"
#include "reference.h"

namespace {

using BitPlaneTransformTest::Bytes;
using BitPlaneTransformTest::Inverse;
using BitPlaneTransformTest::MakePattern;
using BitPlaneTransformTest::Transpose;

void BytesToWordsLe(const uint8_t* src, uint64_t* dst, size_t wordCount)
{
    for (size_t w = 0U; w < wordCount; ++w) {
        uint64_t val = 0ULL;
        for (size_t b = 0U; b < 8U; ++b) {
            val |= static_cast<uint64_t>(src[w * 8U + b]) << (8U * b);
        }
        dst[w] = val;
    }
}

void WordsToBytesLe(const uint64_t* src, uint8_t* dst, size_t wordCount)
{
    for (size_t w = 0U; w < wordCount; ++w) {
        for (size_t b = 0U; b < 8U; ++b) {
            dst[w * 8U + b] = static_cast<uint8_t>((src[w] >> (8U * b)) & 0xFFULL);
        }
    }
}

bool CheckSampleCase33x1()
{
    const Bytes sampleX = {
        1, 2, 3, 0,   255, 128, 64, 32, 1, 2, 3, 0,   255, 128, 64, 32,  1,
        2, 3, 0, 255, 128, 64,  32, 1,  2, 3, 0, 255, 128, 64,  32, 255,
    };
    const Bytes expected = Transpose(sampleX, 33U, 1U);
    if (expected.size() != 64U) {
        return false;
    }

    std::array<uint64_t, 8> words{};
    BytesToWordsLe(sampleX.data(), words.data(), 4U);
    NsBitPlaneTransform::PackTinyC1Words(words[0], words[1], words[2], words[3]);
    NsBitPlaneTransform::PackTinyC1SingleRowByte(words.data() + 4U, sampleX[32]);

    Bytes actual(64U, 0U);
    WordsToBytesLe(words.data(), actual.data(), 8U);
    if (actual != expected) {
        std::cerr << "Sample 33x1 forward mismatch\n";
        return false;
    }
    const Bytes roundTrip = Inverse(actual, 33U, 1U);
    return roundTrip == sampleX;
}

bool CheckTinyPrimitives()
{
    const Bytes c1 = MakePattern(32U, 0x11U);
    const Bytes c1Ref = Transpose(c1, 32U, 1U);
    std::array<uint64_t, 4> c1Words{};
    BytesToWordsLe(c1.data(), c1Words.data(), 4U);
    NsBitPlaneTransform::PackTinyC1Words(c1Words[0], c1Words[1], c1Words[2], c1Words[3]);
    Bytes c1Actual(32U, 0U);
    WordsToBytesLe(c1Words.data(), c1Actual.data(), 4U);
    if (c1Actual != c1Ref) {
        return false;
    }
    if (NsBitPlaneTransform::UnpackTinyC1Row0Words(c1Words[0], c1Words[1], c1Words[2], c1Words[3]) != c1[0]) {
        return false;
    }

    const Bytes c4 = MakePattern(128U, 0x22U);
    const Bytes c4Planes = Transpose(c4, 32U, 4U);
    std::array<uint64_t, 16> c4Words{};
    BytesToWordsLe(c4Planes.data(), c4Words.data(), 16U);
    NsBitPlaneTransform::Transpose32x32U64(c4Words.data(), c4Words.data());
    Bytes c4Recovered(128U, 0U);
    WordsToBytesLe(c4Words.data(), c4Recovered.data(), 16U);
    return c4Recovered == c4;
}

bool CheckScalarGroupCase(uint32_t nRows, uint32_t channels)
{
    const uint32_t groups = (nRows + 31U) / 32U;
    const uint32_t groupBytes = 32U * channels;
    const Bytes src = MakePattern(static_cast<size_t>(nRows) * channels, nRows * 31U + channels);
    const Bytes expectedFwd = Transpose(src, nRows, channels);

    Bytes paddedIn(static_cast<size_t>(groups) * groupBytes, 0U);
    std::copy(src.begin(), src.end(), paddedIn.begin());
    Bytes actualFwd(paddedIn.size(), 0U);
    for (uint32_t g = 0U; g < groups; ++g) {
        NsBitPlaneTransform::TransformScalarGroup(actualFwd.data(), paddedIn.data(), g * groupBytes, channels, false);
    }
    if (actualFwd != expectedFwd) {
        return false;
    }

    Bytes noisyPlanes = expectedFwd;
    if ((nRows & 31U) != 0U) {
        const uint32_t tailLane = nRows & 31U;
        const size_t lastGroupBase = static_cast<size_t>(groups - 1U) * groupBytes;
        for (uint32_t q = 0U; q < 8U * channels; ++q) {
            for (uint32_t lane = tailLane; lane < 32U; ++lane) {
                noisyPlanes[lastGroupBase + q * 4U + (lane >> 3U)] ^= static_cast<uint8_t>(1U << (lane & 7U));
            }
        }
    }
    Bytes actualInvFull(noisyPlanes.size(), 0U);
    for (uint32_t g = 0U; g < groups; ++g) {
        NsBitPlaneTransform::TransformScalarGroup(
            actualInvFull.data(), noisyPlanes.data(), g * groupBytes, channels, true);
    }
    Bytes actualInv(actualInvFull.begin(), actualInvFull.begin() + static_cast<std::ptrdiff_t>(src.size()));
    return actualInv == src && Inverse(noisyPlanes, nRows, channels) == src;
}

bool CheckAllScalarShapes()
{
    constexpr uint32_t kChannels[] = {1U, 4U, 8U, 16U, 32U};
    constexpr uint32_t kRows[] = {1U, 2U, 7U, 8U, 15U, 31U, 32U, 33U, 63U, 64U, 65U, 129U};
    for (uint32_t c : kChannels) {
        for (uint32_t n : kRows) {
            if (!CheckScalarGroupCase(n, c)) {
                std::cerr << "Scalar mismatch for N=" << n << " C=" << c << '\n';
                return false;
            }
        }
    }
    return true;
}

void UnpackHostAssignment(
    const BitPlaneTransformTilingData& td, uint32_t blk, uint32_t& validRows, uint32_t& totalGroups, uint32_t& myGroups,
    uint32_t& gBegin)
{
    if (static_cast<int64_t>(td.packed0) >= 0) {
        NsBitPlaneTransform::DecodePackedCoreSlice(td.packed0, blk, validRows, totalGroups, myGroups, gBegin);
    } else {
        NsBitPlaneTransform::DecodeFallbackCoreSlice(td, blk, validRows, totalGroups, myGroups, gBegin);
    }
}

bool CheckTilingForShape(int64_t nRows, int64_t channels, int64_t coreNum, bool isInverse)
{
    const int64_t groups = (nRows + 31) / 32;
    const int64_t totalBytes = groups * 32 * channels;
    const int64_t usedCores = BitPlaneHostUtil::SelectUsedCores(groups, channels, isInverse, coreNum);
    const int64_t chunkG = BitPlaneHostUtil::SelectChunkGroups(totalBytes, groups, channels, usedCores);
    if (usedCores < 1 || usedCores > coreNum || usedCores > groups || chunkG < 1) {
        return false;
    }

    BitPlaneTransformTilingData td{};
    BitPlaneHostUtil::FillTilingData(td, nRows, groups, usedCores, chunkG);

    uint32_t covered = 0U;
    for (uint32_t blk = 0U; blk < static_cast<uint32_t>(usedCores); ++blk) {
        uint32_t validRows = 0U;
        uint32_t totalGroups = 0U;
        uint32_t myGroups = 0U;
        uint32_t gBegin = 0U;
        UnpackHostAssignment(td, blk, validRows, totalGroups, myGroups, gBegin);
        if (validRows != static_cast<uint32_t>(nRows) || totalGroups != static_cast<uint32_t>(groups) ||
            gBegin != covered || myGroups == 0U) {
            return false;
        }
        covered += myGroups;
    }
    return covered == static_cast<uint32_t>(groups);
}

bool CheckTilingForChannel(int64_t channels)
{
    constexpr int64_t kCores[] = {1, 20, 24, 40, 48};
    constexpr int64_t kRows[] = {1, 31, 32, 33, 64, 513, 4096, 65537, 1048576};
    for (int64_t cores : kCores) {
        for (int64_t n : kRows) {
            if (!CheckTilingForShape(n, channels, cores, false) || !CheckTilingForShape(n, channels, cores, true)) {
                std::cerr << "Tiling invariant failed for N=" << n << " C=" << channels << " cores=" << cores << '\n';
                return false;
            }
        }
    }
    return true;
}

bool CheckTilingInvariants()
{
    static_assert(BitPlaneHostUtil::SafeDivU32(10U, 0U) == 0U);
    static_assert(BitPlaneHostUtil::SafeModU32(10U, 0U) == 0U);
    static_assert(BitPlaneHostUtil::SafeCeilDivU32(10U, 0U) == 0U);
    static_assert(BitPlaneHostUtil::SafeDivI64(10, 0) == 0);
    static_assert(BitPlaneHostUtil::SafeModI64(10, 0) == 0);
    static_assert(BitPlaneHostUtil::SafeCeilDivU32(33U, 32U) == 2U);

    using BitPlaneHostUtil::SelectUsedCores;
    if (SelectUsedCores(5280, 8, false, 40) != 24 || SelectUsedCores(5281, 8, false, 40) != 40 ||
        SelectUsedCores(5281, 8, true, 40) != 24 || SelectUsedCores(32768, 8, true, 40) != 40 ||
        SelectUsedCores(32768, 8, true, 24) != 24) {
        std::cerr << "C8 partition did not use the available vector cores\n";
        return false;
    }

    constexpr int64_t kChannels[] = {1, 4, 8, 16, 32};
    for (int64_t c : kChannels) {
        if (!CheckTilingForChannel(c)) {
            return false;
        }
    }

    BitPlaneTransformTilingData fb{};
    fb.packed0 = 1ULL << 63U;
    fb.validRows = 100U;
    fb.totalGroups = 4U;
    fb.groupsPerCore = 1U;
    fb.remGroups = 1U;
    fb.chunkGroups = 1U;
    uint32_t vr = 0U;
    uint32_t tg = 0U;
    uint32_t mg = 0U;
    uint32_t gb = 0U;
    UnpackHostAssignment(fb, 1U, vr, tg, mg, gb);
    return vr == 100U && tg == 4U && mg == 1U && gb == 2U;
}

} // namespace

int main()
{
    if (!CheckSampleCase33x1() || !CheckTinyPrimitives() || !CheckAllScalarShapes() || !CheckTilingInvariants()) {
        return 1;
    }
    std::cout << "BitPlaneTransform host unit tests passed.\n";
    return 0;
}
