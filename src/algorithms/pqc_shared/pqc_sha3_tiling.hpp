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
 * SHA3 / Keccak batch tiling fields (rate, batch, lane).
 *
 * Used by the ML-KEM and ML-DSA SHA3 sampling paths.
 * See the component README for the batch contract.
 */
#pragma once
#include <cstdint>
struct PqcSha3Tiling {
    uint32_t batch, inputBytes, outputBytes, inputStride, outputStride;
    uint32_t groups, mapping, local, banks, rate, suffix, operation, debug;
    uint32_t packedVector;
    uint32_t cubeTileGroups = 1;
    uint32_t cubeResultLayout = 0; // 0: row, 1: column, 2: column with 128-slice VF, 3: transposed row
    uint32_t cubeRoundStore = 0;   // 0: Scatter, 1: register transpose + aligned stores
    uint32_t cubeThetaMode = 0;    // 0: expanded theta, 1: N16 column sums, 2: same-layout VF theta
    uint32_t cubeProfile = 0;      // separate instrumented launches; never used for headline timing
    uint32_t cubeSideNotify = 0;
    uint32_t cubeUnitFlag = 0;
    uint32_t cubeByteNative = 1;    // 0: u32 quarters, 1: byte chi, 2: byte-to-half UB gather
    uint32_t cubeResultType = 0;    // 0: INT32, 1: exact unsigned byte REQ8
    uint32_t cubePipelineFlags = 0; // bit 0: dual L0A/L0C; bit 1: defer publish waits
};
static_assert(sizeof(PqcSha3Tiling) == 96, "SHA3 tiling ABI");
namespace ascend_pqc {
namespace sha3 {
constexpr uint32_t PackedBytes = 64 * 32;
constexpr uint32_t CubeIndexBytes = 52 * 64 * 4;
constexpr uint32_t CubeColumnIndexOffset = 21504;
constexpr uint32_t CubeHalfIndexOffset = 61440;
constexpr uint32_t CubeHalfRcOffset = 101376;
constexpr uint32_t CubeCompactIndexOffset = 107520;
constexpr uint32_t CubeCompactInputBytes = 26 * 256;
constexpr uint32_t CubeCompactIndexBytes = 76 * 256;
constexpr uint32_t CubeCompactWeightsOffset = 165888;
constexpr uint32_t CubeByteIndexOffset = 167936;
constexpr uint32_t CubeByteIndexBytes = 51 * 256;
constexpr uint32_t CubeByteRcOffset = CubeByteIndexOffset + CubeByteIndexBytes;
constexpr uint32_t CubeR4WeightsOffset = CubeByteRcOffset + 24 * 256;
constexpr uint32_t CubeTR4WeightsOffset = CubeR4WeightsOffset + 4096;
constexpr uint32_t CubeShared48WeightsOffset = CubeTR4WeightsOffset + 4096;
constexpr uint32_t CubeShared32WeightsOffset = CubeShared48WeightsOffset + 2048;
constexpr uint32_t CubeConstantsBytes = CubeShared32WeightsOffset + 1024;
constexpr uint32_t MaxInputBytes = 64 * 64;
constexpr uint32_t MaxResultBytes = 64 * 64 * 4;
// Prefix deliberately tests nonzero UB addresses. Peers exchange actual
// addresses once per launch; no assumption about AIC/AIV allocation parity.
constexpr uint32_t UbPrefix = 4096;
// Separate 512-byte slots keep the three scalar writers off shared cache lines.
constexpr uint32_t AddressSlotBytes = 512;
constexpr uint32_t AddressExchangeBytes = 3 * AddressSlotBytes;
constexpr uint32_t ScratchPerGroup = AddressExchangeBytes + 4 * (MaxInputBytes + MaxResultBytes);
constexpr uint8_t Rho[25] = {0,  1,  62, 28, 27, 36, 44, 6,  55, 20, 3,  10, 43,
                             25, 39, 41, 45, 15, 21, 8,  18, 2,  61, 56, 14};
constexpr uint64_t RoundConstants[24] = {
    0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL, 0x8000000080008000ULL, 0x000000000000808bULL,
    0x0000000080000001ULL, 0x8000000080008081ULL, 0x8000000000008009ULL, 0x000000000000008aULL, 0x0000000000000088ULL,
    0x0000000080008009ULL, 0x000000008000000aULL, 0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL,
    0x8000000000008003ULL, 0x8000000000008002ULL, 0x8000000000000080ULL, 0x000000000000800aULL, 0x800000008000000aULL,
    0x8000000080008081ULL, 0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL};
} // namespace sha3
} // namespace ascend_pqc
