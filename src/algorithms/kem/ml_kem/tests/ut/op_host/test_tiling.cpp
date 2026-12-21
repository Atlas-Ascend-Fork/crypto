/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "mlkem_coefficient_tables.hpp"
#include "mlkem_encaps_noise_tiling.hpp"
#include "mlkem_flow_tiling.hpp"

#include <cstdio>
#include <initializer_list>

namespace {
bool CheckTables()
{
    using namespace pqc_mlkem_coeff;
    const auto data = tables();
    // Every byte-indexed gather must have an inverse in the same stage.
    for (int stage = 0; stage < 14; ++stage) {
        const auto* row = data.data() + stage * kStageWords;
        for (int i = 0; i < 256; ++i) {
            const int offset = row[i];
            if (offset < 0 || offset >= 1024 || offset % 4 || row[256 + offset / 4] != i * 4) {
                return false;
            }
        }
    }
    // First and last round constants of Keccak-f[1600], low word first.
    const auto* rounds = data.data() + kKeccakOffset + 14 * 64;
    return rounds[0] == 1 && rounds[1] == 0 && static_cast<uint32_t>(rounds[23 * 64]) == 0x80008008U &&
           static_cast<uint32_t>(rounds[23 * 64 + 1]) == 0x80000000U;
}

bool CheckFlow(int level, int pk, int sk, int ct)
{
    using namespace pqc_mlkem_flow;
    return PublicKeyBytes(level) == pk && SecretKeyBytes(level) == sk && CiphertextBytes(level) == ct &&
           InputStride(level, 0) == 64 && OutputStride(level, 0) == pk + sk && InputStride(level, 1) == 64 + pk &&
           OutputStride(level, 1) == ct + 32 && InputStride(level, 2) == sk + ct && OutputStride(level, 2) == 32;
}

bool CheckSizeProducts()
{
    using pqc_mlkem_encnoise::Mul;
    uint64_t bytes = 1;
    if (!Mul(UINT64_MAX, 0, bytes) || bytes != 0 || !Mul(0, UINT64_MAX, bytes) || bytes != 0) {
        return false;
    }
    const uint64_t maxCount = UINT64_MAX / 1024;
    return Mul(maxCount, 1024, bytes) && bytes == maxCount * 1024 && !Mul(maxCount + 1, 1024, bytes) &&
           bytes == maxCount * 1024;
}

bool CheckNoise(uint32_t level, uint32_t mode)
{
    using namespace pqc_mlkem_encnoise;
    PqcMlkemEncapsNoiseTiling tile{};
    if (!Make(level, 32, 4, mode, tile) || !Valid(tile)) {
        return false;
    }
    uint64_t offset = 0;
    const auto last = static_cast<int>(2 * tile.k);
    if (!NoiseOffset(tile, 31, last, 2, offset) || offset + kPolyBytes != tile.rawOffset + tile.rawBytes ||
        NoiseOffset(tile, 32, 0, 2, offset) || NoiseOffset(tile, 0, last + 1, 2, offset) ||
        !NoiseOffset(tile, 0, 0, level == 512 ? 3 : 2, offset) ||
        offset != (mode == 1 ? tile.rawOffset : tile.rhatOffset)) {
        return false;
    }
    tile.totalBytes--;
    return !Valid(tile);
}
} // namespace

int main()
{
    using namespace pqc_mlkem_encnoise;
    if (!CheckSizeProducts() || !CheckTables() || !CheckFlow(512, 800, 1632, 768) ||
        !CheckFlow(768, 1184, 2400, 1088) || !CheckFlow(1024, 1568, 3168, 1568)) {
        std::fputs("Invalid ML-KEM buffer layout\n", stderr);
        return 1;
    }
    for (auto level : {512U, 768U, 1024U}) {
        for (auto mode : {1U, 2U, 4U}) {
            if (!CheckNoise(level, mode)) {
                std::fprintf(stderr, "Invalid noise layout: level=%u mode=%u\n", level, mode);
                return 1;
            }
        }
    }
    PqcMlkemEncapsNoiseTiling tile{};
    return Make(513, 1, 1, 1, tile) || Make(512, 0, 1, 1, tile) || Make(512, 1, 2, 1, tile) ||
           Make(512, 65537, 1, 1, tile) || Make(512, 1, 1, 3, tile);
}
