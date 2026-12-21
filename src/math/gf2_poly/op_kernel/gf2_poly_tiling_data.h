/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_GF2_POLY_TILING_DATA_H
#define CANN_CRYPTO_GF2_POLY_TILING_DATA_H

#include <cstdint>

struct Gf2PolyTilingData {
    int64_t totalRows = 0;
    int64_t coreAlign = 64;
    int64_t ubTileRows = 128;
    int32_t mBits = 8;
    int32_t opMode = 1;
    int32_t usedCores = 1;
    int32_t reserved = 0;
};

enum Gf2PolyRouteKey : uint32_t {
    GF2POLY_TPL_M8_MUL = 1U,
    GF2POLY_TPL_M8_RED = 3U,
    GF2POLY_TPL_M32_MUL = 4U,
    GF2POLY_TPL_M32_MR = 5U,
    GF2POLY_TPL_M32_RED = 6U,
    GF2POLY_TPL_M64_MUL = 7U,
    GF2POLY_TPL_M64_MR = 8U,
    GF2POLY_TPL_M64_RED = 9U,
    GF2POLY_TPL_M128_RED = 12U,
    GF2POLY_TPL_M256_RED = 15U,
    GF2POLY_TPL_M128_MUL_WIDE32 = 16U,
    GF2POLY_TPL_M128_MR_WIDE32 = 17U,
    GF2POLY_TPL_M256_MUL_WIDE32 = 18U,
    GF2POLY_TPL_M256_MR_WIDE32 = 19U,
    GF2POLY_TPL_M8_TINY_MUL = 20U,
    GF2POLY_TPL_M8_TINY_MR = 21U,
    GF2POLY_TPL_M8_TINY_RED = 22U,
    GF2POLY_TPL_M8_SINGLE_MUL = 23U,
    GF2POLY_TPL_M8_SINGLE_MR = 24U,
    GF2POLY_TPL_M8_SINGLE_RED = 25U,
    GF2POLY_TPL_M256_TINY_MUL = 26U,
    GF2POLY_TPL_M128_TINY_RED = 27U,
    GF2POLY_TPL_M256_TINY_RED = 28U,
    GF2POLY_TPL_M64_MR_SW = 29U,
};

#endif
