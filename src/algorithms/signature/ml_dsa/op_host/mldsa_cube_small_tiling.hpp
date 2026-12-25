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
 * Cube (AIC) small-kernel tiling: columns / batch / workspace sizes.
 *
 * Used by noise NTT, Verify Cube bridge, and other small AIC primitives.
 */
#pragma once
#include <stdint.h>
// Exact FP16 products and FP32 accumulators. One digit is for bounded small
// coefficients; four balanced digits cover ML-DSA residues.
// layout: 0=dense, 1=DSA s1, 2=DSA product->INTT/round.
struct PqcCubeSmallTiling {
    uint32_t count, groups, tile, q, n, planes;
    uint32_t layout, columns;
    uint32_t digits, inverse, rows;
    // bit0: buffer digits; bit1: bulk row sum; bit2: reconstruct/Horner;
    // bit3: add S2 and Power2Round; bit4: producer already summed rows.
    uint32_t bufferDigits;
};
