/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "mldsa_shape.hpp"
#include "tiling.hpp"

#include <cstdio>

namespace {
bool CheckShape(int level, int k, int l, int pk, int sk, int sig)
{
    ascend_pqc::MldsaShape shape{};
    if (!ascend_pqc::ResolveMldsaShape(level, shape)) {
        return false;
    }
    return shape.parameterSet == level && shape.k == k && shape.l == l && shape.publicKeyBytes == pk &&
           shape.secretKeyBytes == sk && shape.signatureBytes == sig && shape.beta == shape.tau * shape.eta &&
           shape.ctildeBytes + shape.l * shape.zPackedBytes + shape.omega + shape.k == sig &&
           shape.k <= ascend_pqc::kMldsaMaximumK && shape.l <= ascend_pqc::kMldsaMaximumL;
}
} // namespace

int main()
{
    ascend_pqc::MldsaShape shape{};
    if (!CheckShape(44, 4, 4, 1312, 2560, 2420) || !CheckShape(65, 6, 5, 1952, 4032, 3309) ||
        !CheckShape(87, 8, 7, 2592, 4896, 4627) || ascend_pqc::ResolveMldsaShape(45, shape)) {
        std::fputs("Invalid ML-DSA parameter mapping\n", stderr);
        return 1;
    }
    PqcPolyTiling tile{32, 4, 4, 2, 0};
    if (!ascend_pqc::IsValid(tile) || ascend_pqc::ElementCount(tile) != 8192) {
        return 1;
    }
    tile.coreCount = 5;
    if (ascend_pqc::IsValid(tile)) {
        return 1;
    }
    tile.coreCount = 2;
    tile.batch = 31;
    return ascend_pqc::IsValid(tile) ? 1 : 0;
}
