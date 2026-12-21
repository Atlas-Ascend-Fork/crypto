/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

namespace ascend_pqc {
struct MldsaShape {
    int parameterSet;
    int k;
    int l;
    int eta;
    int tau;
    int gamma1;
    int gamma2;
    int beta;
    int omega;
    int publicKeyBytes;
    int secretKeyBytes;
    int signatureBytes;
    int ctildeBytes;
    int etaPackedBytes;
    int zPackedBytes;
    int w1PackedBytes;
};

inline bool ResolveMldsaShape(int parameterSet, MldsaShape& shape)
{
    constexpr int kQ = 8380417;
    if (parameterSet == 44) {
        shape = MldsaShape{44, 4, 4, 2, 39, 1 << 17, (kQ - 1) / 88, 78, 80, 1312, 2560, 2420, 32, 96, 576, 192};
        return true;
    }
    if (parameterSet == 65) {
        shape = MldsaShape{65, 6, 5, 4, 49, 1 << 19, (kQ - 1) / 32, 196, 55, 1952, 4032, 3309, 48, 128, 640, 128};
        return true;
    }
    if (parameterSet == 87) {
        shape = MldsaShape{87, 8, 7, 2, 60, 1 << 19, (kQ - 1) / 32, 120, 75, 2592, 4896, 4627, 64, 96, 640, 128};
        return true;
    }
    return false;
}
} // namespace ascend_pqc
