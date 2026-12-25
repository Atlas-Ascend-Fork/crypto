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
 * Shared AIV/tiling gate for Encaps prepare and noise kernels.
 */
#pragma once
#include "mlkem_encaps_noise_tiling.hpp"
__aicore__ inline bool MlKemEncNoiseAivReady(PqcMlkemEncapsNoiseTiling t)
{
    if ASCEND_IS_AIC {
        return false;
    }
    return pqc_mlkem_encnoise::Valid(t);
}
