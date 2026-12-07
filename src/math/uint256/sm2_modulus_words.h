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
// curveSM2 moduli, low 32-bit word first.
#define CANN_SM2_P_WORDS \
    0xffffffffU, 0xffffffffU, 0x00000000U, 0xffffffffU, 0xffffffffU, 0xffffffffU, 0xffffffffU, 0xfffffffeU
#define CANN_SM2_N_WORDS \
    0x39d54123U, 0x53bbf409U, 0x21c6052bU, 0x7203df6bU, 0xffffffffU, 0xffffffffU, 0xffffffffU, 0xfffffffeU
