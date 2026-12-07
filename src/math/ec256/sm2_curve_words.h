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
#include "../uint256/sm2_modulus_words.h"
// GB/T 32918.5 curveSM2 public constants.
#define CANN_SM2_A_WORDS \
    0xfffffffcU, 0xffffffffU, 0x00000000U, 0xffffffffU, 0xffffffffU, 0xffffffffU, 0xffffffffU, 0xfffffffeU
#define CANN_SM2_B_WORDS \
    0x4d940e93U, 0xddbcbd41U, 0x15ab8f92U, 0xf39789f5U, 0xcf6509a7U, 0x4d5a9e4bU, 0x9d9f5e34U, 0x28e9fa9eU
#define CANN_SM2_GX_WORDS \
    0x334c74c7U, 0x715a4589U, 0xf2660be1U, 0x8fe30bbfU, 0x6a39c994U, 0x5f990446U, 0x1f198119U, 0x32c4ae2cU
#define CANN_SM2_GY_WORDS \
    0x2139f0a0U, 0x02df32e5U, 0xc62a4740U, 0xd0a9877cU, 0x6b692153U, 0x59bdcee3U, 0xf4f6779cU, 0xbc3736a2U
