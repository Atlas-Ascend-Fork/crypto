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
 * ML-KEM device/host compile macros shared by the scalar FIPS 203 core.
 * Host tests use ordinary pointers; device kernels use __aicore__/__ubuf__.
 */
#pragma once
#include "mlkem_ascend950_batch_math_constants.hpp"
#include <stdint.h>

#if defined(__CCE_AICORE__) || defined(__NPU_ARCH__)
#define MLKEM_DEVICE_FN __aicore__ inline
#define MLKEM_DEVICE_PTR __ubuf__
#else
#define MLKEM_DEVICE_FN inline
#define MLKEM_DEVICE_PTR
#endif
