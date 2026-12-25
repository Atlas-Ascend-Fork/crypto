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
#include <cstdint>
#if __has_include("platform_config.h")
#include "platform_config.h"
#endif
#ifndef TURBOFHE_NPU_UB_BYTES
#define TURBOFHE_NPU_UB_BYTES 196608
#endif
namespace turbofhe_npu {
constexpr uint64_t ub_budget_bytes = TURBOFHE_NPU_UB_BYTES;
}
