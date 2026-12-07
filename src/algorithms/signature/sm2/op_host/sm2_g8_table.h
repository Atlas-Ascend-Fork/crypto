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
// Generated public table: scripts/generate_sm2_g8_table.py --write.
#include "../op_kernel/sm2_g8_layout.h"
namespace cann_crypto::sm2::g8 {
#define CANN_SM2_SHARED_POINT(...) __VA_ARGS__,
#define CANN_SM2_G8_ONLY_POINT(...) __VA_ARGS__,
inline constexpr uint32_t G_TABLE[TABLE_WORDS] = {
#include "g8_data/windows.inc"
};
#undef CANN_SM2_G8_ONLY_POINT
#undef CANN_SM2_SHARED_POINT
static_assert(sizeof(G_TABLE) == 522240);
struct HostGReader {
    uint32_t GetValue(uint32_t i) const noexcept { return G_TABLE[i]; }
};
} // namespace cann_crypto::sm2::g8
