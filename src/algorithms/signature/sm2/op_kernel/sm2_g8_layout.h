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
// Positional fixed-base table only. Variable-base windows remain four bits.
namespace cann_crypto::sm2::g8 {
inline constexpr uint32_t WINDOW_BITS = 8;
inline constexpr uint32_t WINDOWS = 256 / WINDOW_BITS;
inline constexpr uint32_t NONZERO_DIGITS = (1U << WINDOW_BITS) - 1;
inline constexpr uint32_t POINT_WORDS = 16; // affine X/Y, eight LE words each
inline constexpr uint32_t TABLE_WORDS = WINDOWS * NONZERO_DIGITS * POINT_WORDS;
static_assert(WINDOWS == 32 && TABLE_WORDS == 130560);
} // namespace cann_crypto::sm2::g8
