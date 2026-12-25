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

namespace turbofhe_npu {
// Private middle overlap word. Bits 0/1: handoff, 8..9: layout,
// 10: raw, 11: old Q1 prefetch, 16: old address probe.
// Preserve the two-bit field: only 0 (original) and 2 (compact double IQ) are supported.
constexpr uint64_t ntt_middle_mode_shift = 13;
constexpr uint64_t ntt_middle_mode_mask = uint64_t(3) << ntt_middle_mode_shift;
constexpr uint32_t middle_compact_result = 14656;
constexpr uint32_t middle_compact_scratch_bytes = 67072;
static_assert(middle_compact_result * 4 % 512 == 256, "retain result phase");
static_assert(middle_compact_result * 4 >= 58112, "arithmetic/packing scratch disjoint");
static_assert(middle_compact_result * 4 + 8192 <= middle_compact_scratch_bytes, "result fits");
} // namespace turbofhe_npu
