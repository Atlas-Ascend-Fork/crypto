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

// Included after ntt_schedule.h. Keep the resource/layout contract independent
// of AscendC so host tests can check it against the compiler's UB accounting.
#ifndef TURBOFHE_NPU_NTT_COMPACT
#define TURBOFHE_NPU_NTT_COMPACT 0
#endif
#ifndef TURBOFHE_NPU_NTT_PREFETCH
#define TURBOFHE_NPU_NTT_PREFETCH 0
#endif
#ifndef TURBOFHE_NPU_NTT_ROWS
#define TURBOFHE_NPU_NTT_ROWS 4
#endif

namespace turbofhe_npu {
constexpr bool ntt_compact_layout = TURBOFHE_NPU_NTT_COMPACT != 0;
static_assert(TURBOFHE_NPU_NTT_COMPACT == 0 || TURBOFHE_NPU_NTT_COMPACT == 1, "NTT compact layout must be 0 or 1");
static_assert(
    !ntt_compact_layout || (ntt_signed_digits && ntt_byte_major),
    "NTT compact layout requires signed byte-major inputs");
constexpr bool ntt_prefetch = TURBOFHE_NPU_NTT_PREFETCH != 0;
constexpr uint32_t ntt_input_slots = ntt_prefetch ? 2 : 1;
constexpr uint32_t ntt_tile_rows = TURBOFHE_NPU_NTT_ROWS;
constexpr uint32_t ntt_scratch_vectors =
    ntt_compact_layout ? ntt_work_vectors :
                         (ntt_work_vectors > middle_work_vectors ? ntt_work_vectors : middle_work_vectors);
static_assert(
    !ntt_compact_layout || ntt_scratch_vectors >= 7, "NTT compact scratch must also support the direct byte pack");
constexpr uint32_t ntt_metadata_vectors = ntt_compact_layout ? 0 : 3 + middle_invariant_vectors;
constexpr uint32_t ntt_total_scratch_vectors = ntt_scratch_vectors + ntt_metadata_vectors;
constexpr uint32_t ntt_plain_input_vectors = ntt_compact_layout ? 4 : 5;
constexpr uint32_t ntt_middle_input_vectors = ntt_compact_layout ? 6 : 7;
constexpr uint32_t ntt_rescale_input_vectors = ntt_compact_layout ? 5 : 6;
constexpr uint32_t ntt_columns_slot = ntt_compact_layout ? 0 : 4;
constexpr uint32_t ntt_extra_input_slot = ntt_compact_layout ? 4 : 5;

// The generated ABI retains unused tensor arguments. Give them valid in-bounds
// placeholders in compact mode; no map, correction or column data is consumed.
constexpr uint32_t ntt_offset_map_slot = ntt_compact_layout ? 0 : ntt_scratch_vectors;
constexpr uint32_t ntt_column_map_slot = ntt_compact_layout ? 0 : ntt_scratch_vectors + 1;
constexpr uint32_t ntt_correction_slot = ntt_compact_layout ? 0 : ntt_scratch_vectors + 2;
constexpr uint32_t ntt_invariant_slot =
    ntt_compact_layout || middle_invariant_vectors == 0 ? 0 : ntt_scratch_vectors + 3;
} // namespace turbofhe_npu
