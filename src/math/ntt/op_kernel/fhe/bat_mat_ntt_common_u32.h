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

#include "common_u32.h"
#include "ntt_representation_config.h"

namespace litefhe_bat_ntt {

static_assert(
    !turbofhe_npu::ntt_byte_major || turbofhe_npu::ntt_signed_digits,
    "byte-major NTT reconstruction requires signed digits");

__aicore__ inline int8_t centered_byte(uint32_t value, uint32_t byte)
{
    return static_cast<int8_t>(static_cast<int32_t>((value >> (byte * 8U)) & 0xffU) - 128);
}

__aicore__ inline int8_t ntt_byte(uint32_t value, uint32_t byte, uint32_t modulus)
{
    if constexpr (turbofhe_npu::ntt_signed_digits) {
        const int64_t centered = value > modulus / 2U ? int64_t(value) - modulus : value;
        return centered_byte(uint32_t(centered + int64_t(0x80808080U)), byte);
    }
    return centered_byte(value, byte);
}

} // namespace litefhe_bat_ntt
