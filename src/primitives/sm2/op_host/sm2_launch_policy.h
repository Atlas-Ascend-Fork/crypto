/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// A1 experiment: launch scheduling only. No field, curve or protocol changes.
#ifndef CANN_CRYPTO_SM2_LAUNCH_POLICY_H
#define CANN_CRYPTO_SM2_LAUNCH_POLICY_H
#include "sm2_batch_layout.h"

namespace cann_crypto::sm2::layout {
struct BlockRequest {
    uint32_t blocks;
    bool valid;
};

// Unset / auto / 0 select the detected AIV count. Decimal integers only.
inline BlockRequest ParseBlockRequest(const char* text) noexcept
{
    if (text == nullptr || text[0] == '\0')
        return {0, true};
    if (text[0] == 'a' && text[1] == 'u' && text[2] == 't' && text[3] == 'o' && text[4] == '\0')
        return {0, true};
    uint32_t value = 0;
    for (const char* p = text; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9')
            return {0, false};
        const uint32_t digit = static_cast<uint32_t>(*p - '0');
        if (value > (std::numeric_limits<uint32_t>::max() - digit) / 10)
            return {0, false};
        value = value * 10 + digit;
    }
    return {value, true};
}

constexpr uint32_t SelectBlockCount(size_t count, uint32_t available, uint32_t requested = 0) noexcept
{
    const uint32_t capacity = available == 0 ? MAX_BLOCKS : available;
    const uint32_t selected = requested == 0 || requested > capacity ? capacity : requested;
    return static_cast<uint32_t>(count < selected ? count : selected);
}
} // namespace cann_crypto::sm2::layout
#endif
