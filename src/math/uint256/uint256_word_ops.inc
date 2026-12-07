/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Shared scalar uint256 definitions; included in the backend namespace.

CANN_CRYPTO_UINT256_BASELINE_FN bool IsZero(const Uint256& value) noexcept
{
    uint32_t combined = 0;
    for (uint32_t limb : value) {
        combined |= limb;
    }
    return combined == 0;
}

CANN_CRYPTO_UINT256_BASELINE_FN int Compare(const Uint256& a, const Uint256& b) noexcept
{
    for (size_t i = a.size(); i-- > 0;) {
        if (a[i] != b[i]) {
            return a[i] < b[i] ? -1 : 1;
        }
    }
    return 0;
}

CANN_CRYPTO_UINT256_BASELINE_FN uint32_t Add(const Uint256& a, const Uint256& b, Uint256& output) noexcept
{
    uint64_t carry = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const uint64_t sum = static_cast<uint64_t>(a[i]) + b[i] + carry;
        output[i] = static_cast<uint32_t>(sum);
        carry = sum >> 32;
    }
    return static_cast<uint32_t>(carry);
}

CANN_CRYPTO_UINT256_BASELINE_FN uint32_t Subtract(const Uint256& a, const Uint256& b, Uint256& output) noexcept
{
    uint64_t borrow = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const uint64_t subtrahend = static_cast<uint64_t>(b[i]) + borrow;
        const uint64_t minuend = a[i];
        output[i] = static_cast<uint32_t>(minuend - subtrahend);
        borrow = minuend < subtrahend ? 1 : 0;
    }
    return static_cast<uint32_t>(borrow);
}
