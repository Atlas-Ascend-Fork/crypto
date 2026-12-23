/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef CANN_CRYPTO_SM2_BYTE_RANGES_H
#define CANN_CRYPTO_SM2_BYTE_RANGES_H
#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <iterator>
#include <limits>
namespace cann_crypto::sm2 {
struct ByteRange {
    uintptr_t begin;
    uintptr_t end;
};

inline bool MakeRange(const void* pointer, uint64_t bytes, ByteRange& result)
{
    const auto begin = reinterpret_cast<uintptr_t>(pointer);
    if ((!pointer && bytes != 0) || bytes > std::numeric_limits<uintptr_t>::max() - begin) {
        return false;
    }
    result = {begin, begin + static_cast<uintptr_t>(bytes)};
    return true;
}

inline bool Overlaps(const ByteRange& a, const ByteRange& b)
{
    return a.begin != a.end && b.begin != b.end && a.begin < b.end && b.begin < a.end;
}

template <size_t N>
bool AllZero(const uint64_t (&values)[N])
{
    return std::all_of(std::begin(values), std::end(values), [](uint64_t value) { return value == 0; });
}

} // namespace cann_crypto::sm2
#endif
