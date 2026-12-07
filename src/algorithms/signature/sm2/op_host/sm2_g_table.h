/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// Public SM2 points. Entry (position, digit) stores [digit * 16^position]G.
#ifndef CANN_CRYPTO_SM2_MATURE_G_TABLE_H
#define CANN_CRYPTO_SM2_MATURE_G_TABLE_H
#include <cstdint>
namespace cann_crypto::sm2::mature {
inline constexpr uint32_t G_TABLE_WORDS = 64 * 15 * 16;
// For base 256^w, emit digits 1..15 and then 16,32,..,240 to form G4 windows 2w and 2w+1.
#define CANN_SM2_SHARED_POINT(...) __VA_ARGS__,
#define CANN_SM2_G8_ONLY_POINT(...)
inline constexpr uint32_t G_TABLE[G_TABLE_WORDS] = {
#include "g8_data/windows.inc"
};
#undef CANN_SM2_G8_ONLY_POINT
#undef CANN_SM2_SHARED_POINT
struct HostGReader {
    uint32_t GetValue(uint32_t index) const noexcept { return G_TABLE[index]; }
};
} // namespace cann_crypto::sm2::mature
#endif
