/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_PQC_HOST_BYTES_HPP
#define CANN_CRYPTO_PQC_HOST_BYTES_HPP

#include <cstddef>
#include <cstdint>

/* Host 侧按字节拷贝，避免 memcpy。调用方保证区间不重叠且长度有效。 */
inline void PqcCopyBytes(void* dst, const void* src, size_t n)
{
    auto* out = static_cast<uint8_t*>(dst);
    const auto* in = static_cast<const uint8_t*>(src);
    for (size_t i = 0; i < n; ++i) {
        out[i] = in[i];
    }
}

/* Host 侧按字节填充，避免 memset。 */
inline void PqcFillBytes(void* dst, size_t n, uint8_t value)
{
    auto* out = static_cast<uint8_t*>(dst);
    for (size_t i = 0; i < n; ++i) {
        out[i] = value;
    }
}

/* 按小端读出 4 字节，供 float 位型转换。 */
inline uint32_t PqcLoadLe32(const void* src)
{
    const auto* in = static_cast<const uint8_t*>(src);
    return static_cast<uint32_t>(in[0]) | (static_cast<uint32_t>(in[1]) << 8) | (static_cast<uint32_t>(in[2]) << 16) |
           (static_cast<uint32_t>(in[3]) << 24);
}

/* 按小端读出 8 字节，供 Keccak lane 吸收。 */
inline uint64_t PqcLoadLe64(const uint8_t* src)
{
    uint64_t value = 0;
    for (int i = 0; i < 8; ++i) {
        value |= static_cast<uint64_t>(src[i]) << (8 * i);
    }
    return value;
}

/* 按小端写出 8 字节，供 Keccak lane 挤出。 */
inline void PqcStoreLe64(uint8_t* dst, uint64_t value)
{
    for (int i = 0; i < 8; ++i) {
        dst[i] = static_cast<uint8_t>(value >> (8 * i));
    }
}

#endif
