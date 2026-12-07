/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef CANN_CRYPTO_DEVICE_ERASE_H
#define CANN_CRYPTO_DEVICE_ERASE_H
#include "device_qualifiers.h"
namespace cann_crypto::device {
// AI Core has no host secure-C runtime. Volatile byte stores erase owned
// addressable storage; this does not claim erasure of compiler register copies.
template <class T>
CANN_CRYPTO_DEVICE_INLINE void Erase(T& value) noexcept
{
    auto* bytes = reinterpret_cast<volatile unsigned char*>(&value);
    for (size_t i = 0; i < sizeof(T); ++i)
        bytes[i] = 0;
}
// 910B/CANN 9.0 regression: byte-wise access through a volatile word
// array corrupts Montgomery results. Preserve the declared access width.
template <size_t N>
CANN_CRYPTO_DEVICE_INLINE void Erase(volatile uint32_t (&value)[N]) noexcept
{
    for (size_t i = 0; i < N; ++i)
        value[i] = 0;
}
template <class T, bool Enabled = true>
class EraseOnExit {
public:
    CANN_CRYPTO_DEVICE_INLINE explicit EraseOnExit(T& value) noexcept : value_(value) {}
    CANN_CRYPTO_DEVICE_INLINE ~EraseOnExit() noexcept
    {
        if constexpr (Enabled)
            Erase(value_);
    }
    EraseOnExit(const EraseOnExit&) = delete;
    EraseOnExit& operator=(const EraseOnExit&) = delete;

private:
    T& value_;
};
} // namespace cann_crypto::device
#endif
