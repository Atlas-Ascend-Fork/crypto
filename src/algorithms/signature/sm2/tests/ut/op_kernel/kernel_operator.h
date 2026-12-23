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
// Functional diagnostic shim for the actual backend header, not NPU timing.
#include <securec.h>
#include <cstdint>
#include <cstring>
#include <climits>
#include <stdexcept>
#include <type_traits>
#define __aicore__
#define PIPE_V 1
namespace AscendC {
template <class T>
struct LocalTensor {
    T* data;
    T GetValue(uint32_t i) const { return data[i]; }
    void SetValue(uint32_t i, T v) const { data[i] = v; }
    LocalTensor operator[](uint32_t i) const { return {data + i}; }
    template <class V>
    LocalTensor<V> ReinterpretCast() const
    {
        return {reinterpret_cast<V*>(data)};
    }
};
template <class T>
struct GlobalTensor {
    T* data = nullptr;
    void SetGlobalBuffer(T* p, uint32_t = 0) { data = p; }
    T GetValue(uint32_t i) const { return data[i]; }
    void SetValue(uint32_t i, T v) const { data[i] = v; }
    GlobalTensor operator[](uint32_t i) const { return {data + i}; }
};
template <class T>
void DataCopy(LocalTensor<T> d, GlobalTensor<T> s, uint32_t n)
{
    for (uint32_t i = 0; i < n; ++i)
        d.data[i] = s.data[i];
}
template <class T>
void DataCopy(GlobalTensor<T> d, LocalTensor<T> s, uint32_t n)
{
    for (uint32_t i = 0; i < n; ++i)
        d.data[i] = s.data[i];
}
template <class T, class V>
T Checked(V x)
{
    if constexpr (std::is_signed_v<T>) {
        if (x < INT32_MIN || x > INT32_MAX)
            throw std::runtime_error("signed vector overflow");
    } else {
        if (x > UINT32_MAX)
            throw std::runtime_error("unsigned vector overflow");
    }
    return T(x);
}
template <int>
inline void PipeBarrier()
{}
template <class T>
void Duplicate(LocalTensor<T> d, T v, uint32_t n)
{
    for (uint32_t i = 0; i < n; ++i)
        d.data[i] = v;
}
template <class T>
void Add(LocalTensor<T> d, LocalTensor<T> a, LocalTensor<T> b, uint32_t n)
{
    for (uint32_t i = 0; i < n; ++i) {
        if constexpr (std::is_signed_v<T>)
            d.data[i] = Checked<T>(int64_t(a.data[i]) + b.data[i]);
        else
            d.data[i] = Checked<T>(uint64_t(a.data[i]) + b.data[i]);
    }
}
template <class T>
void Sub(LocalTensor<T> d, LocalTensor<T> a, LocalTensor<T> b, uint32_t n)
{
    for (uint32_t i = 0; i < n; ++i) {
        if constexpr (std::is_signed_v<T>)
            d.data[i] = Checked<T>(int64_t(a.data[i]) - b.data[i]);
        else {
            if (a.data[i] < b.data[i])
                throw std::runtime_error("unsigned vector underflow");
            d.data[i] = a.data[i] - b.data[i];
        }
    }
}
template <class T>
void Mul(LocalTensor<T> d, LocalTensor<T> a, LocalTensor<T> b, uint32_t n)
{
    for (uint32_t i = 0; i < n; ++i) {
        if constexpr (std::is_signed_v<T>)
            d.data[i] = Checked<T>(int64_t(a.data[i]) * b.data[i]);
        else
            d.data[i] = Checked<T>(uint64_t(a.data[i]) * b.data[i]);
    }
}
template <class T>
void Muls(LocalTensor<T> d, LocalTensor<T> a, T b, uint32_t n)
{
    for (uint32_t i = 0; i < n; ++i) {
        if constexpr (std::is_signed_v<T>)
            d.data[i] = Checked<T>(int64_t(a.data[i]) * b);
        else
            d.data[i] = Checked<T>(uint64_t(a.data[i]) * b);
    }
}
template <class T>
void Adds(LocalTensor<T> d, LocalTensor<T> a, T b, uint32_t n)
{
    for (uint32_t i = 0; i < n; ++i)
        d.data[i] = Checked<T>(int64_t(a.data[i]) + b);
}
template <class T>
void ShiftLeft(LocalTensor<T> d, LocalTensor<T> a, T b, uint32_t n)
{
    for (uint32_t i = 0; i < n; ++i)
        d.data[i] = Checked<T>(uint64_t(a.data[i]) << b);
}
template <class T>
void ShiftRight(LocalTensor<T> d, LocalTensor<T> a, T b, uint32_t n)
{
    for (uint32_t i = 0; i < n; ++i)
        d.data[i] = a.data[i] >> b;
}
} // namespace AscendC

namespace AscendC {
template <class T>
void And(LocalTensor<T> d, LocalTensor<T> a, LocalTensor<T> b, int32_t n)
{
    for (int32_t i = 0; i < n; ++i) {
        T x, y;
        if (memcpy_s(&x, sizeof(x), a.data + i, sizeof(T)) != EOK)
            throw std::runtime_error("model load x");
        if (memcpy_s(&y, sizeof(y), b.data + i, sizeof(T)) != EOK)
            throw std::runtime_error("model load y");
        T z = x & y;
        if (memcpy_s(d.data + i, sizeof(T), &z, sizeof(T)) != EOK)
            throw std::runtime_error("model store");
    }
}
} // namespace AscendC

namespace AscendC {
inline uint64_t modelStridedCopies = 0, modelGathers = 0;
struct DataCopyParams {
    uint16_t blockCount, blockLen, srcStride, dstStride;
};
template <class T>
void DataCopy(LocalTensor<T> d, GlobalTensor<T> s, const DataCopyParams& p)
{
    ++modelStridedCopies;
    if (!p.blockCount || !p.blockLen || p.blockCount > 4095)
        throw std::runtime_error("DataCopy shape");
    const size_t n = size_t(p.blockLen) * 32 / sizeof(T), sg = size_t(p.srcStride) * 32 / sizeof(T),
                 dg = size_t(p.dstStride) * 32 / sizeof(T);
    for (unsigned b = 0; b < p.blockCount; ++b)
        if (memcpy_s(d.data + b * (n + dg), n * sizeof(T), s.data + b * (n + sg), n * sizeof(T)) != EOK)
            throw std::runtime_error("model strided copy");
}
template <class T>
void Gather(LocalTensor<T> d, LocalTensor<T> s, LocalTensor<uint32_t> offsets, uint32_t base, uint32_t n)
{
    ++modelGathers;
    for (uint32_t i = 0; i < n; ++i) {
        const auto at = uint64_t(base) + offsets.data[i];
        if (at % sizeof(T))
            throw std::runtime_error("Gather alignment");
        if (memcpy_s(d.data + i, sizeof(T), reinterpret_cast<const uint8_t*>(s.data) + at, sizeof(T)) != EOK)
            throw std::runtime_error("model gather");
    }
}
} // namespace AscendC
