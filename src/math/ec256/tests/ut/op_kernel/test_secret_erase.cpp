/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#define CANN_CRYPTO_DEVICE_MODEL 1
#include "../../../op_kernel/sm2_secret_point.h"
#include "../../../../../primitives/sm3/op_kernel/sm3_device_internal.h"
#include "../../../../../primitives/sm2/op_kernel/private_core.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <new>
#include <stdexcept>
namespace q = cann_crypto::math::sm2_secret;
namespace core = cann_crypto::sm2::private_batch;
void Check(bool ok)
{
    if (!ok)
        throw std::runtime_error("sensitive storage erasure");
}
template <class T>
void DestroyedStorage()
{
    alignas(T) unsigned char bytes[sizeof(T)];
    std::fill_n(bytes, sizeof(bytes), 0xA5);
    auto* value = new (bytes) T{};
    // Seed the live scalar limbs; the returned-value copy must survive a
    // source's destruction while each owning instance erases only itself.
    value->limbs[0] = 0x12345678;
    const T copy = *value;
    value->~T();
    Check(std::all_of(bytes, bytes + sizeof(bytes), [](unsigned char v) { return v == 0; }));
    Check(copy.limbs[0] == 0x12345678);
}
void EarlyReturn(volatile uint8_t (&bytes)[32], bool fail)
{
    cann_crypto::device::EraseOnExit<decltype(bytes)> cleanup(bytes);
    if (fail)
        return;
    bytes[0] = 7;
}
struct Writer {
    unsigned calls = 0;
    void Bytes(uint32_t, const volatile uint8_t*, uint32_t) { ++calls; }
};
int main()
{
    try {
        DestroyedStorage<q::Number>();
        DestroyedStorage<q::SecretWords<16>>();
        volatile uint8_t bytes[32];
        for (bool fail : {false, true}) {
            for (auto& value : bytes)
                value = 0xA5;
            EarlyReturn(bytes, fail);
            for (auto value : bytes)
                Check(value == 0);
        }
        volatile uint32_t words[40];
        for (auto& value : words)
            value = 0xa5a5a5a5U;
        {
            cann_crypto::device::EraseOnExit<decltype(words)> cleanup(words);
        }
        for (auto value : words)
            Check(value == 0);
        using Hash = cann_crypto::sm3::device::BasicContext<true>;
        alignas(Hash) unsigned char storage[sizeof(Hash)];
        std::fill_n(storage, sizeof(storage), 0xA5);
        auto* hash = new (storage) Hash;
        hash->Reset();
        hash->Push(0xA5);
        hash->~Hash();
        Check(std::all_of(storage, storage + sizeof(storage), [](unsigned char v) { return v == 0; }));
        Writer writer;
        core::RecordSink<Writer> sink{writer, 0};
        sink.Push(0xA5);
        sink.Flush();
        Check(writer.calls == 1);
        for (auto value : sink.block)
            Check(value == 0);
        std::cout << "ERASE PASS: owning words/copies, normal/error scope exits, hash state, plaintext sink\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
