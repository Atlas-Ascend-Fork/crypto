/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "cann_crypto/sm2.h"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <iostream>
#include <stdexcept>
namespace {
void Check(bool ok, const char* text)
{
    if (!ok)
        throw std::runtime_error(text);
}
// Test-only invocation storage. Every branch calls an actual typed v3 entry.
struct Invocation {
    alignas(32) std::array<uint8_t, 160> input{};
    alignas(32) std::array<uint8_t, 128> result{}, output{};
    const void* records = input.data();
    uint32_t count = 1, mode = CANN_CRYPTO_SM2_DIGEST;
    CannCryptoSm2Blob blob{};
    CannCryptoSm2Output payload{output.data(), 64, 64};
    alignas(32) CannCryptoSm2Results answer{reinterpret_cast<CannCryptoSm2Result*>(result.data()), 1};
    const CannCryptoSm2Blob* source = &blob;
    const CannCryptoSm2Output* sink = &payload;
    const CannCryptoSm2Results* results = &answer;
    void* stream = reinterpret_cast<void*>(uintptr_t(1));
    int32_t Call(unsigned api) const
    {
        switch (api) {
            case 0:
                return CannCryptoSm2VerifyDevice(
                    static_cast<const CannCryptoSm2VerifyInput*>(records), count, mode, source, results, stream);
            case 1:
                return CannCryptoSm2VerifyCpuAssisted(
                    static_cast<const CannCryptoSm2VerifyInput*>(records), count, mode, source, results, stream);
            case 2:
                return CannCryptoSm2SignBatchDevice(
                    static_cast<const CannCryptoSm2SignInput*>(records), count, mode, source, sink, results, stream);
            case 3:
                return CannCryptoSm2EncryptBatchDevice(
                    static_cast<const CannCryptoSm2EncryptInput*>(records), count, source, sink, results, stream);
            default:
                return CannCryptoSm2DecryptBatchDevice(
                    static_cast<const CannCryptoSm2DecryptInput*>(records), count, source, sink, results, stream);
        }
    }
};
template <typename Reject>
void CheckEmptyAndRequiredDescriptors(Invocation& v, unsigned api, const Reject& reject)
{
    v.count = 0;
    v.records = nullptr;
    v.source = nullptr;
    v.sink = nullptr;
    v.results = nullptr;
    v.stream = nullptr;
    Check(v.Call(api) == 0, "empty batch with null descriptors");
    if (api < 3) {
        v.mode = 2;
        reject(1, "mode checked before empty");
        v.mode = 0;
    }
    // Invalid descriptors must not even be read for a legal empty call.
    v.results = reinterpret_cast<const CannCryptoSm2Results*>(uintptr_t(1));
    Check(v.Call(api) == 0, "empty call ignores descriptors");
    v.count = 1;
    v.records = v.input.data();
    v.results = &v.answer;
    v.source = &v.blob;
    v.sink = &v.payload;
    reject(1, "missing stream preserves result");
    v.stream = reinterpret_cast<void*>(uintptr_t(1));
    v.records = nullptr;
    reject(1, "missing input");
    v.records = v.input.data();
    v.results = nullptr;
    reject(1, "missing result descriptor");
    v.results = &v.answer;
    v.answer.capacity = 0;
    reject(1, "short result capacity");
    v.answer.capacity = 1;
    v.answer.data = nullptr;
    reject(1, "null result storage");
    v.answer.data = reinterpret_cast<CannCryptoSm2Result*>(v.input.data());
    reject(1, "input/result overlap");
    v.answer.data = reinterpret_cast<CannCryptoSm2Result*>(v.result.data() + 1);
    reject(1, "result alignment");
    v.answer.data = reinterpret_cast<CannCryptoSm2Result*>(v.result.data());
    v.records = v.input.data() + 1;
    reject(1, "input alignment");
    v.records = v.input.data();
    v.answer.data = reinterpret_cast<CannCryptoSm2Result*>(&v.answer);
    reject(1, "result/descriptor overlap");
    v.answer.data = reinterpret_cast<CannCryptoSm2Result*>(v.result.data());
}
template <typename Reject>
void CheckBlobAndLimits(Invocation& v, unsigned api, const Reject& reject)
{
    v.count = CANN_CRYPTO_SM2_MAX_BATCH_COUNT + 1;
    reject(6, "retained batch limit");
    v.count = 1;
    v.blob.size = uint64_t(UINT32_MAX) + 1;
    reject(6, "blob size limit");
    v.blob.size = 0;
    v.blob.data = v.result.data();
    v.blob.size = 1;
    reject(1, "blob/result overlap");
    v.blob.data = reinterpret_cast<uint8_t*>(UINTPTR_MAX - 31);
    v.blob.size = 64;
    reject(1, "blob address overflow");
    v.blob = {};
    v.records = reinterpret_cast<void*>(UINTPTR_MAX - 31);
    reject(1, "input address overflow");
    v.records = v.input.data();
    if (api < 3) {
        v.mode = CANN_CRYPTO_SM2_MESSAGE;
        v.source = nullptr;
        reject(1, "MESSAGE requires blob descriptor");
        v.mode = 0;
        v.source = &v.blob;
    } else {
        v.source = nullptr;
        reject(1, "cipher requires blob descriptor");
        v.source = &v.blob;
    }
}
template <typename Reject>
void CheckOutputDescriptor(Invocation& v, const Reject& reject)
{
    v.sink = nullptr;
    reject(1, "missing output descriptor");
    v.sink = &v.payload;
    v.payload.stride = 33;
    reject(1, "unaligned output stride");
    v.payload.stride = 64;
    v.payload.size = 63;
    reject(1, "short output allocation");
    v.payload.size = 64;
    v.payload.data = v.result.data();
    reject(1, "output/result overlap");
    v.payload.data = v.output.data();
    v.payload.data = v.input.data();
    reject(1, "output/input overlap");
    v.payload.data = v.output.data();
    v.payload.size = uint64_t(UINT32_MAX) + 1;
    reject(6, "output size limit");
    v.payload.size = 64;
}
void Cases()
{
    static_assert(CANN_CRYPTO_SM2_VERSION == 3);
    static_assert(sizeof(CannCryptoSm2VerifyInput) == 160 && sizeof(CannCryptoSm2SignInput) == 64);
    static_assert(sizeof(CannCryptoSm2EncryptInput) == 96 && sizeof(CannCryptoSm2DecryptInput) == 64);
    static_assert(offsetof(CannCryptoSm2VerifyInput, signature) == 64);
    static_assert(offsetof(CannCryptoSm2VerifyInput, input) == 128);
    static_assert(offsetof(CannCryptoSm2EncryptInput, plaintext) == 64);
    static_assert(offsetof(CannCryptoSm2DecryptInput, reserved) == 40);
    static_assert(sizeof(CannCryptoSm2Result) == 32 && sizeof(CannCryptoSm2Blob) == 16);
    static_assert(sizeof(CannCryptoSm2Output) == 24 && sizeof(CannCryptoSm2Results) == 16);
    for (unsigned api = 0; api < 5; ++api) {
        Invocation v;
        v.result.fill(0xA5);
        const auto saved = v.result;
        const auto reject = [&](int32_t code, const char* text) {
            Check(v.Call(api) == code && v.result == saved, text);
        };
        CheckEmptyAndRequiredDescriptors(v, api, reject);
        CheckBlobAndLimits(v, api, reject);
        if (api >= 2) {
            CheckOutputDescriptor(v, reject);
        }
#if !defined(SM2_TEST_HAS_NPU)
        Check(
            v.Call(api) == CANN_CRYPTO_SM2_NOT_SUPPORTED && v.result == saved,
            "CPU-only nonempty call preserves result");
        if (api < 3) {
            v.source = nullptr;
            Check(v.Call(api) == 3, "DIGEST permits null blob");
        }
#endif
    }
}
} // namespace
int main()
{
    try {
        Cases();
        std::cout << "SM2 ABI v3 typed inputs, empty calls and rejected-argument publication PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
