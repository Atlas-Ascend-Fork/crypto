/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "cann_crypto/sm4.h"
#include "../../op_kernel/sm4_feedback_core.h"
#include <openssl/evp.h>
#if defined(SM4_TEST_NATIVE)
#include <acl/acl.h>
#endif
#include <algorithm>
#include <array>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <new>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace cann_crypto::sm4;
using Block = std::array<uint8_t, 16>;
using Bytes = std::vector<uint8_t>;

void Check(bool ok, const char* what)
{
    if (!ok) {
        throw std::runtime_error(what);
    }
}
struct View {
    uint8_t* data;
    uint8_t GetValue(uint32_t offset) const { return data[offset]; }
    void SetValue(uint32_t offset, uint8_t value) { data[offset] = value; }
};

#if !defined(SM4_TEST_NATIVE)
uint32_t modelCores = 3;
unsigned launches = 0;
#endif

class Buffer {
public:
    explicit Buffer(size_t size) : size_(size)
    {
#if defined(SM4_TEST_NATIVE)
        Check(aclrtMalloc(&pointer_, size, ACL_MEM_MALLOC_NORMAL_ONLY) == ACL_SUCCESS, "aclrtMalloc");
#else
        pointer_ = ::operator new(size, std::align_val_t(32));
#endif
    }
    ~Buffer()
    {
#if defined(SM4_TEST_NATIVE)
        aclrtFree(pointer_);
#else
        ::operator delete(pointer_, std::align_val_t(32));
#endif
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    uint8_t* Data() const { return static_cast<uint8_t*>(pointer_); }

    void Put(const uint8_t* source)
    {
#if defined(SM4_TEST_NATIVE)
        Check(aclrtMemcpy(Data(), size_, source, size_, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS, "H2D");
#else
        std::copy_n(source, size_, Data());
#endif
    }

    Bytes Get() const
    {
        Bytes result(size_);
#if defined(SM4_TEST_NATIVE)
        Check(aclrtMemcpy(result.data(), size_, Data(), size_, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS, "D2H");
#else
        std::copy_n(Data(), size_, result.data());
#endif
        return result;
    }

private:
    size_t size_;
    void* pointer_ = nullptr;
};

Bytes Reference(const Block& key, const Block& counter, const Bytes& input, Operation operation)
{
    const EVP_CIPHER* cipher = EVP_sm4_ecb();
    switch (operation) {
        case Operation::Ctr:
            cipher = EVP_sm4_ctr();
            break;
        case Operation::CbcEncrypt:
        case Operation::CbcDecrypt:
            cipher = EVP_sm4_cbc();
            break;
        case Operation::CfbEncrypt:
        case Operation::CfbDecrypt:
            cipher = EVP_sm4_cfb128();
            break;
        case Operation::Ofb:
            cipher = EVP_sm4_ofb();
            break;
        default:
            break;
    }
    const bool decrypt =
        operation == Operation::Decrypt || operation == Operation::CbcDecrypt || operation == Operation::CfbDecrypt;
    const auto* iv = operation == Operation::Encrypt || operation == Operation::Decrypt ? nullptr : counter.data();
    std::unique_ptr<EVP_CIPHER_CTX, decltype(&EVP_CIPHER_CTX_free)> ctx{EVP_CIPHER_CTX_new(), EVP_CIPHER_CTX_free};
    Check(ctx != nullptr, "EVP context");
    Check(EVP_CipherInit_ex(ctx.get(), cipher, nullptr, key.data(), iv, !decrypt) == 1, "EVP init");
    Check(EVP_CIPHER_CTX_set_padding(ctx.get(), 0) == 1, "EVP padding");
    Bytes output(input.size() + 16);
    int bytes = 0, final = 0;
    Check(
        EVP_CipherUpdate(ctx.get(), output.data(), &bytes, input.data(), static_cast<int>(input.size())) == 1,
        "EVP update");
    Check(EVP_CipherFinal_ex(ctx.get(), output.data() + bytes, &final) == 1, "EVP final");
    Check(static_cast<size_t>(bytes + final) == input.size(), "EVP length");
    output.resize(input.size());
    return output;
}

std::vector<int32_t> GetStatuses(const Buffer& statuses)
{
    const auto raw = statuses.Get();
    Check(raw.size() % sizeof(int32_t) == 0, "misaligned test status size");
    std::vector<int32_t> values(raw.size() / sizeof(int32_t));
    std::copy(raw.begin(), raw.end(), reinterpret_cast<uint8_t*>(values.data()));
    return values;
}

uint32_t ModeFor(Operation op)
{
    if (IsCbc(op))
        return CANN_CRYPTO_SM4_CBC;
    if (op == Operation::CfbEncrypt || op == Operation::CfbDecrypt)
        return CANN_CRYPTO_SM4_CFB128;
    if (op == Operation::Ofb)
        return CANN_CRYPTO_SM4_OFB;
    if (op == Operation::Ctr)
        return CANN_CRYPTO_SM4_CTR;
    return CANN_CRYPTO_SM4_ECB;
}

Bytes Invoke(const Block& key, const Block& counter, const Bytes& input, Operation operation, void* stream)
{
    const auto padded = PaddedSize(static_cast<uint32_t>(input.size()));
    Buffer deviceKey(key.size() + 1), deviceIv(counter.size() + 1), deviceInput(input.size());
    Buffer deviceOutput(padded + 64), statuses(sizeof(int32_t));
    Bytes keyBytes(key.size() + 1), ivBytes(counter.size() + 1);
    std::copy(key.begin(), key.end(), keyBytes.begin() + 1);
    std::copy(counter.begin(), counter.end(), ivBytes.begin() + 1);
    deviceKey.Put(keyBytes.data());
    deviceIv.Put(ivBytes.data());
    deviceInput.Put(input.data());
    const Bytes guards(padded + 64, 0xA5);
    deviceOutput.Put(guards.data());
    const auto mode = ModeFor(operation);
    const CannCryptoSm4Batch batch{
        mode,
        1,
        input.size(),
        deviceKey.Data() + 1,
        mode == CANN_CRYPTO_SM4_ECB ? nullptr : deviceIv.Data() + 1,
        deviceInput.Data(),
        deviceOutput.Data() + 32,
        padded,
        reinterpret_cast<int32_t*>(statuses.Data())};
    const bool decrypt =
        operation == Operation::Decrypt || operation == Operation::CbcDecrypt || operation == Operation::CfbDecrypt;
    const auto result =
        decrypt ? CannCryptoSm4DecryptBatchDevice(&batch, stream) : CannCryptoSm4EncryptBatchDevice(&batch, stream);
    Check(result == CANN_CRYPTO_SM4_SUCCESS, "SM4 call");
    Check(GetStatuses(statuses)[0] == CANN_CRYPTO_SM4_SUCCESS, "SM4 row status");
    Check(deviceKey.Get() == keyBytes && deviceIv.Get() == ivBytes, "key or IV modified");
    Check(deviceInput.Get() == input, "input modified");
    const auto answer = deviceOutput.Get();
    Check(std::equal(answer.begin(), answer.begin() + 32, guards.begin()), "leading guard");
    Check(std::equal(answer.end() - 32, answer.end(), guards.end() - 32), "trailing guard");
    Check(
        std::all_of(answer.begin() + 32 + input.size(), answer.end() - 32, [](uint8_t byte) { return byte == 0; }),
        "alignment tail");
    return Bytes(answer.begin() + 32, answer.begin() + 32 + input.size());
}

constexpr Block StandardKey{0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef,
                            0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54, 0x32, 0x10};
constexpr Block StandardCipher{0x68, 0x1e, 0xdf, 0x34, 0xd2, 0x06, 0x96, 0x5e,
                               0x86, 0xb3, 0xe9, 0x4f, 0x53, 0x6e, 0x42, 0x46};

#if !defined(SM4_TEST_NATIVE)
// Independent GB/T 32907-2016 truth table, used only by the Host test.
constexpr uint8_t ExpectedSbox[256] = {
    0xd6, 0x90, 0xe9, 0xfe, 0xcc, 0xe1, 0x3d, 0xb7, 0x16, 0xb6, 0x14, 0xc2, 0x28, 0xfb, 0x2c, 0x05, 0x2b, 0x67, 0x9a,
    0x76, 0x2a, 0xbe, 0x04, 0xc3, 0xaa, 0x44, 0x13, 0x26, 0x49, 0x86, 0x06, 0x99, 0x9c, 0x42, 0x50, 0xf4, 0x91, 0xef,
    0x98, 0x7a, 0x33, 0x54, 0x0b, 0x43, 0xed, 0xcf, 0xac, 0x62, 0xe4, 0xb3, 0x1c, 0xa9, 0xc9, 0x08, 0xe8, 0x95, 0x80,
    0xdf, 0x94, 0xfa, 0x75, 0x8f, 0x3f, 0xa6, 0x47, 0x07, 0xa7, 0xfc, 0xf3, 0x73, 0x17, 0xba, 0x83, 0x59, 0x3c, 0x19,
    0xe6, 0x85, 0x4f, 0xa8, 0x68, 0x6b, 0x81, 0xb2, 0x71, 0x64, 0xda, 0x8b, 0xf8, 0xeb, 0x0f, 0x4b, 0x70, 0x56, 0x9d,
    0x35, 0x1e, 0x24, 0x0e, 0x5e, 0x63, 0x58, 0xd1, 0xa2, 0x25, 0x22, 0x7c, 0x3b, 0x01, 0x21, 0x78, 0x87, 0xd4, 0x00,
    0x46, 0x57, 0x9f, 0xd3, 0x27, 0x52, 0x4c, 0x36, 0x02, 0xe7, 0xa0, 0xc4, 0xc8, 0x9e, 0xea, 0xbf, 0x8a, 0xd2, 0x40,
    0xc7, 0x38, 0xb5, 0xa3, 0xf7, 0xf2, 0xce, 0xf9, 0x61, 0x15, 0xa1, 0xe0, 0xae, 0x5d, 0xa4, 0x9b, 0x34, 0x1a, 0x55,
    0xad, 0x93, 0x32, 0x30, 0xf5, 0x8c, 0xb1, 0xe3, 0x1d, 0xf6, 0xe2, 0x2e, 0x82, 0x66, 0xca, 0x60, 0xc0, 0x29, 0x23,
    0xab, 0x0d, 0x53, 0x4e, 0x6f, 0xd5, 0xdb, 0x37, 0x45, 0xde, 0xfd, 0x8e, 0x2f, 0x03, 0xff, 0x6a, 0x72, 0x6d, 0x6c,
    0x5b, 0x51, 0x8d, 0x1b, 0xaf, 0x92, 0xbb, 0xdd, 0xbc, 0x7f, 0x11, 0xd9, 0x5c, 0x41, 0x1f, 0x10, 0x5a, 0xd8, 0x0a,
    0xc1, 0x31, 0x88, 0xa5, 0xcd, 0x7b, 0xbd, 0x2d, 0x74, 0xd0, 0x12, 0xb8, 0xe5, 0xb4, 0xb0, 0x89, 0x69, 0x97, 0x4a,
    0x0c, 0x96, 0x77, 0x7e, 0x65, 0xb9, 0xf1, 0x09, 0xc5, 0x6e, 0xc6, 0x84, 0x18, 0xf0, 0x7d, 0xec, 0x3a, 0xdc, 0x4d,
    0x20, 0x79, 0xee, 0x5f, 0x3e, 0xd7, 0xcb, 0x39, 0x48,
};

void CheckSbox()
{
    for (uint32_t x = 0; x < 256; ++x) {
        const uint32_t p1 = (x + 73) & 255, p2 = x ^ 0xa5, p3 = (255 - x);
        const uint32_t input = x | (p1 << 8) | (p2 << 16) | (p3 << 24);
        const uint32_t expected = uint32_t(ExpectedSbox[x]) | (uint32_t(ExpectedSbox[p1]) << 8) |
                                  (uint32_t(ExpectedSbox[p2]) << 16) | (uint32_t(ExpectedSbox[p3]) << 24);
        Check(Substitute(input) == expected, "SM4 S-box truth table in all byte lanes");
    }
}
#endif

void KnownAnswers(void* stream)
{
    const Bytes plain(StandardKey.begin(), StandardKey.end());
    const Bytes cipher(StandardCipher.begin(), StandardCipher.end());
    Check(Invoke(StandardKey, {}, plain, Operation::Encrypt, stream) == cipher, "SM4 standard encrypt vector");
    Check(Invoke(StandardKey, {}, cipher, Operation::Decrypt, stream) == plain, "SM4 standard decrypt vector");
    Check(
        Invoke(StandardKey, StandardKey, Bytes(16), Operation::Ctr, stream) == cipher,
        "CTR first counter equals standard block result");
#if !defined(SM4_TEST_NATIVE)
    CheckSbox();
    constexpr Block Million{0x59, 0x52, 0x98, 0xc7, 0xc6, 0xfd, 0x27, 0x1f,
                            0x04, 0x02, 0xf8, 0x04, 0xc3, 0x3d, 0x3f, 0x66};
    auto keyBytes = StandardKey;
    uint32_t roundKeys[32];
    ExpandKey(View{keyBytes.data()}, roundKeys, false);
    Check(roundKeys[0] == 0xf12186f9U && roundKeys[31] == 0x9124a012U, "standard round key endpoints");
    Counter x{0x01234567, 0x89abcdef, 0xfedcba98, 0x76543210};
    for (uint32_t i = 0; i < 1000000; ++i) {
        x = Transform(x, roundKeys);
    }
    keyBytes = Million;
    const View target{keyBytes.data()};
    Check(
        x.hi == ReadBe(target, 0) && x.midHi == ReadBe(target, 4) && x.midLo == ReadBe(target, 8) &&
            x.lo == ReadBe(target, 12),
        "million-round known answer");
    WipeRoundKeys(roundKeys);
#endif
}

constexpr size_t CtrEcbEdges[] = {
    1,
    15,
    16,
    17,
    31,
    32,
    33,
    47,
    48,
    63,
    64,
    65,
    240,
    255,
    256,
    257,
    271,
    272,
    511,
    512,
    513,
    1023,
    1024,
    1025,
    10241,
    LargeTileThreshold - 1,
    LargeTileThreshold,
    LargeTileThreshold + 1,
    LargeTileThreshold + LargeTileBytes + 3};

unsigned Differential(void* stream)
{
    std::mt19937_64 generator(0x534d345f455650ULL);
    unsigned checks = 0;
    for (size_t i = 0; i < std::size(CtrEcbEdges) + 48; ++i) {
        const size_t n = i < std::size(CtrEcbEdges) ? CtrEcbEdges[i] : 1 + generator() % 12288;
#if !defined(SM4_TEST_NATIVE)
        constexpr uint32_t coreCounts[] = {1, 3, 40};
        modelCores = coreCounts[i % 3];
#endif
        Block key{}, counter{};
        for (size_t j = 0; j < key.size(); ++j) {
            key[j] = static_cast<uint8_t>(generator());
            counter[j] = static_cast<uint8_t>(generator());
        }
        // Force carry across the low word, and across three low words.
        if (i % 7 == 0) {
            counter[3] = 0x55;
            std::fill(counter.begin() + 4, counter.end(), 0xFF);
        } else if (i % 5 == 0) {
            counter[11] = 0x55;
            std::fill(counter.end() - 4, counter.end(), 0xFF);
        }
        Bytes input(n);
        for (auto& byte : input) {
            byte = static_cast<uint8_t>(generator());
        }
        const auto ciphertext = Reference(key, counter, input, Operation::Ctr);
        const std::string context = "OpenSSL differential case " + std::to_string(i) + " bytes " + std::to_string(n);
        Check(Invoke(key, counter, input, Operation::Ctr, stream) == ciphertext, context.c_str());
        Check(Invoke(key, counter, ciphertext, Operation::Ctr, stream) == input, "CTR decrypt interoperability");
        checks += 2;
        input.resize((n + 15) & ~size_t(15), 0x42);
        const auto ecb = Reference(key, {}, input, Operation::Encrypt);
        Check(Invoke(key, {}, input, Operation::Encrypt, stream) == ecb, "ECB encrypt differential");
        Check(Invoke(key, {}, ecb, Operation::Decrypt, stream) == input, "ECB decrypt interoperability");
        checks += 2;
    }
    return checks;
}

constexpr size_t FeedbackEdges[] = {
    1,
    15,
    16,
    17,
    31,
    32,
    33,
    255,
    256,
    257,
    271,
    272,
    1023,
    1024,
    1025,
    10241,
    LargeTileThreshold - 1,
    LargeTileThreshold,
    LargeTileThreshold + 1};

unsigned FeedbackDifferential(void* stream)
{
    std::mt19937_64 generator(0x534d345f4644424bULL);
    const auto fill = [&](auto& bytes) {
        for (auto& byte : bytes)
            byte = static_cast<uint8_t>(generator());
    };
    unsigned cases = 0;
    for (size_t i = 0; i < std::size(FeedbackEdges) + 24; ++i) {
#if !defined(SM4_TEST_NATIVE)
        constexpr uint32_t coreCounts[] = {1, 3, 40};
        modelCores = coreCounts[i % 3];
#endif
        const size_t size = i < std::size(FeedbackEdges) ? FeedbackEdges[i] : 1 + generator() % 4096;
        Block key{}, iv{};
        fill(key);
        fill(iv);
        Bytes input(size);
        fill(input);
        for (const auto op : {Operation::CbcEncrypt, Operation::CfbEncrypt, Operation::Ofb}) {
            Bytes plain = input;
            if (op == Operation::CbcEncrypt)
                plain.resize((size + 15) & ~size_t(15), 0x42);
            const auto reverse = op == Operation::CbcEncrypt ? Operation::CbcDecrypt :
                                 op == Operation::CfbEncrypt ? Operation::CfbDecrypt :
                                                               Operation::Ofb;
            const auto expected = Reference(key, iv, plain, op);
            const auto ivBefore = iv;
            Check(Invoke(key, iv, plain, op, stream) == expected, "feedback mode encrypt differential");
            Check(Invoke(key, iv, expected, reverse, stream) == plain, "feedback mode decrypt interoperability");
            Check(iv == ivBefore, "feedback mode changed Host IV");
            cases += 2;
        }
    }
    return cases;
}

void InvalidCalls(void* stream)
{
    alignas(32) uint8_t input[128]{}, output[128]{};
    alignas(32) int32_t statuses[4]{};
    const Block iv{};
    const CannCryptoSm4Batch valid{CANN_CRYPTO_SM4_ECB, 1, 16, input + 64, nullptr, input, output, 32, statuses};
    const auto reject = [&](const auto& mutate, int32_t expected = CANN_CRYPTO_SM4_BAD_ARGUMENT) {
        auto batch = valid;
        mutate(batch);
        Check(CannCryptoSm4EncryptBatchDevice(&batch, stream) == expected, "reject bad batch parameters");
        Check(CannCryptoSm4DecryptBatchDevice(&batch, stream) == expected, "reject bad decrypt parameters");
    };
#if !defined(SM4_TEST_NATIVE)
    const auto before = launches;
#endif
    reject([](auto& b) { b.messageBytes = 15; });
    reject([](auto& b) { b.input++; });
    reject([](auto& b) { b.output++; });
    reject([](auto& b) { b.outputCapacity = 16; });
    reject([](auto& b) { b.mode = CANN_CRYPTO_SM4_CTR + 1; });
    reject([](auto& b) { b.mode = CANN_CRYPTO_SM4_CTR; });
    reject([](auto& b) { b.output = const_cast<uint8_t*>(b.input); });
    reject([&](auto& b) { b.keys = output + 16; });
    reject([&](auto& b) {
        b.mode = CANN_CRYPTO_SM4_CTR;
        b.ivs = output + 16;
    });
    reject([&](auto& b) {
        b.mode = CANN_CRYPTO_SM4_CBC;
        b.ivs = iv.data();
        b.messageBytes = 17;
    });
    reject([](auto& b) { b.status = reinterpret_cast<int32_t*>(b.output + 16); });
    reject([](auto& b) { b.status = nullptr; });
    reject([](auto& b) { b.batchSize = UINT32_MAX; }, CANN_CRYPTO_SM4_INPUT_TOO_LONG);
    reject([](auto& b) { b.messageBytes = UINT64_C(0x100000000); }, CANN_CRYPTO_SM4_INPUT_TOO_LONG);
    reject([](auto& b) { b.input = reinterpret_cast<const uint8_t*>(UINTPTR_MAX & ~uintptr_t(7)); });
    Check(CannCryptoSm4EncryptBatchDevice(&valid, nullptr) == CANN_CRYPTO_SM4_BAD_ARGUMENT, "reject missing stream");
    Check(
        std::all_of(std::begin(output), std::end(output), [](uint8_t byte) { return byte == 0; }) && statuses[0] == 0,
        "invalid arguments preserve output and status");
#if !defined(SM4_TEST_NATIVE)
    Check(launches == before, "invalid arguments never dispatch");
#endif

    Block last{};
    last.fill(0xFF);
    Check(
        Invoke(StandardKey, last, Bytes(16), Operation::Ctr, stream) ==
            Reference(StandardKey, last, Bytes(16), Operation::Ctr),
        "last legal counter");
}

void ExpectRow(Bytes& output, uint32_t row, uint32_t stride, const Bytes& payload)
{
    if (stride == 0)
        return;
    auto first = output.begin() + 32 + size_t(row) * stride;
    std::copy(payload.begin(), payload.end(), first);
    std::fill(first + payload.size(), first + stride, 0);
}

struct ClassicBatchFixture {
    Bytes keys, ivs, plain, cipher, expectedCipher, expectedPlain;
    std::vector<int32_t> expectedStatus;
};

void FillClassicBatch(
    ClassicBatchFixture& fixture, Operation op, uint32_t rows, uint32_t size, uint32_t stride, bool overflow)
{
    const auto mode = ModeFor(op);
    std::mt19937_64 generator(0x534d344241544348ULL + mode);
    const auto fill = [&](auto& bytes) {
        for (auto& value : bytes)
            value = static_cast<uint8_t>(generator());
    };
    for (uint32_t row = 0; row < rows; ++row) {
        Block key{}, iv{};
        Bytes data(size);
        fill(key);
        fill(iv);
        fill(data);
        const bool bad = overflow && row % 3 == 1;
        if (bad)
            iv.fill(0xFF);
        std::copy(key.begin(), key.end(), fixture.keys.begin() + row * 16);
        std::copy(iv.begin(), iv.end(), fixture.ivs.begin() + row * 16);
        std::copy(data.begin(), data.end(), fixture.plain.begin() + row * stride);
        if (bad) {
            fixture.expectedStatus[row] = CANN_CRYPTO_SM4_COUNTER_OVERFLOW;
        } else {
            const auto answer = Reference(key, iv, data, op);
            std::copy(answer.begin(), answer.end(), fixture.cipher.begin() + row * stride);
            ExpectRow(fixture.expectedCipher, row, stride, answer);
            ExpectRow(fixture.expectedPlain, row, stride, data);
        }
    }
}

void CheckClassicBatch(Operation op, uint32_t rows, uint32_t size, bool overflow, void* stream)
{
    const auto mode = ModeFor(op);
    const uint32_t stride = PaddedSize(size);
    const uint32_t span = (rows - 1) * stride + size;
    Bytes keys(rows * 16), ivs(rows * 16);
    Bytes plain(span, 0xA5), cipher(span, 0xA5);
    Bytes guards(rows * stride + 64, 0xA5), expectedCipher = guards, expectedPlain = guards;
    std::vector<int32_t> expectedStatus(rows, CANN_CRYPTO_SM4_SUCCESS);
    ClassicBatchFixture fixture{
        std::move(keys),           std::move(ivs),           std::move(plain),         std::move(cipher),
        std::move(expectedCipher), std::move(expectedPlain), std::move(expectedStatus)};
    FillClassicBatch(fixture, op, rows, size, stride, overflow);

    Buffer key(fixture.keys.size()), iv(fixture.ivs.size()), source(span), destination(guards.size()),
        status(rows * sizeof(int32_t));
    key.Put(fixture.keys.data());
    iv.Put(fixture.ivs.data());
    source.Put(fixture.plain.data());
    destination.Put(guards.data());
    const CannCryptoSm4Batch batch{
        mode,
        rows,
        size,
        key.Data(),
        mode == CANN_CRYPTO_SM4_ECB ? nullptr : iv.Data(),
        source.Data(),
        destination.Data() + 32,
        uint64_t(rows) * stride,
        reinterpret_cast<int32_t*>(status.Data())};
    Check(CannCryptoSm4EncryptBatchDevice(&batch, stream) == CANN_CRYPTO_SM4_SUCCESS, "classic batch encrypt dispatch");
    Check(
        destination.Get() == fixture.expectedCipher && GetStatuses(status) == fixture.expectedStatus,
        "classic batch encrypt payload or state");
    Check(source.Get() == fixture.plain, "classic batch encrypt modified input");
    source.Put(fixture.cipher.data());
    destination.Put(guards.data());
    Check(CannCryptoSm4DecryptBatchDevice(&batch, stream) == CANN_CRYPTO_SM4_SUCCESS, "classic batch decrypt dispatch");
    Check(
        destination.Get() == fixture.expectedPlain && GetStatuses(status) == fixture.expectedStatus,
        "classic batch decrypt payload or state");
    Check(
        source.Get() == fixture.cipher && key.Get() == fixture.keys && iv.Get() == fixture.ivs,
        "classic batch changed read-only data");
}

void EmptyClassicBatch(void* stream)
{
    constexpr uint32_t rows = 5;
    Buffer status(rows * sizeof(int32_t));
    const Bytes pending(rows * sizeof(int32_t), 0xFF);
    status.Put(pending.data());
    const CannCryptoSm4Batch batch{
        CANN_CRYPTO_SM4_CBC, rows, 0, nullptr, nullptr, nullptr, nullptr, 0, reinterpret_cast<int32_t*>(status.Data())};
    Check(
        CannCryptoSm4DecryptBatchDevice(&batch, stream) == CANN_CRYPTO_SM4_SUCCESS &&
            GetStatuses(status) == std::vector<int32_t>(rows, CANN_CRYPTO_SM4_SUCCESS),
        "empty classic messages");
}
} // namespace

#if !defined(SM4_TEST_NATIVE)
namespace cann_crypto::sm4 {
namespace {
void ModelProcessTiles(
    const uint8_t* input, uint8_t* output, uint32_t size, Operation operation, uint32_t lanes, Counter initial,
    const uint32_t (&roundKeys)[32])
{
    const uint32_t tileBytes = ChooseTileBytes(size);
    const uint32_t tiles = TileCount(size, tileBytes);
    const bool feedbackMode = IsFeedback(operation);
    for (uint32_t lane = 0; lane < lanes; ++lane) {
        const auto range = Partition(tiles, lane, lanes);
        auto feedback = initial;
        if (feedbackMode && range.begin != 0) {
            feedback = ReadFeedbackBlock(View{const_cast<uint8_t*>(input)}, range.begin * tileBytes - 16, 16);
        }
        for (uint32_t tile = range.begin; tile < range.end; ++tile) {
            const uint32_t offset = tile * tileBytes;
            const auto valid = std::min(size - offset, tileBytes);
            uint8_t bytes[LargeTileBytes];
            std::copy_n(input + offset, valid, bytes);
            View local{bytes};
            if (feedbackMode) {
                ProcessFeedbackTile(local, valid, operation, feedback, roundKeys);
            } else {
                ProcessTile(local, valid, offset, operation, initial, roundKeys);
            }
            std::copy_n(bytes, PaddedSize(valid), output + offset);
        }
    }
}
} // namespace

int32_t RunDevice(const Job& job)
{
    ++launches;
    const auto& batch = job.batch;
    const auto size = static_cast<uint32_t>(batch.messageBytes);
    const uint32_t tileBytes = ChooseTileBytes(size);
    const uint32_t tiles = TileCount(size, tileBytes);
    const uint32_t groups = std::min(batch.batchSize, modelCores);
    if (groups == 0) {
        return CANN_CRYPTO_SM4_RUNTIME_FAILURE;
    }
    const uint32_t lanes = FeedbackIsSequential(job.operation) ? 1U : std::min(tiles, modelCores / groups);
    for (uint32_t row = 0; row < batch.batchSize; ++row) {
        batch.status[row] = CANN_CRYPTO_SM4_SUCCESS;
        if (size == 0)
            continue;
        const auto* key = batch.keys + row * 16;
        const auto* input = batch.input + row * job.stride;
        auto* output = batch.output + row * job.stride;
        Counter initial{};
        if (job.operation != Operation::Encrypt && job.operation != Operation::Decrypt) {
            constexpr uint32_t ivBytes = CANN_CRYPTO_SM4_BLOCK_BYTES;
            initial = ReadFeedbackBlock(View{const_cast<uint8_t*>(batch.ivs + row * ivBytes)}, 0, ivBytes);
        }
        if (job.operation == Operation::Ctr) {
            auto last = initial;
            if (!AddCounter(last, (size - 1) / 16)) {
                batch.status[row] = CANN_CRYPTO_SM4_COUNTER_OVERFLOW;
                continue;
            }
        }

        uint32_t roundKeys[32];
        ExpandKey(
            View{const_cast<uint8_t*>(key)}, roundKeys,
            job.operation == Operation::Decrypt || job.operation == Operation::CbcDecrypt);
        ModelProcessTiles(input, output, size, job.operation, lanes, initial, roundKeys);
        WipeRoundKeys(roundKeys);
    }
    return CANN_CRYPTO_SM4_SUCCESS;
}
} // namespace cann_crypto::sm4
#endif

int main()
{
#if defined(SM4_TEST_NATIVE)
    if (aclInit(nullptr) != ACL_SUCCESS) {
        return 1;
    }
    const bool device = aclrtSetDevice(0) == ACL_SUCCESS;
    aclrtStream stream = nullptr;
#else
    int dummyStream = 0;
    void* stream = &dummyStream;
#endif
    int result = 0;
    try {
#if defined(SM4_TEST_NATIVE)
        Check(device && aclrtCreateStream(&stream) == ACL_SUCCESS, "ACL setup");
#endif
        std::cout << "Oracle: " << OpenSSL_version(OPENSSL_VERSION) << '\n';
        KnownAnswers(stream);
        InvalidCalls(stream);
        const auto checks = Differential(stream);
        std::cout << "SM4 known answers, boundary/guard checks and " << checks << " EVP comparisons passed\n";
        const auto feedbackChecks = FeedbackDifferential(stream);
        std::cout << "SM4 CBC, CFB128 and OFB: " << feedbackChecks << " EVP comparisons passed\n";
        EmptyClassicBatch(stream);
        CheckClassicBatch(Operation::Encrypt, 7, 272, false, stream);
        CheckClassicBatch(Operation::CbcEncrypt, 67, 272, false, stream);
        CheckClassicBatch(Operation::CfbEncrypt, 73, 257, false, stream);
        CheckClassicBatch(Operation::Ofb, 9, 257, false, stream);
        CheckClassicBatch(Operation::Ctr, 41, 257, true, stream);
        std::cout << "SM4 classic multi-message batches passed, including mixed CTR overflow\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        result = 1;
    }
#if defined(SM4_TEST_NATIVE)
    if (stream && aclrtDestroyStream(stream) != ACL_SUCCESS)
        result = 1;
    if (device && aclrtResetDevice(0) != ACL_SUCCESS)
        result = 1;
    if (aclFinalize() != ACL_SUCCESS)
        result = 1;
#endif
    return result;
}
