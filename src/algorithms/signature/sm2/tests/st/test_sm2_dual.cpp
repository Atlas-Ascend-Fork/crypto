/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <securec.h>
#include "cann_crypto/sm2.h"
#include "../../sm2_internal.h"
#include "../../../../../primitives/sm2/verify_status_map.h"
#include "../vectors/verify_vectors.h"
#include "../../../../../../tests/npu/vectors/message_fixtures.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <thread>
#include <exception>
#if !defined(SM2_DUAL_HOST_MODEL)
#include "acl/acl.h"
#else
#include "../model/faults.h"
#endif
namespace {
struct VerifyCase {
    uint8_t publicKey[64]{}, signature[64]{}, digest[32]{};
    uint32_t idOffset = 0, idLength = 0, dataOffset = 0, dataLength = 0;
    uint32_t reserved[4]{};
};
void Check(bool success, const char* text)
{
    if (!success)
        throw std::runtime_error(text);
}
std::vector<uint8_t> Hex(const char* text)
{
    std::vector<uint8_t> bytes;
    for (size_t i = 0; text[i]; i += 2)
        bytes.push_back(static_cast<uint8_t>(std::stoul(std::string(text + i, 2), nullptr, 16)));
    return bytes;
}
struct Buffer {
    void* pointer = nullptr;
    size_t bytes;
    explicit Buffer(size_t size) : bytes(std::max(size_t(32), size))
    {
#if defined(SM2_DUAL_HOST_MODEL)
        pointer = ::operator new(bytes, std::align_val_t(32));
#else
        Check(aclrtMalloc(&pointer, bytes, ACL_MEM_MALLOC_NORMAL_ONLY) == ACL_SUCCESS, "device allocation");
#endif
    }
    ~Buffer()
    {
#if defined(SM2_DUAL_HOST_MODEL)
        ::operator delete(pointer, std::align_val_t(32));
#else
        aclrtFree(pointer);
#endif
    }
    void Put(const void* input, size_t count)
    {
#if defined(SM2_DUAL_HOST_MODEL)
        if (memcpy_s(pointer, bytes, input, count) != EOK)
            throw std::runtime_error("model upload");
#else
        Check(aclrtMemcpy(pointer, bytes, input, count, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS, "input transfer");
#endif
    }
    void Get(void* output, size_t count)
    {
#if defined(SM2_DUAL_HOST_MODEL)
        if (memcpy_s(output, count, pointer, count) != EOK)
            throw std::runtime_error("model download");
#else
        Check(aclrtMemcpy(output, count, pointer, count, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS, "output transfer");
#endif
    }
};
uint32_t Reference(const VerifyCase& packet, const std::vector<uint8_t>& blob, uint32_t mode)
{
    namespace sm = cann_crypto::sm2;
    sm::PublicKeyBytes key{};
    sm::SignatureBytes signature{};
    sm::Digest digest{};
    std::copy_n(packet.publicKey, 64, key.begin());
    std::copy_n(packet.signature, 64, signature.begin());
    std::copy_n(packet.digest, 32, digest.begin());
    if (!mode)
        return sm::abi::PublicVerifyStatus(uint32_t(sm::VerifyDigest(digest, key, signature)));
    for (auto value : packet.reserved)
        if (value)
            return CANN_CRYPTO_SM2_STATUS_INVALID_INPUT;
    if (packet.idLength > 8191)
        return CANN_CRYPTO_SM2_STATUS_ID_TOO_LONG;
    const auto size = blob.size();
    if (packet.idOffset > size || packet.idLength > size - packet.idOffset || packet.dataOffset > size ||
        packet.dataLength > size - packet.dataOffset)
        return CANN_CRYPTO_SM2_STATUS_INVALID_INPUT;
    const auto* id = packet.idLength ? blob.data() + packet.idOffset : nullptr;
    const auto* message = packet.dataLength ? blob.data() + packet.dataOffset : nullptr;
    return sm::abi::PublicVerifyStatus(
        uint32_t(sm::VerifyMessage(message, packet.dataLength, id, packet.idLength, key, signature)));
}
constexpr size_t FIXTURE_COUNT = sizeof(MESSAGE_FIXTURES) / sizeof(MESSAGE_FIXTURES[0]);
struct VerifyFixture {
    std::vector<VerifyCase> packets{FIXTURE_COUNT + 11};
    std::vector<uint8_t> blob;
};

void SetBoundaryVerifyRows(VerifyFixture& fixture)
{
    auto& packets = fixture.packets;
    constexpr size_t first = FIXTURE_COUNT;
    for (size_t i = first; i < packets.size(); ++i)
        packets[i] = packets[0];
    std::fill_n(packets[first].publicKey, 64, 0);
    std::fill_n(packets[first].signature, 64, 0);
    packets[first + 1].idLength = 8192;
    packets[first + 2].dataOffset = UINT32_MAX;
    packets[first + 2].dataLength = 5;
    const uint8_t defaultId[] = "1234567812345678";
    packets[first + 3].idOffset = fixture.blob.size();
    packets[first + 3].idLength = 16;
    fixture.blob.insert(fixture.blob.end(), defaultId, defaultId + 16);
    packets[first + 4].idLength = 0;
    for (size_t j = 0; j < 5; ++j) {
        auto& packet = packets[first + 5 + j];
        const auto& kat = VERIFY_VECTORS[j];
        auto x = Hex(kat.x), y = Hex(kat.y), e = Hex(kat.e), rr = Hex(kat.r), ss = Hex(kat.s);
        std::copy(x.begin(), x.end(), packet.publicKey);
        std::copy(y.begin(), y.end(), packet.publicKey + 32);
        std::copy(e.begin(), e.end(), packet.digest);
        std::copy(rr.begin(), rr.end(), packet.signature);
        std::copy(ss.begin(), ss.end(), packet.signature + 32);
    }
    packets[first + 10].reserved[0] = 1;
    std::fill_n(packets[first + 10].digest + 16, 16, 0xFF);
}

VerifyFixture MakeVerifyFixture()
{
    VerifyFixture fixture;
    auto& blob = fixture.blob;
    for (size_t i = 0; i < FIXTURE_COUNT; ++i) {
        const auto& test = MESSAGE_FIXTURES[i];
        auto& packet = fixture.packets[i];
        const auto key = Hex(test.key), sig = Hex(test.signature), digest = Hex(test.digest);
        std::copy(key.begin(), key.end(), packet.publicKey);
        std::copy(sig.begin(), sig.end(), packet.signature);
        std::copy(digest.begin(), digest.end(), packet.digest);
        const auto id = Hex(test.id), message = Hex(test.message);
        packet.idOffset = blob.size();
        packet.idLength = id.size();
        blob.insert(blob.end(), id.begin(), id.end());
        packet.dataOffset = blob.size();
        packet.dataLength = message.size();
        blob.insert(blob.end(), message.begin(), message.end());
    }
    SetBoundaryVerifyRows(fixture);
    return fixture;
}

std::vector<CannCryptoSm2VerifyInput> MakeVerifyPackets(const std::vector<VerifyCase>& packets, uint32_t mode)
{
    std::vector<CannCryptoSm2VerifyInput> compact(packets.size());
    for (size_t i = 0; i < packets.size(); ++i) {
        const auto& packet = packets[i];
        std::copy_n(packet.publicKey, 64, compact[i].publicKey);
        std::copy_n(packet.signature, 64, compact[i].signature);
        if (mode == CANN_CRYPTO_SM2_DIGEST) {
            std::copy_n(packet.digest, 32, compact[i].input.digest);
        } else {
            auto& message = compact[i].input.message;
            message.id = {packet.idOffset, packet.idLength};
            message.message = {packet.dataOffset, packet.dataLength};
            std::copy_n(packet.reserved, 4, message.reserved);
        }
    }
    return compact;
}

uint32_t ExpectedVerifyStatus(const VerifyFixture& fixture, size_t row, uint32_t mode)
{
    if (row >= FIXTURE_COUNT)
        return Reference(fixture.packets[row], fixture.blob, mode);
    // Frozen OpenSSL outcomes are independent of the shared mapping.
    return MESSAGE_FIXTURES[row].valid ? CANN_CRYPTO_SM2_STATUS_OK : CANN_CRYPTO_SM2_STATUS_INVALID_SIGNATURE;
}

void CheckVerifyResults(
    const VerifyFixture& fixture, uint32_t mode, const std::vector<CannCryptoSm2Result>& hybrid,
    const std::vector<CannCryptoSm2Result>& answer)
{
    for (size_t i = 0; i < fixture.packets.size(); ++i) {
        const auto expected = ExpectedVerifyStatus(fixture, i, mode);
        const auto& device = answer[i + 1];
        Check(device.status == expected && hybrid[i].status == expected, "reference/device/assist row status");
        Check(std::memcmp(&device, &hybrid[i], sizeof(hybrid[i])) == 0, "identical result bytes");
        Check(device.length == 0, "verification length zero");
        for (auto word : device.reserved)
            Check(word == 0, "verification result reserved");
    }
}

void CheckMalformedVerifyRows(const std::vector<CannCryptoSm2Result>& answer, uint32_t mode)
{
    const auto* boundary = answer.data() + 1 + FIXTURE_COUNT;
    Check(
        boundary[0].status == CANN_CRYPTO_SM2_STATUS_INVALID_PUBLIC_KEY,
        "invalid public key takes precedence over invalid signature");
    Check(
        boundary[10].status == (mode == CANN_CRYPTO_SM2_MESSAGE ? CANN_CRYPTO_SM2_STATUS_INVALID_INPUT :
                                                                  CANN_CRYPTO_SM2_STATUS_INVALID_SIGNATURE),
        "only MESSAGE has reserved metadata");
    if (mode == CANN_CRYPTO_SM2_MESSAGE) {
        Check(boundary[1].status == CANN_CRYPTO_SM2_STATUS_ID_TOO_LONG, "explicit ID limit");
        Check(boundary[2].status == CANN_CRYPTO_SM2_STATUS_INVALID_INPUT, "invalid message slice");
    }
}

bool Untouched(const CannCryptoSm2Result& result)
{
    const auto* p = reinterpret_cast<const uint8_t*>(&result);
    return std::all_of(p, p + sizeof(result), [](uint8_t b) { return b == 0xa5; });
}

void InitializeResults(std::vector<CannCryptoSm2Result>& results, const char* label)
{
    const auto bytes = results.size() * sizeof(results[0]);
    if (memset_s(results.data(), bytes, 0xa5, bytes) != EOK)
        throw std::runtime_error(label);
}

void CheckVerifyMode(
    const VerifyFixture& fixture, Buffer& records, Buffer& output, const CannCryptoSm2Blob& deviceBlob, uint32_t mode,
    void* stream)
{
    const auto count = fixture.packets.size();
    std::vector<CannCryptoSm2Result> hybrid(count + 1), answer(count + 2);
    InitializeResults(hybrid, "hybrid status initialize");
    InitializeResults(answer, "device status initialize");
    output.Put(answer.data(), answer.size() * sizeof(answer[0]));
    const auto compact = MakeVerifyPackets(fixture.packets, mode);
    records.Put(compact.data(), compact.size() * sizeof(compact[0]));
    const CannCryptoSm2Blob hostBlob{fixture.blob.data(), fixture.blob.size()};
    const auto* hostSource = mode == CANN_CRYPTO_SM2_MESSAGE ? &hostBlob : nullptr;
    const auto* deviceSource = mode == CANN_CRYPTO_SM2_MESSAGE ? &deviceBlob : nullptr;
    const CannCryptoSm2Results hostResults{hybrid.data(), count};
    CannCryptoSm2Results deviceResults{static_cast<CannCryptoSm2Result*>(output.pointer) + 1, count};
    const auto* devicePackets = static_cast<CannCryptoSm2VerifyInput*>(records.pointer);
    Check(
        CannCryptoSm2VerifyCpuAssisted(compact.data(), count, mode, hostSource, &hostResults, stream) == 0,
        "CPU-assisted compact API");
    Check(
        CannCryptoSm2VerifyDevice(devicePackets, count, mode, deviceSource, &deviceResults, stream) == 0,
        "device compact API");
    output.Get(answer.data(), answer.size() * sizeof(answer[0]));
    CheckVerifyResults(fixture, mode, hybrid, answer);
    CheckMalformedVerifyRows(answer, mode);
    Check(Untouched(hybrid.back()) && Untouched(answer.front()) && Untouched(answer.back()), "verify output guards");
    deviceResults.capacity = count - 1;
    Check(
        CannCryptoSm2VerifyDevice(devicePackets, count, mode, deviceSource, &deviceResults, stream) ==
            CANN_CRYPTO_SM2_BAD_ARGUMENT,
        "verify capacity");
#if defined(SM2_DUAL_HOST_MODEL)
    const auto saved = hybrid;
    cann_crypto::sm2::test::failProjective = true;
    Check(
        CannCryptoSm2VerifyCpuAssisted(compact.data(), count, mode, hostSource, &hostResults, stream) ==
                CANN_CRYPTO_SM2_RUNTIME_FAILURE &&
            std::memcmp(saved.data(), hybrid.data(), saved.size() * sizeof(saved[0])) == 0,
        "CPU-assisted runtime failure preserves host output");
#endif
    std::cout << "SM2 unified verify mode=" << mode << " rows=" << count << " reference/device/assist PASS\n";
}

void Cases(void* stream)
{
    const auto fixture = MakeVerifyFixture();
    const auto& blob = fixture.blob;
    Buffer records(fixture.packets.size() * sizeof(CannCryptoSm2VerifyInput)), bytes(blob.size());
    Buffer output((fixture.packets.size() + 2) * sizeof(CannCryptoSm2Result));
    if (!blob.empty())
        bytes.Put(blob.data(), blob.size());
    const CannCryptoSm2Blob deviceBlob{static_cast<uint8_t*>(bytes.pointer), blob.size()};
    for (uint32_t mode : {CANN_CRYPTO_SM2_DIGEST, CANN_CRYPTO_SM2_MESSAGE})
        CheckVerifyMode(fixture, records, output, deviceBlob, mode, stream);
}
} // namespace
int main(int argc, char**)
{
    try {
#if defined(SM2_DUAL_HOST_MODEL)
        (void)argc;
        Cases(reinterpret_cast<void*>(uintptr_t(1)));
#else
        Check(aclInit(nullptr) == ACL_SUCCESS, "aclInit");
        Check(aclrtSetDevice(0) == ACL_SUCCESS, "aclrtSetDevice");
        aclrtStream stream = nullptr;
        Check(aclrtCreateStream(&stream) == ACL_SUCCESS, "stream");
        if (argc > 1) {
            aclrtContext context = nullptr;
            aclrtStream second = nullptr;
            Check(aclrtGetCurrentContext(&context) == ACL_SUCCESS, "current context");
            Check(aclrtCreateStream(&second) == ACL_SUCCESS, "second stream");
            std::exception_ptr failures[2];
            const auto worker = [&](unsigned index, aclrtStream ownStream) {
                try {
                    Check(aclrtSetCurrentContext(context) == ACL_SUCCESS, "worker context");
                    Cases(ownStream);
                } catch (const std::exception&) {
                    failures[index] = std::current_exception();
                }
            };
            std::thread firstWorker(worker, 0, stream);
            std::thread secondWorker(worker, 1, second);
            firstWorker.join();
            secondWorker.join();
            Check(aclrtDestroyStream(second) == ACL_SUCCESS, "second stream cleanup");
            for (const auto& failure : failures)
                if (failure)
                    std::rethrow_exception(failure);
        } else
            Cases(stream);
        Check(aclrtSynchronizeStream(stream) == ACL_SUCCESS, "caller stream remains valid");
        Check(aclrtDestroyStream(stream) == ACL_SUCCESS, "destroy stream");
        Check(aclrtResetDevice(0) == ACL_SUCCESS, "reset device");
        Check(aclFinalize() == ACL_SUCCESS, "finalize");
#endif
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
