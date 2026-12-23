/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <stdexcept>
#include <securec.h>
#include "cann_crypto/sm2.h"
#include "sm2_openssl_oracle.h"
#include <array>
#include <cstring>
#include <iostream>
#include "batch_test_buffers.h"
using namespace private_oracle;
// Rich test fixture keeps independent expectations for BOTH union modes.
// Only compact CannCryptoSm2SignInput rows below are ever transferred.
struct SignCase {
    uint8_t privateKey[32]{}, digest[32]{};
    uint32_t idOffset = 0, idLength = 0, dataOffset = 0, dataLength = 0;
    uint32_t reserved[4]{};
};
namespace {
constexpr size_t SIGN_COUNT = 35, SIGN_STRIDE = 64;
struct SignFixture {
    std::vector<SignCase> packets{SIGN_COUNT};
    std::vector<Bytes> ids{SIGN_COUNT}, messages{SIGN_COUNT};
    std::vector<Key> keys;
    Bytes blob;
};

B32 ScalarBelowOrder(const BIGNUM* order, unsigned distance)
{
    auto value = Number();
    BN_copy(value.get(), order);
    BN_sub_word(value.get(), distance);
    return Encode(value.get());
}

void SetMalformedSignRows(SignFixture& fixture, const B32& n, const BIGNUM* order)
{
    auto& packets = fixture.packets;
    std::fill_n(packets[1].privateKey, 32, 0);
    std::fill_n(packets[2].privateKey, 32, 0xff);
    packets[4].idLength = 8192;
    packets[5].dataOffset = fixture.blob.size();
    packets[5].dataLength = 1;
    packets[13].reserved[0] = 1;
    std::fill_n(packets[13].digest + 16, 16, 0xFF); // DIGEST bytes are not reserved metadata.
    std::copy(n.begin(), n.end(), packets[14].privateKey);
    const auto forbidden = ScalarBelowOrder(order, 1);
    std::copy(forbidden.begin(), forbidden.end(), packets[15].privateKey);
}

SignFixture MakeSignFixture()
{
    SignFixture fixture;
    Group group(EC_GROUP_new_by_curve_name(NID_sm2), EC_GROUP_free);
    BnCtx context(BN_CTX_new(), BN_CTX_free);
    auto order = Number();
    Check(EC_GROUP_get_order(group.get(), order.get(), context.get()) == 1, "order");
    const auto n = Encode(order.get());
    for (size_t i = 0; i < SIGN_COUNT; ++i) {
        const auto d = i == 12 ? ScalarBelowOrder(order.get(), 2) : Scalar(1 + i % 7);
        auto& packet = fixture.packets[i];
        auto& id = fixture.ids[i];
        auto& message = fixture.messages[i];
        std::copy(d.begin(), d.end(), packet.privateKey);
        fixture.keys.push_back(Import(d, Public(d)));
        id = Bytes(i == 8 ? 8191 : (i == 6 ? 0 : 16), uint8_t(i));
        if (i == 7)
            id = Bytes{'1', '2', '3', '4', '5', '6', '7', '8', '1', '2', '3', '4', '5', '6', '7', '8'};
        message = Bytes(i == 9 ? 0 : (i % 3 ? 17 : 65), uint8_t(i));
        packet.idOffset = fixture.blob.size();
        packet.idLength = id.size();
        fixture.blob.insert(fixture.blob.end(), id.begin(), id.end());
        packet.dataOffset = fixture.blob.size();
        packet.dataLength = message.size();
        fixture.blob.insert(fixture.blob.end(), message.begin(), message.end());
        auto e = Hash(message);
        if (i == 10)
            e.fill(0xff);
        if (i == 11)
            e = n;
        std::copy(e.begin(), e.end(), packet.digest);
    }
    SetMalformedSignRows(fixture, n, order.get());
    return fixture;
}

std::vector<CannCryptoSm2SignInput> MakeSignPackets(const SignFixture& fixture, uint32_t mode)
{
    std::vector<CannCryptoSm2SignInput> input(SIGN_COUNT);
    for (size_t i = 0; i < SIGN_COUNT; ++i) {
        const auto& packet = fixture.packets[i];
        std::copy_n(packet.privateKey, 32, input[i].privateKey);
        if (mode == CANN_CRYPTO_SM2_DIGEST) {
            std::copy_n(packet.digest, 32, input[i].input.digest);
        } else {
            auto& message = input[i].input.message;
            message.id = {packet.idOffset, packet.idLength};
            message.message = {packet.dataOffset, packet.dataLength};
            std::copy_n(packet.reserved, 4, message.reserved);
        }
    }
    return input;
}

struct SignDeviceBatch {
    DeviceBuffer records, bytes, output, results;
    CannCryptoSm2Blob source;
    CannCryptoSm2Output payload;
    CannCryptoSm2Results answer;

    explicit SignDeviceBatch(const Bytes& blob)
        : records(SIGN_COUNT * sizeof(CannCryptoSm2SignInput)),
          bytes(blob.size()),
          output(SIGN_COUNT * SIGN_STRIDE + 64),
          results(SIGN_COUNT * sizeof(CannCryptoSm2Result) + 64),
          source{static_cast<uint8_t*>(bytes.p), blob.size()},
          payload{static_cast<uint8_t*>(output.p) + 32, SIGN_COUNT * SIGN_STRIDE, SIGN_STRIDE},
          answer{reinterpret_cast<CannCryptoSm2Result*>(static_cast<uint8_t*>(results.p) + 32), SIGN_COUNT}
    {
        bytes.Put(blob.data(), blob.size());
    }

    void Upload(const SignFixture& fixture, uint32_t mode)
    {
        const auto input = MakeSignPackets(fixture, mode);
        records.Put(input.data(), input.size() * sizeof(input[0]));
    }

    int32_t Call(uint32_t mode, void* stream) const
    {
        return CannCryptoSm2SignBatchDevice(
            static_cast<CannCryptoSm2SignInput*>(records.p), SIGN_COUNT, mode,
            mode == CANN_CRYPTO_SM2_MESSAGE ? &source : nullptr, &payload, &answer, stream);
    }
};

uint32_t ExpectedSignStatus(size_t row, uint32_t mode)
{
    if (row == 1 || row == 2 || row == 14 || row == 15)
        return CANN_CRYPTO_SM2_STATUS_INVALID_KEY;
    if (mode == CANN_CRYPTO_SM2_DIGEST)
        return CANN_CRYPTO_SM2_STATUS_OK;
    if (row == 5 || row == 13)
        return CANN_CRYPTO_SM2_STATUS_INVALID_INPUT;
    if (row == 4)
        return CANN_CRYPTO_SM2_STATUS_ID_TOO_LONG;
    return CANN_CRYPTO_SM2_STATUS_OK;
}

bool OpenSslVerifies(const SignFixture& fixture, size_t row, uint32_t mode, const uint8_t* slot)
{
    B64 signature{};
    std::copy_n(slot, signature.size(), signature.begin());
    auto* key = fixture.keys[row].get();
    if (mode == CANN_CRYPTO_SM2_MESSAGE)
        return VerifyMessage(key, fixture.ids[row], fixture.messages[row], signature);
    B32 digest{};
    std::copy_n(fixture.packets[row].digest, digest.size(), digest.begin());
    return VerifyDigest(key, digest, signature);
}

void CheckSignResults(const SignFixture& fixture, uint32_t mode, const Bytes& raw, const Bytes& statuses)
{
    for (size_t i = 0; i < SIGN_COUNT; ++i) {
        CannCryptoSm2Result status{};
        if (memcpy_s(&status, sizeof(status), statuses.data() + 32 + i * sizeof(status), sizeof(status)) != EOK)
            throw std::runtime_error("result copy");
        const uint32_t expected = ExpectedSignStatus(i, mode);
        Check(status.status == expected, "mixed signing status");
        for (auto value : status.reserved)
            Check(value == 0, "sign result reserved");
        const auto* slot = raw.data() + 32 + i * SIGN_STRIDE;
        if (expected != CANN_CRYPTO_SM2_STATUS_OK) {
            Check(
                status.length == 0 && std::all_of(slot, slot + SIGN_STRIDE, [](uint8_t b) { return b == 0xa5; }),
                "failed signing preserves slot");
        } else {
            Check(
                status.length == 64 && OpenSslVerifies(fixture, i, mode, slot),
                "independent OpenSSL sign verification");
        }
    }
    for (size_t j = 0; j < 32; ++j)
        Check(
            raw[j] == 0xa5 && raw[raw.size() - 1 - j] == 0xa5 && statuses[j] == 0xa5 &&
                statuses[statuses.size() - 1 - j] == 0xa5,
            "sign guards");
}

void CheckSignMode(SignDeviceBatch& batch, const SignFixture& fixture, uint32_t mode, void* stream)
{
    batch.Upload(fixture, mode);
#if defined(SM2_BATCH_MODEL)
    FailFirstCopyPreserves([&] { return batch.Call(mode, stream); }, batch.output, batch.results);
#endif
    Bytes raw(batch.output.size, 0xa5), statuses(batch.results.size, 0xa5);
    batch.output.Put(raw.data(), raw.size());
    batch.results.Put(statuses.data(), statuses.size());
    Check(batch.Call(mode, stream) == 0, "device batch sign");
    batch.output.Get(raw.data(), raw.size());
    batch.results.Get(statuses.data(), statuses.size());
    CheckSignResults(fixture, mode, raw, statuses);
}

void CheckShortSignSlots(SignDeviceBatch& batch, const SignFixture& fixture, void* stream)
{
    // Uniform device slots replace the deleted host per-row capacity policy.
    batch.payload.stride = 32;
    batch.Upload(fixture, CANN_CRYPTO_SM2_DIGEST);
    Bytes raw(batch.output.size, 0xa5);
    batch.output.Put(raw.data(), raw.size());
    Check(batch.Call(CANN_CRYPTO_SM2_DIGEST, stream) == 0, "short device slots");
    std::vector<CannCryptoSm2Result> codes(SIGN_COUNT);
    const auto bytes = codes.size() * sizeof(codes[0]);
    Check(
        aclrtMemcpy(codes.data(), bytes, batch.answer.data, bytes, ACL_MEMCPY_DEVICE_TO_HOST) == 0,
        "read short-slot status");
    for (const auto& code : codes)
        Check(
            code.status == CANN_CRYPTO_SM2_STATUS_BUFFER_TOO_SMALL && code.length == 0,
            "short slots reject before key read");
    batch.output.Get(raw.data(), raw.size());
    Check(std::all_of(raw.begin(), raw.end(), [](uint8_t b) { return b == 0xa5; }), "short slots preserve output");
}
} // namespace

void Signing(void* stream)
{
    const auto fixture = MakeSignFixture();
    SignDeviceBatch batch(fixture.blob);
    for (uint32_t mode : {CANN_CRYPTO_SM2_DIGEST, CANN_CRYPTO_SM2_MESSAGE})
        CheckSignMode(batch, fixture, mode, stream);
    CheckShortSignSlots(batch, fixture, stream);
    std::cout << "SM2_SIGN_DEVICE 35 rows/mode, boundaries, mixed errors, short slots and guards PASS\n";
}
int main(int argc, char** argv)
{
    try {
        const bool concurrent = argc == 2 && std::strcmp(argv[1], "--concurrent") == 0;
        Check(argc == 1 || concurrent, "test arguments");
#if defined(SM2_BATCH_MODEL)
        if (concurrent)
            TwoStreams(Signing);
        else
            Signing(reinterpret_cast<void*>(uintptr_t(1)));
#else
        Check(aclInit(nullptr) == 0 && aclrtSetDevice(0) == 0, "ACL initialize");
        aclrtStream stream = nullptr;
        if (concurrent)
            TwoStreams(Signing);
        else {
            Check(aclrtCreateStream(&stream) == 0, "stream create");
            Signing(stream);
            Check(aclrtDestroyStream(stream) == 0, "stream cleanup");
        }
        Check(aclrtResetDevice(0) == 0 && aclFinalize() == 0, "caller resource lifetime");
#endif
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
