/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "sm2_npu_internal.h"
#include "../../src/algorithms/signature/sm2/tests/host/test_helpers.h"
#include "../../src/algorithms/signature/sm2/tests/vectors/verify_vectors.h"
#include "acl/acl.h"
#include "fixture_helpers.h"
#include <algorithm>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>
namespace s = cann_crypto::sm2;
void Require(bool ok, const char* label)
{
    if (!ok)
        throw std::runtime_error(label);
}
void Check(aclError code, const char* label)
{
    if (code != ACL_SUCCESS) {
        std::cerr << label << " code=" << code << '\n';
        throw std::runtime_error(label);
    }
}
s::DigestInput Vector(const VerifyVector& v)
{
    s::DigestInput item;
    item.digest = sm2_test::Hex(v.e);
    item.publicKey = sm2_test::Pack(sm2_test::Public(v).x, sm2_test::Public(v).y);
    item.signature = sm2_test::Pack(sm2_test::Signature(v).r, sm2_test::Signature(v).s);
    return item;
}
namespace {
void AppendDigestBoundaryRows(std::vector<s::DigestInput>& input)
{
    auto item = input[0];
    const auto order = cann_crypto::math::uint256::ToBigEndian(s::GROUP_ORDER);
    std::copy(order.begin(), order.end(), item.signature.begin());
    input.push_back(item);
    item = input[0];
    item.signature.fill(0);
    item.signature[31] = 1;
    auto negOne = s::GROUP_ORDER;
    --negOne[0];
    const auto bytes = cann_crypto::math::uint256::ToBigEndian(negOne);
    std::copy(bytes.begin(), bytes.end(), item.signature.begin() + 32);
    input.push_back(item);
    // [n-1]G + [1]G = infinity although t != 0.
    item = Vector(VERIFY_VECTORS[1]);
    item.signature.fill(0);
    item.signature[31] = 2;
    std::copy(bytes.begin(), bytes.end(), item.signature.begin() + 32);
    input.push_back(item);
    item = input[0];
    std::copy(order.begin(), order.end(), item.signature.begin() + 32);
    input.push_back(item);
    item = input[0];
    std::fill(item.signature.begin(), item.signature.begin() + 32, 0);
    input.push_back(item);
    item = input[0];
    std::fill(item.signature.begin() + 32, item.signature.end(), 0);
    input.push_back(item);
    item = input[0];
    const auto prime = cann_crypto::math::uint256::ToBigEndian(s::FIELD_PRIME);
    std::copy(prime.begin(), prime.end(), item.publicKey.begin());
    input.push_back(item);
}

std::vector<s::DigestInput> MakeDigestInputs()
{
    std::vector<s::DigestInput> input;
    for (const auto& vector : VERIFY_VECTORS)
        input.push_back(Vector(vector));
    auto item = input[0];
    item.signature.fill(0);
    input.push_back(item);
    item = input[0];
    item.signature[0] ^= 0x80;
    input.push_back(item);
    item = input[0];
    item.digest[0] ^= 1;
    input.push_back(item);
    item = input[0];
    item.publicKey.fill(0);
    input.push_back(item);
    item = input[0];
    item.publicKey[1] ^= 1;
    input.push_back(item);
    AppendDigestBoundaryRows(input);
    return input;
}

void CheckDigestBatch(const std::vector<s::DigestInput>& input, size_t count, void* stream)
{
    std::vector<s::VerificationOutput> output(count);
    const auto result = s::VerifyDigestBatchNpu(input.data(), count, output.data(), stream);
    if (result.error != s::NpuError::Success)
        std::cerr << "digest runtime=" << result.runtimeCode << '\n';
    Require(result.error == s::NpuError::Success, "digest launch");
    for (size_t i = 0; i < count; ++i) {
        const auto expected = s::VerifyDigest(input[i].digest, input[i].publicKey, input[i].signature);
        if (output[i].status != expected)
            std::cerr << "digest mismatch row=" << i << " actual=" << uint32_t(output[i].status)
                      << " expected=" << uint32_t(expected) << '\n';
        Require(output[i].status == expected, "digest status");
        Require(output[i].digest == input[i].digest && output[i].za == s::Digest{}, "digest output bytes");
    }
    std::cout << "NPU_DIGEST PASS count=" << count << std::endl;
}

void DigestTests(void* stream)
{
    const auto input = MakeDigestInputs();
    // Exercise undersized, exact-block, multi-block and tail batches.
    for (size_t count : {size_t(1), size_t(7), size_t(8), size_t(9), input.size()})
        CheckDigestBatch(input, count, stream);
}

// MessageInput borrows these buffers; the fixture outlives the batch.
struct MessageFixture {
    std::string standard = "message digest";
    std::vector<std::vector<uint8_t>> ids, messages;
};

MessageFixture MakeMessageFixture()
{
    MessageFixture fixture;
    // Includes ZA and e block/padding boundaries, binary IDs and ID maximum.
    for (size_t length :
         {size_t(0), size_t(1), size_t(23), size_t(24), size_t(25), size_t(31), size_t(32), size_t(33), size_t(55),
          size_t(56), size_t(63), size_t(64), size_t(65), size_t(127), size_t(128), size_t(129), size_t(4096)}) {
        std::vector<uint8_t> bytes(length);
        for (size_t i = 0; i < length; ++i)
            bytes[i] = uint8_t(i * 13 + length);
        fixture.messages.push_back(bytes);
        fixture.ids.emplace_back(s::DEFAULT_ID.begin(), s::DEFAULT_ID.end());
    }
    for (size_t length :
         {size_t(0), size_t(1), size_t(17), size_t(31), size_t(255), size_t(1024), size_t(8190), size_t(8191)}) {
        fixture.ids.emplace_back(length);
        for (size_t i = 0; i < length; ++i)
            fixture.ids.back()[i] = uint8_t(i * 7);
        fixture.messages.emplace_back(fixture.standard.begin(), fixture.standard.end());
    }
    return fixture;
}

void AppendMessageBoundaryRows(std::vector<s::MessageInput>& input, const s::MessageInput& standard)
{
    auto bad = standard;
    bad.id = nullptr;
    bad.idLength = 1;
    input.push_back(bad);
    bad = standard;
    bad.idLength = 8192;
    input.push_back(bad);
    bad = standard;
    bad.message = nullptr;
    bad.messageLength = 1;
    input.push_back(bad);
    bad = standard;
    bad.publicKey.fill(0);
    input.push_back(bad);
    bad = standard;
    bad.id = nullptr;
    bad.idLength = 0;
    input.push_back(bad);
    bad = standard;
    bad.messageLength = uint64_t(UINT32_MAX) + 1;
    input.push_back(bad);
}

std::vector<s::MessageInput> MakeMessageInputs(const MessageFixture& fixture, const s::DigestInput& kat)
{
    s::MessageInput standard;
    standard.message = fixture.standard.data();
    standard.messageLength = fixture.standard.size();
    standard.publicKey = kat.publicKey;
    standard.signature = kat.signature;
    std::vector<s::MessageInput> input{standard};
    for (size_t i = 0; i < fixture.ids.size(); ++i) {
        auto record = standard;
        record.id = fixture.ids[i].data();
        record.idLength = fixture.ids[i].size();
        record.message = fixture.messages[i].data();
        record.messageLength = fixture.messages[i].size();
        input.push_back(record);
    }
    AppendMessageBoundaryRows(input, standard);
    return input;
}

bool CheckMessageResult(size_t row, const s::MessageInput& record, const s::VerificationOutput& output)
{
    const auto expected = record.messageLength > UINT32_MAX ? s::VerifyStatus::InputTooLong :
                                                              s::VerifyMessage(
                                                                  record.message, record.messageLength, record.id,
                                                                  record.idLength, record.publicKey, record.signature);
    if (output.status != expected)
        std::cerr << "message mismatch row=" << row << " actual=" << uint32_t(output.status)
                  << " expected=" << uint32_t(expected) << '\n';
    Require(output.status == expected, "message status");
    s::Digest za{}, digest{};
    const bool hashed = expected == s::VerifyStatus::Verified || expected == s::VerifyStatus::InvalidSignature;
    if (hashed) {
        const auto key = s::DecodePublicKey(record.publicKey);
        Require(s::ComputeZA(key, record.id, record.idLength, za) == s::MessageStatus::Success, "reference ZA");
        Require(
            s::ComputeMessageDigest(key, record.id, record.idLength, record.message, record.messageLength, digest) ==
                s::MessageStatus::Success,
            "reference e");
    }
    Require(output.za == za && output.digest == digest, "message ZA/e bytes");
    return hashed;
}

void MessageTests(void* stream)
{
    const auto kat = Vector(VERIFY_VECTORS[0]);
    const auto fixture = MakeMessageFixture();
    const auto input = MakeMessageInputs(fixture, kat);
    std::vector<s::VerificationOutput> output(input.size());
    const auto result = s::VerifyMessageBatchNpu(input.data(), input.size(), output.data(), stream);
    if (result.error != s::NpuError::Success)
        std::cerr << "message runtime=" << result.runtimeCode << '\n';
    Require(result.error == s::NpuError::Success, "message launch");
    size_t hashCases = 0;
    for (size_t i = 0; i < input.size(); ++i)
        hashCases += CheckMessageResult(i, input[i], output[i]);
    Require(output[0].status == s::VerifyStatus::Verified, "standard message KAT");
    std::cout << "NPU_MESSAGE PASS count=" << input.size() << " hash_cases=" << hashCases << std::endl;
}
} // namespace
void FixtureTests(void* stream)
{
    const auto fixtures = npu_test::LoadFixtures();
    std::vector<s::MessageInput> input;
    for (const auto& f : fixtures) {
        s::MessageInput item;
        item.message = f.message.data();
        item.messageLength = f.message.size();
        item.id = f.id.data();
        item.idLength = f.id.size();
        item.publicKey = f.key;
        item.signature = f.signature;
        input.push_back(item);
    }
    std::vector<s::VerificationOutput> output(input.size());
    const auto result = s::VerifyMessageBatchNpu(input.data(), input.size(), output.data(), stream);
    if (result.error != s::NpuError::Success)
        std::cerr << "fixture runtime=" << result.runtimeCode << '\n';
    Require(result.error == s::NpuError::Success, "fixture launch");
    size_t valid = 0;
    for (size_t i = 0; i < fixtures.size(); ++i) {
        const auto& f = fixtures[i];
        Require(
            output[i].status == (f.valid ? s::VerifyStatus::Verified : s::VerifyStatus::InvalidSignature),
            "OpenSSL fixture status");
        Require(output[i].za == f.za && output[i].digest == f.digest, "OpenSSL fixture ZA/e");
        valid += f.valid;
    }
    std::cout << "NPU_OPENSSL_FIXTURES PASS records=" << fixtures.size() << " valid=" << valid
              << " invalid=" << (fixtures.size() - valid) << std::endl;
}
void ArgumentTests(void* stream)
{
    Require(s::VerifyDigestBatchNpu(nullptr, 0, nullptr, nullptr).error == s::NpuError::Success, "empty digest");
    Require(s::VerifyMessageBatchNpu(nullptr, 0, nullptr, nullptr).error == s::NpuError::Success, "empty message");
    auto input = Vector(VERIFY_VECTORS[0]);
    s::VerificationOutput out;
    out.status = s::VerifyStatus::IdTooLong;
    out.za.fill(0xa5);
    out.digest.fill(0x5a);
    const auto old = out;
    Require(s::VerifyDigestBatchNpu(nullptr, 1, &out, stream).error == s::NpuError::InvalidArgument, "null input");
    Require(s::VerifyDigestBatchNpu(&input, 1, nullptr, stream).error == s::NpuError::InvalidArgument, "null output");
    Require(s::VerifyDigestBatchNpu(&input, 1, &out, nullptr).error == s::NpuError::InvalidArgument, "null stream");
    Require(
        s::VerifyDigestBatchNpu(&input, size_t(UINT32_MAX) / 192 + 1, &out, stream).error == s::NpuError::InputTooLong,
        "batch overflow");
    Require(
        out.status == old.status && out.za == old.za && out.digest == old.digest, "argument error preserves output");
    std::cout << "NPU_ARGUMENT PASS" << std::endl;
}
int main()
{
    bool init = false, device = false, ok = false;
    aclrtStream stream = nullptr;
    try {
        Check(aclInit(nullptr), "aclInit");
        init = true;
        Check(aclrtSetDevice(0), "aclrtSetDevice");
        device = true;
        Check(aclrtCreateStream(&stream), "aclrtCreateStream");
        ArgumentTests(stream);
        DigestTests(stream);
        MessageTests(stream);
        FixtureTests(stream);
        ok = true;
    } catch (const std::exception& error) {
        std::cerr << "NPU FAILED: " << error.what() << std::endl;
    }
    auto cleanup = [&](aclError code) {
        if (code != ACL_SUCCESS) {
            ok = false;
            std::cerr << "cleanup code=" << code << '\n';
        }
    };
    if (stream)
        cleanup(aclrtDestroyStream(stream));
    if (device)
        cleanup(aclrtResetDevice(0));
    if (init)
        cleanup(aclFinalize());
    std::cout << (ok ? "NPU_BASELINE PASS" : "NPU_BASELINE FAIL") << std::endl;
    return ok ? 0 : 1;
}
