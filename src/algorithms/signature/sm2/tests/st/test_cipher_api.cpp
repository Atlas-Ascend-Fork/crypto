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
#include <openssl/asn1.h>
#include <iostream>
#include <cstring>
#include "batch_test_buffers.h"
using namespace private_oracle;
Bytes ToDer(const Bytes& raw)
{
    Check(raw.size() >= 98 && raw[0] == 4, "raw cipher");
    auto* sequence = sk_ASN1_TYPE_new_null();
    Check(sequence, "ASN1 sequence");
    for (unsigned offset : {1U, 33U}) {
        auto integer = Decode(raw.data() + offset);
        auto* item = ASN1_TYPE_new();
        Check(item, "ASN1 integer");
        ASN1_TYPE_set(item, V_ASN1_INTEGER, BN_to_ASN1_INTEGER(integer.get(), nullptr));
        Check(sk_ASN1_TYPE_push(sequence, item) > 0, "ASN1 push");
    }
    for (unsigned field = 0; field < 2; ++field) {
        auto* value = ASN1_OCTET_STRING_new();
        Check(
            value && ASN1_OCTET_STRING_set(value, raw.data() + (field ? 97 : 65), field ? raw.size() - 97 : 32) == 1,
            "ASN1 octets");
        auto* item = ASN1_TYPE_new();
        Check(item, "ASN1 item");
        ASN1_TYPE_set(item, V_ASN1_OCTET_STRING, value);
        Check(sk_ASN1_TYPE_push(sequence, item) > 0, "ASN1 push");
    }
    const int size = i2d_ASN1_SEQUENCE_ANY(sequence, nullptr);
    Check(size > 0, "ASN1 length");
    Bytes der(size);
    auto* p = der.data();
    Check(i2d_ASN1_SEQUENCE_ANY(sequence, &p) == size, "ASN1 encode");
    sk_ASN1_TYPE_pop_free(sequence, ASN1_TYPE_free);
    return der;
}
Bytes FromDer(const Bytes& der)
{
    const auto* p = der.data();
    auto* sequence = d2i_ASN1_SEQUENCE_ANY(nullptr, &p, der.size());
    Check(sequence && p == der.data() + der.size() && sk_ASN1_TYPE_num(sequence) == 4, "ASN1 decode");
    Bytes raw{4};
    for (unsigned i = 0; i < 2; ++i) {
        auto* item = sk_ASN1_TYPE_value(sequence, i);
        Check(item->type == V_ASN1_INTEGER, "ASN1 coordinate");
        Bn value(ASN1_INTEGER_to_BN(item->value.integer, nullptr), BN_clear_free);
        Check(value && !BN_is_negative(value.get()), "ASN1 nonnegative coordinate");
        const auto bytes = Encode(value.get());
        Append(raw, bytes.data(), 32);
    }
    for (unsigned i = 2; i < 4; ++i) {
        auto* item = sk_ASN1_TYPE_value(sequence, i);
        Check(item->type == V_ASN1_OCTET_STRING, "ASN1 ciphertext");
        const auto length = ASN1_STRING_length(item->value.octet_string);
        Check(length >= 0 && (i != 2 || length == 32), "ASN1 octet size");
        Append(raw, ASN1_STRING_get0_data(item->value.octet_string), length);
    }
    sk_ASN1_TYPE_pop_free(sequence, ASN1_TYPE_free);
    return raw;
}

namespace {
constexpr size_t CIPHER_COUNT = 24;
struct CipherFixture {
    std::vector<B64> publicKeys{CIPHER_COUNT};
    std::vector<Bytes> messages{CIPHER_COUNT};
    std::vector<Key> keys;
    std::vector<B32> scalars;
    B32 prime, order;
};

CipherFixture MakeCipherFixture()
{
    CipherFixture fixture;
    const size_t lengths[] = {1, 15, 16, 31, 32, 33, 55, 56, 63, 64, 65, 255, 256, 257, 1024};
    Group group(EC_GROUP_new_by_curve_name(NID_sm2), EC_GROUP_free);
    BnCtx context(BN_CTX_new(), BN_CTX_free);
    auto order = Number(), prime = Number();
    Check(
        EC_GROUP_get_order(group.get(), order.get(), context.get()) &&
            EC_GROUP_get_curve(group.get(), prime.get(), nullptr, nullptr, context.get()),
        "curve parameters");
    for (size_t i = 0; i < CIPHER_COUNT; ++i) {
        auto scalar = Scalar(1 + i % 7);
        if (i == CIPHER_COUNT - 1) {
            auto last = Number();
            BN_copy(last.get(), order.get());
            BN_sub_word(last.get(), 1);
            scalar = Encode(last.get());
        }
        fixture.scalars.push_back(scalar);
        const auto pub = Public(scalar);
        fixture.keys.push_back(Import(scalar, pub));
        fixture.publicKeys[i] = pub;
        auto& message = fixture.messages[i];
        message = Bytes(lengths[i % 15]);
        for (size_t j = 0; j < message.size(); ++j)
            message[j] = uint8_t(i + 37 * j);
    }
    fixture.prime = Encode(prime.get());
    fixture.order = Encode(order.get());
    fixture.publicKeys[1].fill(0);
    std::copy(fixture.prime.begin(), fixture.prime.end(), fixture.publicKeys[2].begin());
    fixture.publicKeys[6][63] ^= 1;
    return fixture;
}

template <class Record>
struct CipherPackets {
    std::vector<Record> rows{CIPHER_COUNT};
    Bytes blob;
    uint64_t stride = 0;
};

CipherPackets<CannCryptoSm2EncryptInput> MakeEncryptPackets(const CipherFixture& fixture)
{
    CipherPackets<CannCryptoSm2EncryptInput> packets;
    for (size_t i = 0; i < CIPHER_COUNT; ++i) {
        auto& record = packets.rows[i];
        const auto& message = fixture.messages[i];
        const auto& publicKey = fixture.publicKeys[i];
        std::copy(publicKey.begin(), publicKey.end(), record.publicKey);
        record.plaintext.offset = packets.blob.size();
        record.plaintext.length = i == 4 ? 0 : message.size();
        packets.blob.insert(packets.blob.end(), message.begin(), message.end());
        packets.stride = std::max(packets.stride, (message.size() + 97 + 31) & ~uint64_t(31));
    }
    packets.rows[5].plaintext.offset = packets.blob.size();
    packets.rows[5].plaintext.length = 1;
    packets.rows[7].reserved[0] = 1;
    packets.rows[8].plaintext.length = UINT32_MAX;
    return packets;
}

Bytes MakeValidCiphertext(EVP_PKEY* key, const Bytes& plaintext)
{
    // Older OpenSSL versions can produce an all-zero SM2 KDF mask. In raw
    // C1 || C3 || C2 format this leaves the entire C2 equal to the plaintext.
    for (unsigned attempt = 0; attempt < 16; ++attempt) {
        auto raw = FromDer(Crypt(key, plaintext, true));
        Check(raw.size() == 97 + plaintext.size(), "reference ciphertext length");
        if (!std::equal(plaintext.begin(), plaintext.end(), raw.begin() + 97))
            return raw;
    }
    throw std::runtime_error("reference encryption repeatedly produced a zero KDF mask");
}

std::vector<Bytes> MakeCiphertextRows(const CipherFixture& fixture)
{
    std::vector<Bytes> cipher(CIPHER_COUNT);
    for (size_t i = 0; i < CIPHER_COUNT; ++i)
        cipher[i] = MakeValidCiphertext(fixture.keys[i].get(), fixture.messages[i]);
    cipher[4][0] = 2;
    cipher[5][65] ^= 1;
    cipher[6].back() ^= 1;
    std::copy(fixture.prime.begin(), fixture.prime.end(), cipher[7].begin() + 1);
    cipher[10][64] ^= 1;
    return cipher;
}

CipherPackets<CannCryptoSm2DecryptInput> MakeDecryptPackets(const CipherFixture& fixture)
{
    const auto cipher = MakeCiphertextRows(fixture);
    CipherPackets<CannCryptoSm2DecryptInput> packets;
    for (size_t i = 0; i < CIPHER_COUNT; ++i) {
        auto& record = packets.rows[i];
        const auto& scalar = fixture.scalars[i];
        std::copy(scalar.begin(), scalar.end(), record.privateKey);
        record.ciphertext.offset = packets.blob.size();
        record.ciphertext.length = i == 8 ? 97 : cipher[i].size();
        packets.blob.insert(packets.blob.end(), cipher[i].begin(), cipher[i].begin() + record.ciphertext.length);
        packets.stride = std::max(packets.stride, (fixture.messages[i].size() + 31) & ~uint64_t(31));
    }
    std::fill_n(packets.rows[1].privateKey, 32, 0);
    std::copy(fixture.order.begin(), fixture.order.end(), packets.rows[2].privateKey);
    const auto wrong = Scalar(2);
    std::copy(wrong.begin(), wrong.end(), packets.rows[11].privateKey);
    packets.rows[9].ciphertext.offset = packets.blob.size();
    packets.rows[9].ciphertext.length = 1;
    packets.rows[12].ciphertext.length = UINT32_MAX;
    return packets;
}

struct CipherDeviceBatch {
    DeviceBuffer records, bytes, output, status;
    CannCryptoSm2Blob source;
    CannCryptoSm2Output payload;
    CannCryptoSm2Results answer;
    Bytes guarded, statuses;

    template <class Record>
    explicit CipherDeviceBatch(const CipherPackets<Record>& packets)
        : records(CIPHER_COUNT * sizeof(Record)),
          bytes(packets.blob.size()),
          output(CIPHER_COUNT * packets.stride + 64),
          status(CIPHER_COUNT * sizeof(CannCryptoSm2Result) + 64),
          source{static_cast<uint8_t*>(bytes.p), packets.blob.size()},
          payload{static_cast<uint8_t*>(output.p) + 32, CIPHER_COUNT * packets.stride, packets.stride},
          answer{reinterpret_cast<CannCryptoSm2Result*>(static_cast<uint8_t*>(status.p) + 32), CIPHER_COUNT},
          guarded(output.size, 0xA5),
          statuses(status.size, 0xA5)
    {
        records.Put(packets.rows.data(), CIPHER_COUNT * sizeof(Record));
        bytes.Put(packets.blob.data(), packets.blob.size());
        output.Put(guarded.data(), guarded.size());
        status.Put(statuses.data(), statuses.size());
    }

    void ReadResults()
    {
        output.Get(guarded.data(), guarded.size());
        status.Get(statuses.data(), statuses.size());
    }

    CannCryptoSm2Result Result(size_t row) const
    {
        CannCryptoSm2Result result{};
        if (memcpy_s(&result, sizeof(result), statuses.data() + 32 + row * sizeof(result), sizeof(result)) != EOK)
            throw std::runtime_error("result copy");
        return result;
    }

    const uint8_t* Slot(size_t row) const { return guarded.data() + 32 + row * payload.stride; }

    void CheckGuards(const char* label) const
    {
        for (size_t j = 0; j < 32; ++j)
            Check(
                guarded[j] == 0xA5 && guarded[guarded.size() - 1 - j] == 0xA5 && statuses[j] == 0xA5 &&
                    statuses[statuses.size() - 1 - j] == 0xA5,
                label);
    }

    void ResetOutput()
    {
        std::fill(guarded.begin(), guarded.end(), 0xA5);
        output.Put(guarded.data(), guarded.size());
    }

    void CheckUntouchedOutput(const char* label)
    {
        output.Get(guarded.data(), guarded.size());
        Check(std::all_of(guarded.begin(), guarded.end(), [](uint8_t b) { return b == 0xA5; }), label);
    }
};

bool InvalidEncryptInput(size_t row) { return row == 4 || row == 5 || row == 7 || row == 8; }

uint32_t ExpectedEncryptStatus(size_t row)
{
    if (row == 1 || row == 2 || row == 6)
        return CANN_CRYPTO_SM2_STATUS_INVALID_PUBLIC_KEY;
    return InvalidEncryptInput(row) ? CANN_CRYPTO_SM2_STATUS_INVALID_INPUT : CANN_CRYPTO_SM2_STATUS_OK;
}

void CheckEncryptResults(const CipherDeviceBatch& batch, const CipherFixture& fixture)
{
    const auto stride = batch.payload.stride;
    for (size_t i = 0; i < CIPHER_COUNT; ++i) {
        const auto result = batch.Result(i);
        const uint32_t expected = ExpectedEncryptStatus(i);
        Check(result.status == expected, "direct encryption mixed status");
        for (auto word : result.reserved)
            Check(word == 0, "direct encryption reserved");
        const auto* slot = batch.Slot(i);
        if (expected != CANN_CRYPTO_SM2_STATUS_OK) {
            Check(
                result.length == 0 && std::all_of(slot, slot + stride, [](uint8_t byte) { return byte == 0xA5; }),
                "direct encryption error preserves slot");
        } else {
            Check(result.length == fixture.messages[i].size() + 97, "direct ciphertext length");
            Check(
                Crypt(fixture.keys[i].get(), ToDer(Bytes(slot, slot + result.length)), false) == fixture.messages[i],
                "OpenSSL decrypts direct device ciphertext");
            const auto padded = (result.length + 31) & ~uint32_t(31);
            Check(
                std::all_of(slot + result.length, slot + padded, [](uint8_t byte) { return byte == 0; }) &&
                    std::all_of(slot + padded, slot + stride, [](uint8_t byte) { return byte == 0xA5; }),
                "direct ciphertext padding stays inside slot");
        }
    }
    batch.CheckGuards("direct encryption buffer guards");
}

int32_t Encrypt(const CipherDeviceBatch& batch, void* stream)
{
    return CannCryptoSm2EncryptBatchDevice(
        static_cast<CannCryptoSm2EncryptInput*>(batch.records.p), CIPHER_COUNT, &batch.source, &batch.payload,
        &batch.answer, stream);
}

void CheckShortEncryptSlots(CipherDeviceBatch& batch, void* stream)
{
    // An undersized DEVICE slot is a row error, before public-key arithmetic.
    batch.payload.stride = 32;
    batch.ResetOutput();
    Check(Encrypt(batch, stream) == 0, "short encryption slots");
    batch.status.Get(batch.statuses.data(), batch.statuses.size());
    for (size_t i = 0; i < CIPHER_COUNT; ++i) {
        const auto result = batch.Result(i);
        const auto expected =
            InvalidEncryptInput(i) ? CANN_CRYPTO_SM2_STATUS_INVALID_INPUT : CANN_CRYPTO_SM2_STATUS_BUFFER_TOO_SMALL;
        Check(result.status == expected && result.length == 0, "short encryption slot status");
    }
    batch.CheckUntouchedOutput("short encryption slots preserve output");
}

void DirectEncryption(void* stream, const CipherFixture& fixture)
{
    CipherDeviceBatch batch(MakeEncryptPackets(fixture));
#if defined(SM2_BATCH_MODEL)
    FailFirstCopyPreserves([&] { return Encrypt(batch, stream); }, batch.output, batch.status);
#endif
    Check(Encrypt(batch, stream) == 0, "direct device encryption");
    batch.ReadResults();
    CheckEncryptResults(batch, fixture);
    CheckShortEncryptSlots(batch, stream);
    std::cout << "BATCH_ENCRYPT_DEVICE rows=" << CIPHER_COUNT << " OpenSSL interop, mixed errors and guards PASS\n";
}

uint32_t ExpectedDecryptStatus(size_t row)
{
    switch (row) {
        case 1:
        case 2:
            return CANN_CRYPTO_SM2_STATUS_INVALID_KEY;
        case 4:
        case 7:
        case 8:
        case 9:
        case 10:
        case 12:
            return CANN_CRYPTO_SM2_STATUS_INVALID_INPUT;
        case 5:
        case 6:
        case 11:
            return CANN_CRYPTO_SM2_STATUS_AUTHENTICATION_FAILED;
        default:
            return CANN_CRYPTO_SM2_STATUS_OK;
    }
}

void CheckDecryptResults(const CipherDeviceBatch& batch, const std::vector<Bytes>& messages)
{
    const auto stride = batch.payload.stride;
    for (size_t i = 0; i < CIPHER_COUNT; ++i) {
        const auto result = batch.Result(i);
        const auto expected = ExpectedDecryptStatus(i);
        Check(result.status == expected, "direct mixed status");
        for (auto word : result.reserved)
            Check(word == 0, "result reserved");
        const auto* slot = batch.Slot(i);
        if (expected != CANN_CRYPTO_SM2_STATUS_OK) {
            Check(
                result.length == 0 && std::all_of(slot, slot + stride, [](uint8_t byte) { return byte == 0xA5; }),
                "device authentication failure writes no plaintext");
        } else {
            Check(
                result.length == messages[i].size() && std::equal(messages[i].begin(), messages[i].end(), slot),
                "direct plaintext");
        }
    }
    batch.CheckGuards("device buffer guards");
}

int32_t Decrypt(const CipherDeviceBatch& batch, uint32_t count, size_t first, void* stream)
{
    return CannCryptoSm2DecryptBatchDevice(
        static_cast<CannCryptoSm2DecryptInput*>(batch.records.p) + first, count, &batch.source, &batch.payload,
        &batch.answer, stream);
}

void CheckShortDecryptSlot(CipherDeviceBatch& batch, void* stream)
{
    // Valid long ciphertext, but only one 32-byte plaintext slot.
    batch.payload.stride = batch.payload.size = 32;
    batch.answer.capacity = 1;
    batch.ResetOutput();
    Check(Decrypt(batch, 1, 14, stream) == 0, "short decryption slot");
    CannCryptoSm2Result shortResult{};
    Check(
        aclrtMemcpy(
            &shortResult, sizeof(shortResult), batch.answer.data, sizeof(shortResult), ACL_MEMCPY_DEVICE_TO_HOST) == 0,
        "read decryption capacity result");
    Check(
        shortResult.status == CANN_CRYPTO_SM2_STATUS_BUFFER_TOO_SMALL && shortResult.length == 0,
        "short decryption slot status");
    batch.CheckUntouchedOutput("short decryption slot preserves output");
}

void DirectDecryption(void* stream, const CipherFixture& fixture)
{
    CipherDeviceBatch batch(MakeDecryptPackets(fixture));
#if defined(SM2_BATCH_MODEL)
    FailFirstCopyPreserves([&] { return Decrypt(batch, CIPHER_COUNT, 0, stream); }, batch.output, batch.status);
#endif
    Check(Decrypt(batch, CIPHER_COUNT, 0, stream) == 0, "direct device decryption");
    batch.ReadResults();
    CheckDecryptResults(batch, fixture.messages);
    CheckShortDecryptSlot(batch, stream);
    std::cout << "BATCH_DECRYPT_DEVICE rows=" << CIPHER_COUNT << " authenticated publication and guards PASS\n";
}
} // namespace

void Cipher(void* stream)
{
    const auto fixture = MakeCipherFixture();
    DirectEncryption(stream, fixture);
    DirectDecryption(stream, fixture);
}
int main(int argc, char** argv)
{
    try {
        const bool concurrent = argc == 2 && std::strcmp(argv[1], "--concurrent") == 0;
        Check(argc == 1 || concurrent, "test arguments");
#if defined(SM2_BATCH_MODEL)
        if (concurrent)
            TwoStreams(Cipher);
        else
            Cipher(reinterpret_cast<void*>(uintptr_t(1)));
#else
        Check(aclInit(nullptr) == 0 && aclrtSetDevice(0) == 0, "ACL initialize");
        aclrtStream stream = nullptr;
        if (concurrent)
            TwoStreams(Cipher);
        else {
            Check(aclrtCreateStream(&stream) == 0, "stream create");
            Cipher(stream);
            Check(aclrtDestroyStream(stream) == 0, "stream cleanup");
        }
        Check(aclrtResetDevice(0) == 0 && aclFinalize() == 0, "caller cleanup");
#endif
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
