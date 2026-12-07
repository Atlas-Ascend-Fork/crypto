/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef CANN_CRYPTO_SM2_PRIVATE_CORE_H
#define CANN_CRYPTO_SM2_PRIVATE_CORE_H
#include "sm2_types.h"
#include "sm2_message_hash.h"
#include "../../../math/ec256/op_kernel/sm2_secret_point.h"
#include "../../sm3/op_kernel/sm3_device_internal.h"
#include "../abi_layout.h"
namespace cann_crypto::sm2::private_batch {
namespace q = math::sm2_secret;

constexpr uint32_t RETRY = 0x80000000U;
using Signature = sm2::device::Signature;
SM2_SECRET_FN uint32_t ValidPrivate(const q::Number& d, const q::Modulus& n)
{
    uint32_t borrow;
    const auto limit = q::Difference(q::Value(n), q::One(), borrow);
    return (q::ZeroBit(d) ^ 1U) & q::LessBit(d, limit);
}
using sm2::device::HashInteger;
template <class Reader>
SM2_SECRET_FN q::Number MessageDigest(
    const q::Point& publicKey, const Reader& bytes, uint32_t idOffset, uint32_t idLength, uint32_t messageOffset,
    uint32_t messageLength)
{
    const auto affine = q::Affine(publicKey, q::Prime());
    q::Number za{}, digest{};
    sm2::device::HashMessageAfterKeyValidation<true>(
        affine.x, affine.y, bytes, idOffset, idLength, messageOffset, messageLength, za, digest);
    return digest;
}
SM2_SECRET_FN uint32_t SignAttempt(const q::Number& d, const q::Number& digest, const q::Number& k, Signature& output)
{
    const auto p = q::Prime(), n = q::Order();
    if (!ValidPrivate(d, n))
        return CANN_CRYPTO_SM2_STATUS_INVALID_KEY;
    if (q::ZeroBit(k) || !q::LessBit(k, q::Value(n)))
        return CANN_CRYPTO_SM2_STATUS_CRYPTO_FAILURE;
    const auto point = q::MultiplyPoint(q::Generator(p), k, p);
    const auto x = q::AffineX(point, p);
    const auto md = q::Encode(d, n), mk = q::Encode(k, n);
    const auto mr = q::Add(q::Encode(digest, n), q::Encode(x, n), n);
    const auto ms =
        q::Multiply(q::Inverse(q::Add(md, q::MontOne(n), n), n), q::Subtract(mk, q::Multiply(mr, md, n), n), n);
    output.r = q::Decode(mr, n);
    output.s = q::Decode(ms, n);
    const uint32_t retry = q::ZeroBit(mr) | q::ZeroBit(q::Add(mr, mk, n)) | q::ZeroBit(ms);
    return retry ? RETRY : CANN_CRYPTO_SM2_STATUS_OK;
}
SM2_SECRET_FN bool Slice(uint32_t offset, uint32_t length, uint32_t total)
{
    return offset <= total && length <= total - offset;
}
template <class Records, class Blob, class Nonces, class Writer>
SM2_SECRET_FN uint32_t ProcessSign(
    const Records& records, const Blob& bytes, const Nonces& nonces, Writer& writer, uint32_t row, uint32_t blobBytes,
    uint32_t stride, uint32_t mode, uint32_t& length)
{
    const uint32_t at = row * abi::Sign::RECORD_BYTES;
    length = 0;
    uint32_t idOffset = 0, idLength = 0, messageOffset = 0, messageLength = 0;
    // Only MESSAGE has reserved words/slices. The DIGEST union is all data.
    if (mode) {
        for (uint32_t j = abi::Sign::RESERVED; j < abi::Sign::RECORD_BYTES; ++j)
            if (records.GetValue(at + j))
                return CANN_CRYPTO_SM2_STATUS_INVALID_INPUT;
        idOffset = records.Word(at + abi::Sign::ID_OFFSET);
        idLength = records.Word(at + abi::Sign::ID_LENGTH);
        messageOffset = records.Word(at + abi::Sign::DATA_OFFSET);
        messageLength = records.Word(at + abi::Sign::DATA_LENGTH);
        if (idLength > 8191)
            return CANN_CRYPTO_SM2_STATUS_ID_TOO_LONG;
        if (!Slice(idOffset, idLength, blobBytes) || !Slice(messageOffset, messageLength, blobBytes))
            return CANN_CRYPTO_SM2_STATUS_INVALID_INPUT;
    }
    if (stride < 64)
        return CANN_CRYPTO_SM2_STATUS_BUFFER_TOO_SMALL;
    const auto d = q::Read(records, at + abi::Sign::PRIVATE_KEY);
    const auto n = q::Order();
    if (!ValidPrivate(d, n))
        return CANN_CRYPTO_SM2_STATUS_INVALID_KEY;
    auto digest = q::Read(records, at + abi::Sign::DIGEST);
    if (mode) {
        const auto p = q::Prime();
        const auto generator = q::Generator(p);
        const auto publicPoint = q::MultiplyPoint(generator, d, p);
        digest = MessageDigest(publicPoint, bytes, idOffset, idLength, messageOffset, messageLength);
    }
    Signature signature{};
    const auto status = SignAttempt(d, digest, q::Read(nonces, row * 32), signature);
    if (status == CANN_CRYPTO_SM2_STATUS_OK) {
        alignas(32) uint8_t encoded[64];
        for (uint32_t j = 0; j < 32; ++j) {
            encoded[j] = q::Byte(signature.r, j);
            encoded[j + 32] = q::Byte(signature.s, j);
        }
        writer.Bytes(row * stride, encoded, 64);
        length = 64;
    }
    return status;
}
// SM2 encryption wire format: 04 || C1.x || C1.y || C3 || C2.
// Plaintext must be nonempty; all-zero KDF output is rejected before publication.
template <class Writer>
struct RecordSink {
    Writer& writer;
    uint32_t base, offset = 0, used = 0;
    volatile uint8_t block[32];
    SM2_SECRET_FN ~RecordSink() noexcept { cann_crypto::device::Erase(block); }
    SM2_SECRET_FN void Push(uint8_t byte)
    {
        block[used++] = byte;
        if (used == 32)
            Flush();
    }
    SM2_SECRET_FN void Flush()
    {
        if (!used)
            return;
        for (uint32_t j = used; j < 32; ++j)
            block[j] = 0;
        writer.Bytes(base + offset, block, 32);
        cann_crypto::device::Erase(block);
        offset += 32;
        used = 0;
    }
};
SM2_SECRET_FN void KdfBlock(const q::Number& x, const q::Number& y, uint32_t counter, volatile uint8_t* output)
{
    sm3::device::BasicContext<true> hash;
    hash.Reset();
    HashInteger(hash, x);
    HashInteger(hash, y);
    for (uint32_t j = 0; j < 4; ++j)
        hash.Push(uint8_t(counter >> (24 - 8 * j)));
    hash.Final(output);
}
template <class Records>
SM2_SECRET_FN bool ReservedZero(const Records& records, uint32_t at, uint32_t begin, uint32_t end)
{
    for (uint32_t j = begin; j < end; ++j)
        if (records.GetValue(at + j))
            return false;
    return true;
}
SM2_SECRET_FN uint32_t ValidCipherPrivate(const q::Number& d)
{
    return (q::ZeroBit(d) ^ 1U) & q::LessBit(d, q::Value(q::Order()));
}
SM2_SECRET_FN bool ValidPublic(const q::Number& x, const q::Number& y)
{
    const auto p = q::Prime();
    if (!q::OnCurve(x, y, p))
        return false;
    const auto point = q::Lift(x, y, p);
    const auto multiple = q::MultiplyPoint(point, q::Value(q::Order()), p);
    return q::ZeroBit(multiple.z) != 0;
}
template <class Blob, class Writer>
SM2_SECRET_FN uint32_t CipherPayload(
    const Blob& bytes, Writer& writer, const q::AffinePoint& shared, const q::Number& c1x, const q::Number& c1y,
    uint32_t source, uint32_t messageLength, uint32_t output, bool encrypt, uint32_t& length)
{
    sm3::device::BasicContext<true> authentication;
    authentication.Reset();
    HashInteger(authentication, shared.x);
    volatile uint8_t pad[32], tag[32];
    cann_crypto::device::EraseOnExit<decltype(pad)> erasePad(pad);
    cann_crypto::device::EraseOnExit<decltype(tag)> eraseTag(tag);
    uint32_t nonzero = 0;
    for (uint32_t offset = 0; offset < messageLength; offset += 32) {
        KdfBlock(shared.x, shared.y, offset / 32 + 1, pad);
        const uint32_t chunk = messageLength - offset < 32 ? messageLength - offset : 32;
        for (uint32_t j = 0; j < chunk; ++j) {
            const auto mask = pad[j];
            nonzero |= mask;
            const auto input = bytes.GetValue(source + offset + j);
            authentication.Push(encrypt ? input : uint8_t(input ^ mask));
        }
    }
    HashInteger(authentication, shared.y);
    authentication.Final(tag);
    if (!nonzero)
        return encrypt ? RETRY : CANN_CRYPTO_SM2_STATUS_AUTHENTICATION_FAILED;
    if (!encrypt) {
        uint32_t difference = 0;
        for (uint32_t j = 0; j < 32; ++j)
            difference |= uint32_t(tag[j] ^ bytes.GetValue(source - 32 + j));
        if (difference)
            return CANN_CRYPTO_SM2_STATUS_AUTHENTICATION_FAILED;
    }
    // The first pass authenticates without exposing plaintext. Only after it
    // succeeds does this second pass write caller output (including device API).
    RecordSink<Writer> sink{writer, output};
    if (encrypt) {
        sink.Push(4);
        for (uint32_t j = 0; j < 32; ++j)
            sink.Push(q::Byte(c1x, j));
        for (uint32_t j = 0; j < 32; ++j)
            sink.Push(q::Byte(c1y, j));
        for (uint32_t j = 0; j < 32; ++j)
            sink.Push(tag[j]);
    }
    for (uint32_t offset = 0; offset < messageLength; offset += 32) {
        KdfBlock(shared.x, shared.y, offset / 32 + 1, pad);
        const uint32_t chunk = messageLength - offset < 32 ? messageLength - offset : 32;
        for (uint32_t j = 0; j < chunk; ++j)
            sink.Push(uint8_t(bytes.GetValue(source + offset + j) ^ pad[j]));
    }
    sink.Flush();
    length = messageLength + (encrypt ? 97 : 0);
    return CANN_CRYPTO_SM2_STATUS_OK;
}
template <class Records, class Nonces>
SM2_SECRET_FN uint32_t EncryptSharedPoint(
    const Records& records, const Nonces& nonces, uint32_t at, uint32_t row, const q::Modulus& p, q::Number& c1x,
    q::Number& c1y, q::Point& sharedPoint)
{
    const auto x = q::Read(records, at + abi::Encrypt::PUBLIC_KEY),
               y = q::Read(records, at + abi::Encrypt::PUBLIC_KEY + 32);
    if (!ValidPublic(x, y))
        return CANN_CRYPTO_SM2_STATUS_INVALID_PUBLIC_KEY;
    const auto k = q::Read(nonces, row * 32);
    if (!ValidCipherPrivate(k))
        return CANN_CRYPTO_SM2_STATUS_CRYPTO_FAILURE;
    const auto recipient = q::Lift(x, y, p);
    sharedPoint = q::MultiplyPoint(recipient, k, p);
    const auto generator = q::Generator(p);
    const auto ephemeral = q::MultiplyPoint(generator, k, p);
    const auto c1 = q::Affine(ephemeral, p);
    if (c1.infinity)
        return CANN_CRYPTO_SM2_STATUS_CRYPTO_FAILURE;
    c1x = c1.x;
    c1y = c1.y;
    return CANN_CRYPTO_SM2_STATUS_OK;
}

template <class Records, class Blob>
SM2_SECRET_FN uint32_t DecryptSharedPoint(
    const Records& records, const Blob& bytes, uint32_t at, uint32_t offset, const q::Modulus& p, q::Number& c1x,
    q::Number& c1y, q::Point& sharedPoint)
{
    const auto d = q::Read(records, at + abi::Decrypt::PRIVATE_KEY);
    if (!ValidCipherPrivate(d))
        return CANN_CRYPTO_SM2_STATUS_INVALID_KEY;
    if (bytes.GetValue(offset) != 4)
        return CANN_CRYPTO_SM2_STATUS_INVALID_INPUT;
    c1x = q::Read(bytes, offset + 1);
    c1y = q::Read(bytes, offset + 33);
    if (!ValidPublic(c1x, c1y))
        return CANN_CRYPTO_SM2_STATUS_INVALID_INPUT;
    const auto ephemeral = q::Lift(c1x, c1y, p);
    sharedPoint = q::MultiplyPoint(ephemeral, d, p);
    return CANN_CRYPTO_SM2_STATUS_OK;
}

template <class Records, class Blob, class Nonces, class Writer>
SM2_SECRET_FN uint32_t ProcessCipher(
    const Records& records, const Blob& bytes, const Nonces& nonces, Writer& writer, uint32_t row, uint32_t blobBytes,
    uint32_t stride, bool encrypt, uint32_t& length)
{
    length = 0;
    const uint32_t recordBytes = encrypt ? abi::Encrypt::RECORD_BYTES : abi::Decrypt::RECORD_BYTES;
    const uint32_t reserved = encrypt ? abi::Encrypt::RESERVED : abi::Decrypt::RESERVED;
    const uint32_t dataAt = encrypt ? abi::Encrypt::DATA_OFFSET : abi::Decrypt::DATA_OFFSET;
    const uint32_t at = row * recordBytes;
    if (!ReservedZero(records, at, reserved, recordBytes))
        return CANN_CRYPTO_SM2_STATUS_INVALID_INPUT;
    const uint32_t offset = records.Word(at + dataAt),
                   inputLength = records.Word(at + dataAt + offsetof(CannCryptoSm2Slice, length));
    if (!Slice(offset, inputLength, blobBytes))
        return CANN_CRYPTO_SM2_STATUS_INVALID_INPUT;
    if ((encrypt && !inputLength) || (!encrypt && inputLength < 98))
        return CANN_CRYPTO_SM2_STATUS_INVALID_INPUT;
    if (encrypt && inputLength > UINT32_MAX - 97)
        return CANN_CRYPTO_SM2_STATUS_INPUT_TOO_LONG;
    const uint32_t messageLength = encrypt ? inputLength : inputLength - 97;
    const uint32_t needed = messageLength + (encrypt ? 97 : 0);
    if (needed > stride)
        return CANN_CRYPTO_SM2_STATUS_BUFFER_TOO_SMALL;
    const auto p = q::Prime();
    q::Number c1x{}, c1y{};
    q::Point sharedPoint{};
    const uint32_t status = encrypt ? EncryptSharedPoint(records, nonces, at, row, p, c1x, c1y, sharedPoint) :
                                      DecryptSharedPoint(records, bytes, at, offset, p, c1x, c1y, sharedPoint);
    if (status != CANN_CRYPTO_SM2_STATUS_OK)
        return status;
    if (q::ZeroBit(sharedPoint.z))
        return CANN_CRYPTO_SM2_STATUS_CRYPTO_FAILURE;
    const auto shared = q::Affine(sharedPoint, p);
    return CipherPayload(
        bytes, writer, shared, c1x, c1y, offset + (encrypt ? 0 : 97), messageLength, row * stride, encrypt, length);
}
} // namespace cann_crypto::sm2::private_batch
#endif
