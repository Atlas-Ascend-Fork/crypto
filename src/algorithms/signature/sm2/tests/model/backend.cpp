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
#include <exception>
#include "../../sm2_hybrid_internal.h"
#include "faults.h"
#include "../../op_kernel/vector/verify.h"
#include "../../op_host/sm2_g8_table.h"
#include <algorithm>
#include <cstring>
#include <vector>
namespace cann_crypto::sm2 {
namespace {
void Pack(const uint8_t* bytes, uint32_t* output)
{
    for (size_t i = 0; i < 32; ++i)
        output[(31 - i) / 4] |= uint32_t(bytes[i]) << (8 * ((31 - i) % 4));
}
Digest Unpack(const uint32_t* words)
{
    Digest bytes{};
    for (size_t i = 0; i < 32; ++i)
        bytes[i] = uint8_t(words[(31 - i) / 4] >> (8 * ((31 - i) % 4)));
    return bytes;
}
struct Blob {
    const uint8_t* data;
    uint8_t GetValue(uint32_t at) const { return data[at]; }
};
template <bool Finish, bool Checked>
void Compute(
    const uint32_t* records, const uint8_t* bytes, uint32_t* output, uint32_t count, bool message, uint32_t blobBytes)
{
    const uint32_t q = 16;
    const uint32_t blocks = 2;
    AscendC::GlobalTensor<uint32_t> in{const_cast<uint32_t*>(records)}, out{output};
    for (uint32_t block = 0; block < blocks; ++block) {
        std::vector<uint32_t> memory(v2::VERIFY_LOCAL_PLANES * q);
        std::vector<uint32_t> scratch(v2::WORKSPACE_FIELDS * v2::DIGITS * q);
        v2::VerifyTile tile({memory.data()}, q, {}, {scratch.data()});
        tile.Run<Finish, Checked>(in, Blob{bytes}, g8::HostGReader{}, out, count, block, blocks, message, blobBytes);
    }
}
} // namespace
NpuResult VerifyDigestProjectiveBatchNpu(
    const DigestInput* input, size_t count, ProjectiveOutput* output, void*) noexcept
{
    try {
        if (test::failProjective) {
            test::failProjective = false;
            return {NpuError::RuntimeFailure};
        }
        std::vector<uint32_t> records(count * 48), result(count * 24);
        for (size_t i = 0; i < count; ++i) {
            auto* row = records.data() + i * 48;
            Pack(input[i].digest.data(), row);
            Pack(input[i].publicKey.data(), row + 8);
            Pack(input[i].publicKey.data() + 32, row + 16);
            Pack(input[i].signature.data(), row + 24);
            Pack(input[i].signature.data() + 32, row + 32);
        }
        Compute<true, false>(records.data(), nullptr, result.data(), count, false, 0);
        for (size_t i = 0; i < count; ++i) {
            auto* row = result.data() + i * 24;
            output[i] = {static_cast<VerifyStatus>(row[0]), Unpack(row + 8), Unpack(row + 16)};
        }
        return {NpuError::Success};
    } catch (const std::exception&) {
        return {NpuError::RuntimeFailure};
    }
}
int32_t LaunchDeviceVerification(const cann_crypto::sm2::private_batch::BatchRequest& request) noexcept
{
    try {
        // Model-only copies avoid C++ aliasing through the byte-record ABI.
        // Hardware GM is typeless storage; the model must use real word arrays.
        std::vector<uint32_t> records(request.count * abi::Verify::RECORD_WORDS);
        std::vector<uint32_t> output(request.count * abi::RESULT_WORDS);
        if (memcpy_s(
                records.data(), records.size() * sizeof(records[0]), request.records,
                request.count * sizeof(CannCryptoSm2VerifyInput)) != EOK)
            return CANN_CRYPTO_SM2_RUNTIME_FAILURE;
        Compute<false, true>(
            records.data(), request.bytes, output.data(), request.count, request.mode != 0, request.blobBytes);
        if (memcpy_s(
                request.results, request.count * sizeof(*request.results), output.data(),
                output.size() * sizeof(output[0])) != EOK)
            return CANN_CRYPTO_SM2_RUNTIME_FAILURE;
        return CANN_CRYPTO_SM2_SUCCESS;
    } catch (const std::exception&) {
        return CANN_CRYPTO_SM2_RUNTIME_FAILURE;
    }
}
NpuResult VerifyDigestBatchNpu(const DigestInput*, size_t, VerificationOutput*, void*) noexcept
{
    return {NpuError::RuntimeFailure};
}
NpuResult VerifyMessageBatchNpu(const MessageInput*, size_t, VerificationOutput*, void*) noexcept
{
    return {NpuError::RuntimeFailure};
}
} // namespace cann_crypto::sm2
