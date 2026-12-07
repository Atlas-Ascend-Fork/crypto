/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef CANN_CRYPTO_SM2_BATCH_KERNEL_H
#define CANN_CRYPTO_SM2_BATCH_KERNEL_H
#include "private_core.h"
namespace cann_crypto::sm2::private_batch::kernel {

struct Reader {
    AscendC::GlobalTensor<uint8_t> bytes;
    __aicore__ uint8_t GetValue(uint32_t at) const { return bytes.GetValue(at); }
    __aicore__ uint32_t Word(uint32_t at) const
    {
        uint32_t value = 0;
        for (uint32_t j = 0; j < 4; ++j)
            value |= uint32_t(GetValue(at + j)) << (8 * j);
        return value;
    }
};
struct Writer {
    AscendC::GlobalTensor<uint8_t> output;
    AscendC::GlobalTensor<uint32_t> results;
    AscendC::LocalTensor<uint8_t> buffer;
    AscendC::TPipe* pipe;
    template <AscendC::HardEvent Event>
    __aicore__ void Barrier()
    {
        const auto id = pipe->FetchEventID(Event);
        AscendC::SetFlag<Event>(id);
        AscendC::WaitFlag<Event>(id);
    }
    __aicore__ void Bytes(uint32_t at, const volatile uint8_t* input, uint32_t length)
    {
        for (uint32_t offset = 0; offset < length; offset += 32) {
            for (uint32_t j = 0; j < 32; ++j)
                buffer.SetValue(j, offset + j < length ? input[offset + j] : 0);
            Barrier<AscendC::HardEvent::S_MTE3>();
            AscendC::DataCopy(output[at + offset], buffer, 32);
            Barrier<AscendC::HardEvent::MTE3_S>();
        }
    }
    __aicore__ void Result(uint32_t row, uint32_t status, uint32_t length)
    {
        auto words = buffer.ReinterpretCast<uint32_t>();
        for (uint32_t j = 0; j < 8; ++j)
            words.SetValue(j, 0);
        words.SetValue(0, status);
        words.SetValue(1, length);
        Barrier<AscendC::HardEvent::S_MTE3>();
        AscendC::DataCopy(results[row * 8], words, 8);
        Barrier<AscendC::HardEvent::MTE3_S>();
    }
};
template <uint32_t Operation>
__aicore__ inline __attribute__((always_inline)) void Execute(
    GM_ADDR records, GM_ADDR bytes, GM_ADDR output, GM_ADDR results, GM_ADDR nonces, uint32_t count, uint32_t blobBytes,
    uint32_t stride, uint32_t mode, uint32_t round)
{
    Reader input, blob, nonce;
    input.bytes.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(records));
    blob.bytes.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(bytes));
    nonce.bytes.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(nonces));
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scratch;
    pipe.InitBuffer(scratch, 32);
    Writer writer;
    writer.output.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(output));
    writer.results.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(results));
    writer.buffer = scratch.Get<uint8_t>();
    writer.pipe = &pipe;
    AscendC::DataCacheCleanAndInvalid<uint32_t, AscendC::CacheLine::ENTIRE_DATA_CACHE>(writer.results);
    for (uint32_t row = AscendC::GetBlockIdx(); row < count; row += AscendC::GetBlockNum()) {
        if (round && writer.results.GetValue(row * 8) != cann_crypto::sm2::private_batch::RETRY)
            continue;
        uint32_t length = 0;
        uint32_t status;
        if constexpr (Operation == 0)
            status = cann_crypto::sm2::private_batch::ProcessSign(
                input, blob, nonce, writer, row, blobBytes, stride, mode, length);
        else
            status = cann_crypto::sm2::private_batch::ProcessCipher(
                input, blob, nonce, writer, row, blobBytes, stride, Operation == 2, length);
        writer.Result(row, status, length);
    }
}
} // namespace cann_crypto::sm2::private_batch::kernel
#endif
