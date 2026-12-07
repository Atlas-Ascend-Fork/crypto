/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once
#include "sm4_core.h"

#if defined(__NPU_DEVICE__) || defined(CANN_CRYPTO_SM4_ASCEND)
#define SM4_FEEDBACK_INLINE __aicore__ inline
#else
#define SM4_FEEDBACK_INLINE inline
#endif

namespace cann_crypto::sm4 {
template <class Bytes>
SM4_FEEDBACK_INLINE Counter ReadFeedbackBlock(const Bytes& data, uint32_t offset, uint32_t size)
{
    if (size == 16) {
        return {ReadBe(data, offset), ReadBe(data, offset + 4), ReadBe(data, offset + 8), ReadBe(data, offset + 12)};
    }
    uint32_t words[4]{};
    for (uint32_t i = 0; i < size; ++i) {
        words[i / 4] |= static_cast<uint32_t>(data.GetValue(offset + i)) << (24 - 8 * (i % 4));
    }
    return {words[0], words[1], words[2], words[3]};
}

SM4_FEEDBACK_INLINE Counter XorBlocks(Counter a, Counter b)
{
    return {a.hi ^ b.hi, a.midHi ^ b.midHi, a.midLo ^ b.midLo, a.lo ^ b.lo};
}

template <class Local>
SM4_FEEDBACK_INLINE void ProcessFeedbackTile(
    Local& local, uint32_t valid, Operation op, Counter& feedback, const uint32_t (&keys)[32])
{
    for (uint32_t pos = 0; pos < valid; pos += 16) {
        const uint32_t remaining = valid - pos;
        const uint32_t count = remaining < 16 ? remaining : 16;
        const Counter block = ReadFeedbackBlock(local, pos, count);
        Counter result{};
        if (op == Operation::CbcEncrypt) {
            result = Transform(XorBlocks(block, feedback), keys);
            feedback = result;
        } else if (op == Operation::CbcDecrypt) {
            result = XorBlocks(Transform(block, keys), feedback);
            feedback = block;
        } else {
            const Counter keystream = Transform(feedback, keys);
            result = XorBlocks(block, keystream);
            feedback = op == Operation::Ofb ? keystream : op == Operation::CfbEncrypt ? result : block;
        }
        const uint32_t words[] = {result.hi, result.midHi, result.midLo, result.lo};
        for (uint32_t i = 0; i < count; ++i) {
            local.SetValue(pos + i, static_cast<uint8_t>(words[i / 4] >> (24 - 8 * (i % 4))));
        }
    }
    const uint32_t padded = PaddedSize(valid);
    for (uint32_t pos = valid; pos < padded; ++pos) {
        local.SetValue(pos, uint8_t{0});
    }
}
} // namespace cann_crypto::sm4

#undef SM4_FEEDBACK_INLINE
