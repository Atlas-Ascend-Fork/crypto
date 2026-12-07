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
#include "kernel_operator.h"

namespace cann_crypto::sm4 {
// Scalar volatile stores keep terminal erasure observable to the compiler.
__aicore__ inline void WipeLocalWords(const AscendC::LocalTensor<uint32_t>& local, uint32_t words)
{
    auto* addr = reinterpret_cast<volatile __ubuf__ uint32_t*>(local.GetPhyAddr());
    for (uint32_t word = 0; word < words; ++word) {
        addr[word] = 0;
    }
}

template <AscendC::HardEvent event>
__aicore__ inline void Sync(AscendC::TPipe& pipe)
{
    const auto id = pipe.FetchEventID(event);
    AscendC::SetFlag<event>(id);
    AscendC::WaitFlag<event>(id);
}

template <class T>
__aicore__ inline void ReadBytes(
    AscendC::TPipe& pipe, const AscendC::LocalTensor<T>& local, const AscendC::GlobalTensor<T>& source, uint32_t size)
{
    const AscendC::DataCopyExtParams copy{1, size, 0, 0, 0};
    const AscendC::DataCopyPadExtParams<T> pad{false, 0, 0, 0};
    Sync<AscendC::HardEvent::S_MTE2>(pipe);
    AscendC::DataCopyPad(local, source, copy, pad);
    Sync<AscendC::HardEvent::MTE2_S>(pipe);
}

template <class T>
__aicore__ inline void WriteBytes(
    AscendC::TPipe& pipe, const AscendC::GlobalTensor<T>& destination, const AscendC::LocalTensor<T>& local,
    uint32_t size)
{
    const AscendC::DataCopyExtParams copy{1, size, 0, 0, 0};
    Sync<AscendC::HardEvent::S_MTE3>(pipe);
    AscendC::DataCopyPad(destination, local, copy);
    Sync<AscendC::HardEvent::MTE3_S>(pipe);
}
} // namespace cann_crypto::sm4
