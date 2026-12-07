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
// dav-c220 exposes the low 32-bit Add/Sub/Mul vector intrinsics through signed
// tensor types. Reinterpret only for these bit operations; logical shifts use
// uint32 tensors. The MAC bound <=2^32-1 makes the resulting bit pattern exact.
namespace cann_crypto::math::u32_bits {
__aicore__ inline void Add(
    AscendC::LocalTensor<uint32_t> d, AscendC::LocalTensor<uint32_t> a, AscendC::LocalTensor<uint32_t> b, uint32_t n)
{
#ifdef SM2_VECTOR_HOST_MODEL
    AscendC::Add(d, a, b, n);
#else
    AscendC::Add(d.ReinterpretCast<int32_t>(), a.ReinterpretCast<int32_t>(), b.ReinterpretCast<int32_t>(), n);
#endif
}
__aicore__ inline void Sub(
    AscendC::LocalTensor<uint32_t> d, AscendC::LocalTensor<uint32_t> a, AscendC::LocalTensor<uint32_t> b, uint32_t n)
{
#ifdef SM2_VECTOR_HOST_MODEL
    AscendC::Sub(d, a, b, n);
#else
    AscendC::Sub(d.ReinterpretCast<int32_t>(), a.ReinterpretCast<int32_t>(), b.ReinterpretCast<int32_t>(), n);
#endif
}
__aicore__ inline void Mul(
    AscendC::LocalTensor<uint32_t> d, AscendC::LocalTensor<uint32_t> a, AscendC::LocalTensor<uint32_t> b, uint32_t n)
{
#ifdef SM2_VECTOR_HOST_MODEL
    AscendC::Mul(d, a, b, n);
#else
    AscendC::Mul(d.ReinterpretCast<int32_t>(), a.ReinterpretCast<int32_t>(), b.ReinterpretCast<int32_t>(), n);
#endif
}
} // namespace cann_crypto::math::u32_bits
