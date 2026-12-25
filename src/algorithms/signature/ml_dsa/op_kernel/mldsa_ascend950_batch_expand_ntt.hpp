/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * ML-DSA matrix expand + NTT helpers (expand / NTT VFs or inline).
 *
 * Included by mldsa_flow during ExpandMatrix / independent-batch preprocessing.
 */
#pragma once
#include "kernel_operator.h"
#include "mldsa_batch_tiling.hpp"
#include "mldsa_ascend950_batch_mont_ntt.hpp"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace ascend_pqc {
template <int Bits>
__simd_callee__ inline void DsaDecodeYReg(
    AscendC::Reg::RegTensor<int32_t>& value, __ubuf__ uint32_t* packed, AscendC::Reg::MaskReg& m)
{
    using namespace AscendC::Reg;
    RegTensor<uint32_t> lane, bit, index, shift, other, a, b, c, t;
    Arange((RegTensor<int32_t>&)lane, int32_t(0));
    Duplicate(c, uint32_t(Bits));
    Mul(bit, lane, c, m);
    ShiftRights(index, bit, int16_t(5), m);
    Duplicate(c, 31U);
    And(shift, bit, c, m);
    Adds(other, index, 1U, m);
    Gather(a, packed, index, m);
    Gather(b, packed, other, m);
    ShiftRight(a, a, (RegTensor<int32_t>&)shift, m);
    Duplicate(c, 32U);
    Sub(t, c, shift, m);
    ShiftLeft(b, b, (RegTensor<int32_t>&)t, m);
    Duplicate(t, 0U);
    Sub(t, t, shift, m);
    ShiftRights((RegTensor<int32_t>&)t, (RegTensor<int32_t>&)t, int16_t(31), m);
    And(b, b, t, m);
    Or(a, a, b, m);
    Duplicate(c, (1U << Bits) - 1);
    And(a, a, c, m);
    Duplicate(value, int32_t(1U << (Bits - 1)));
    Sub(value, value, (RegTensor<int32_t>&)a, m);
}
__simd_vf__ inline void DsaExpandMaskNttVF(
    __ubuf__ int32_t* y, __ubuf__ int32_t* hat, __ubuf__ uint32_t* packed, __ubuf__ int32_t* roots, uint32_t bits)
{
    using namespace AscendC::Reg;
    MaskReg m = CreateMask<int32_t>();
    RegTensor<int32_t> v0, v1, v2, v3;
    if (bits == 18) {
        DsaDecodeYReg<18>(v0, packed, m);
        DsaDecodeYReg<18>(v1, packed + 36, m);
        DsaDecodeYReg<18>(v2, packed + 72, m);
        DsaDecodeYReg<18>(v3, packed + 108, m);
    } else {
        DsaDecodeYReg<20>(v0, packed, m);
        DsaDecodeYReg<20>(v1, packed + 40, m);
        DsaDecodeYReg<20>(v2, packed + 80, m);
        DsaDecodeYReg<20>(v3, packed + 120, m);
    }
    StoreAlign(y, v0, m);
    StoreAlign(y + 64, v1, m);
    StoreAlign(y + 128, v2, m);
    StoreAlign(y + 192, v3, m);
    DsaMontForwardRegisterNtt(v0, v1, v2, v3, roots, m);
    DsaMontStoreCanonical4(hat, v0, v1, v2, v3, m);
}
} // namespace ascend_pqc
#endif
