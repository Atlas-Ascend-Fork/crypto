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
 * Register butterfly layout constants and helpers (NTT stages).
 */
#pragma once
#include "kernel_operator.h"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace ascend_pqc {
// Pack two contiguous coefficient registers into butterfly A/B registers.
// VDINTLV/VINTLV do the cross-register exchange; Gather only permutes a register.
template <int Shift>
__simd_callee__ inline void PqcPackButterfly(
    AscendC::Reg::RegTensor<int32_t>& a, AscendC::Reg::RegTensor<int32_t>& b, AscendC::Reg::RegTensor<int32_t>& x,
    AscendC::Reg::RegTensor<int32_t>& y, AscendC::Reg::MaskReg& m)
{
    using namespace AscendC::Reg;
    if constexpr (Shift == 0) {
        DeInterleave(a, b, x, y);
    } else {
        RegTensor<uint32_t> lane, index, low, high, bit, c;
        RegTensor<int32_t> u, v;
        Arange((RegTensor<int32_t>&)lane, int32_t(0));
        ShiftRights(low, lane, int16_t(1), m);
        Duplicate(c, (1U << Shift) - 1);
        And(low, low, c, m);
        ShiftRights(high, lane, int16_t(Shift + 1), m);
        ShiftLefts(high, high, int16_t(Shift + 1), m);
        Duplicate(c, 1U);
        And(bit, lane, c, m);
        ShiftLefts(bit, bit, int16_t(Shift), m);
        Add(index, low, high, m);
        Add(index, index, bit, m);
        Gather(u, x, index);
        Gather(v, y, index);
        DeInterleave(a, b, u, v);
    }
}
template <int Shift>
__simd_callee__ inline void PqcUnpackButterfly(
    AscendC::Reg::RegTensor<int32_t>& x, AscendC::Reg::RegTensor<int32_t>& y, AscendC::Reg::RegTensor<int32_t>& a,
    AscendC::Reg::RegTensor<int32_t>& b, AscendC::Reg::MaskReg& m)
{
    using namespace AscendC::Reg;
    if constexpr (Shift == 0) {
        Interleave(x, y, a, b);
    } else {
        RegTensor<int32_t> u, v;
        RegTensor<uint32_t> lane, index, low, high, bit, c;
        Interleave(u, v, a, b);
        Arange((RegTensor<int32_t>&)lane, int32_t(0));
        Duplicate(c, (1U << Shift) - 1);
        And(low, lane, c, m);
        ShiftLefts(low, low, int16_t(1), m);
        ShiftRights(high, lane, int16_t(Shift + 1), m);
        ShiftLefts(high, high, int16_t(Shift + 1), m);
        ShiftRights(bit, lane, int16_t(Shift), m);
        Duplicate(c, 1U);
        And(bit, bit, c, m);
        Add(index, low, high, m);
        Add(index, index, bit, m);
        Gather(x, u, index);
        Gather(y, v, index);
    }
}
} // namespace ascend_pqc
#endif
