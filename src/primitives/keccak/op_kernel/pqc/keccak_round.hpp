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
#include "keccak_vector_pipeline.hpp"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace ascend_pqc {
__simd_callee__ inline void KeccakLoadDeltas(
    __ubuf__ uint32_t* parity, AscendC::Reg::RegTensor<uint32_t>& d0l, AscendC::Reg::RegTensor<uint32_t>& d0h,
    AscendC::Reg::RegTensor<uint32_t>& d1l, AscendC::Reg::RegTensor<uint32_t>& d1h,
    AscendC::Reg::RegTensor<uint32_t>& d2l, AscendC::Reg::RegTensor<uint32_t>& d2h,
    AscendC::Reg::RegTensor<uint32_t>& d3l, AscendC::Reg::RegTensor<uint32_t>& d3h,
    AscendC::Reg::RegTensor<uint32_t>& d4l, AscendC::Reg::RegTensor<uint32_t>& d4h, AscendC::Reg::MaskReg& m)
{
    using namespace AscendC::Reg;
    RegTensor<uint32_t> ll, lh, rl, rh;
    LoadAlign(ll, parity + 512);
    LoadAlign(lh, parity + 576);
    LoadAlign(rl, parity + 128);
    LoadAlign(rh, parity + 192);
    KeccakDelta64(d0l, d0h, ll, lh, rl, rh, m);
    LoadAlign(ll, parity + 0);
    LoadAlign(lh, parity + 64);
    LoadAlign(rl, parity + 256);
    LoadAlign(rh, parity + 320);
    KeccakDelta64(d1l, d1h, ll, lh, rl, rh, m);
    LoadAlign(ll, parity + 128);
    LoadAlign(lh, parity + 192);
    LoadAlign(rl, parity + 384);
    LoadAlign(rh, parity + 448);
    KeccakDelta64(d2l, d2h, ll, lh, rl, rh, m);
    LoadAlign(ll, parity + 256);
    LoadAlign(lh, parity + 320);
    LoadAlign(rl, parity + 512);
    LoadAlign(rh, parity + 576);
    KeccakDelta64(d3l, d3h, ll, lh, rl, rh, m);
    LoadAlign(ll, parity + 384);
    LoadAlign(lh, parity + 448);
    LoadAlign(rl, parity + 0);
    LoadAlign(rh, parity + 64);
    KeccakDelta64(d4l, d4h, ll, lh, rl, rh, m);
}
template <int Row, int Column, bool Carry>
__simd_callee__ inline void KeccakChiLane(
    __ubuf__ uint32_t* next, __ubuf__ uint32_t* rc, uint16_t half, AscendC::Reg::RegTensor<uint32_t>& a,
    AscendC::Reg::RegTensor<uint32_t>& b, AscendC::Reg::RegTensor<uint32_t>& c,
    AscendC::Reg::RegTensor<uint32_t>& parity, AscendC::Reg::MaskReg& m)
{
    using namespace AscendC::Reg;
    RegTensor<uint32_t> u, v;
    Not(u, b, m);
    And(u, u, c, m);
    Xor(u, u, a, m);
    if constexpr (Row == 0 && Column == 0) {
        LoadAlign<uint32_t, LoadDist::DIST_BRC_B32>(v, rc + half);
        Xor(u, u, v, m);
    }
    StoreAlign(next + Row * 640 + Column * 128 + half * 64, u, m);
    if constexpr (Carry) {
        if constexpr (Row == 0)
            parity = u;
        else
            Xor(parity, parity, u, m);
    }
}
template <int Row, bool Carry>
__simd_callee__ inline void KeccakChiRow(
    __ubuf__ uint32_t* next, __ubuf__ uint32_t* rc, uint16_t half, AscendC::Reg::RegTensor<uint32_t>& b0,
    AscendC::Reg::RegTensor<uint32_t>& b1, AscendC::Reg::RegTensor<uint32_t>& b2, AscendC::Reg::RegTensor<uint32_t>& b3,
    AscendC::Reg::RegTensor<uint32_t>& b4, AscendC::Reg::RegTensor<uint32_t>& c0, AscendC::Reg::RegTensor<uint32_t>& c1,
    AscendC::Reg::RegTensor<uint32_t>& c2, AscendC::Reg::RegTensor<uint32_t>& c3, AscendC::Reg::RegTensor<uint32_t>& c4,
    AscendC::Reg::MaskReg& m)
{
    using namespace AscendC::Reg;
    KeccakChiLane<Row, 0, Carry>(next, rc, half, b0, b1, b2, c0, m);
    KeccakChiLane<Row, 1, Carry>(next, rc, half, b1, b2, b3, c1, m);
    KeccakChiLane<Row, 2, Carry>(next, rc, half, b2, b3, b4, c2, m);
    KeccakChiLane<Row, 3, Carry>(next, rc, half, b3, b4, b0, c3, m);
    KeccakChiLane<Row, 4, Carry>(next, rc, half, b4, b0, b1, c4, m);
}
} // namespace ascend_pqc
#endif
