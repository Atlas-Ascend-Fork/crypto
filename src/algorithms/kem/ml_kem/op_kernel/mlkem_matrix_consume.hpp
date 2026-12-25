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
 * ML-KEM batch device component (Ascend 950 AIV/AIC).
 * Used by encaps/decaps/keygen kernels or the host runtime; see in-file entries and macros.
 */
#pragma once
#include "mlkem_ascend950_batch_math_constants.hpp"
#include "pqc_sha3_tiling.hpp"
#include "mlkem_ascend950_batch_keccak_permutation.hpp"
#include "pqc_matrix_seed_init.hpp"
#include "mlkem_matrix_sample_grouped.hpp"
#include "mlkem_matrix_sample_vf.hpp"
#include "mlkem_matrix_dot_vf_body.hpp"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace ascend_pqc {
template <uint32_t Mode = 0>
__simd_vf__ inline void KemPaddedDotVF(
    __ubuf__ int32_t* out, __ubuf__ int32_t* matrix, __ubuf__ int32_t* vector, __ubuf__ int32_t* roots, uint32_t k,
    uint32_t row, bool transpose)
{
    MlKemMatrixDotStridedVF<Mode, 264>(out, matrix, vector, roots, k, row, transpose);
}
class KemMatrixConsume {
    AscendC::TBuf<AscendC::TPosition::VECCALC> sb, tb, cb, ib, counts;

public:
    __aicore__ inline void Init(AscendC::TPipe& pipe)
    {
        pipe.InitBuffer(sb, 12800);
        pipe.InitBuffer(tb, 3840 * 4); // Keccak scratch: 3200 state words plus 640 parity words
        pipe.InitBuffer(cb, 512);
        pipe.InitBuffer(ib, 512);
        pipe.InitBuffer(counts, 256);
        for (uint32_t r = 0; r < 24; ++r) {
            cb.Get<uint32_t>().SetValue(2 * r, uint32_t(sha3::RoundConstants[r]));
            cb.Get<uint32_t>().SetValue(2 * r + 1, uint32_t(sha3::RoundConstants[r] >> 32));
        }
    }
    __aicore__ inline void ExpandSample(
        GM_ADDR input, PqcMlkemEncapsNoiseTiling t, uint32_t first, uint32_t requests,
        AscendC::LocalTensor<uint32_t> poly)
    {
        using namespace AscendC;
        auto state = sb.Get<uint32_t>(), temp = tb.Get<uint32_t>();
        const uint32_t active = requests * t.k * t.k, stride = pqc_mlkem_flow::InputStride(t.parameter, 1);
        Duplicate(state, 0U, 3200);
        Duplicate(counts.Get<uint32_t>(), 0U, 64);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t r = 0; r < requests; ++r) {
            GlobalTensor<uint32_t> rho;
            rho.SetGlobalBuffer((__gm__ uint32_t*)(input + uint64_t(first + r) * stride + 64 + 384 * t.k));
            DataCopy(ib.Get<uint32_t>()[r * 8], rho, 8);
        }
        PipeBarrier<PIPE_ALL>();
        asc_vf_call<PqcMatrixSeedInit>(
            (__ubuf__ uint32_t*)state.GetPhyAddr(), (__ubuf__ uint32_t*)ib.Get<uint32_t>().GetPhyAddr(), 0, t.k * t.k,
            t.k, active, true);
        PipeBarrier<PIPE_ALL>();
        uint32_t remaining = active, round = 0;
        while (remaining) {
            PqcBatchPermutation(
                (__ubuf__ uint32_t*)state.GetPhyAddr(), (__ubuf__ uint32_t*)temp.GetPhyAddr(),
                (__ubuf__ uint32_t*)cb.Get<uint32_t>().GetPhyAddr());
            asc_vf_call<KemMatrixSampleGrouped>(
                (__ubuf__ uint32_t*)state.GetPhyAddr(), (__ubuf__ uint32_t*)poly.GetPhyAddr(),
                (__ubuf__ uint32_t*)counts.Get<uint32_t>().GetPhyAddr(), active);
            PipeBarrier<PIPE_ALL>();
            ++round;
            // The third block is the earliest possible completion of 256 coefficients.
            if (round < 3)
                continue;
            asc_vf_call<KemMatrixRemaining>(
                (__ubuf__ uint32_t*)counts.Get<uint32_t>().GetPhyAddr(), (__ubuf__ uint32_t*)temp.GetPhyAddr(), active);
            PipeBarrier<PIPE_ALL>();
            remaining = temp.GetValue(0);
        }
    }
    __aicore__ inline void ExpandDot(
        GM_ADDR cache, PqcMlkemEncapsNoiseTiling t, uint32_t first, uint32_t requests,
        AscendC::LocalTensor<uint32_t> poly, AscendC::LocalTensor<int32_t> result, AscendC::LocalTensor<int32_t> rhat,
        AscendC::LocalTensor<int32_t> roots)
    {
        using namespace AscendC;
        for (uint32_t r = 0; r < requests; ++r) {
            GlobalTensor<int32_t> src;
            src.SetGlobalBuffer((__gm__ int32_t*)(cache + t.rhatOffset + (uint64_t(first + r) * t.k) * 1024));
            DataCopy(rhat, src, t.k * 256);
            PipeBarrier<PIPE_ALL>();
            for (uint32_t row = 0; row < t.k; ++row) {
                asc_vf_call<KemPaddedDotVF<0>>(
                    (__ubuf__ int32_t*)result[(r * t.k + row) * 256].GetPhyAddr(),
                    (__ubuf__ int32_t*)poly[r * t.k * t.k * 264].GetPhyAddr(), (__ubuf__ int32_t*)rhat.GetPhyAddr(),
                    (__ubuf__ int32_t*)roots[512].GetPhyAddr(), t.k, row, false);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }
    __aicore__ inline void Expand(
        GM_ADDR input, GM_ADDR cache, PqcMlkemEncapsNoiseTiling t, uint32_t first, uint32_t requests,
        AscendC::LocalTensor<uint32_t> poly, AscendC::LocalTensor<int32_t> result, AscendC::LocalTensor<int32_t> rhat,
        AscendC::LocalTensor<int32_t> roots)
    {
        ExpandSample(input, t, first, requests, poly);
        ExpandDot(cache, t, first, requests, poly, result, rhat, roots);
    }
    __aicore__ inline void Erase()
    {
        using namespace AscendC;
        Duplicate(sb.Get<uint32_t>(), 0U, 3200);
        Duplicate(tb.Get<uint32_t>(), 0U, 3840);
        Duplicate(ib.Get<uint32_t>(), 0U, 128);
        PipeBarrier<PIPE_ALL>();
    }
};
} // namespace ascend_pqc
#endif
