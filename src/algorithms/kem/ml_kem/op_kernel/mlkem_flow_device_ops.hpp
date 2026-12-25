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
 * Shared DeviceOperators for mlkem_encaps_main.cpp and mlkem_decaps_decrypt.cpp.
 * Included after ScalarOperators, inside the kernel anonymous namespace.
 */
#pragma once
struct DeviceOperators : ScalarOperators {
    AscendC::LocalTensor<int32_t> data, roots, temp, scratch;
    AscendC::LocalTensor<uint32_t> state, table;
    __ubuf__ int32_t* counters;
    bool profile;
    AscendC::LocalTensor<int32_t> coefficientTables;
    bool coefficient;
    AscendC::LocalTensor<int32_t> workspace;
    bool direct;
    AscendC::LocalTensor<int32_t> baseTables;
    bool vectorBase;
    bool packedSamplingEnabled;
    bool fusedNtt;
    __aicore__ inline bool packedSampling() const { return packedSamplingEnabled; }
    __aicore__ inline void multiplyVector(__ubuf__ int32_t* acc, const __ubuf__ int32_t* a, const __ubuf__ int32_t* b)
    {
        const auto origin = reinterpret_cast<uintptr_t>(workspace.GetPhyAddr());
        auto av = workspace[(reinterpret_cast<uintptr_t>(a) - origin) / 4];
        auto bv = workspace[(reinterpret_cast<uintptr_t>(b) - origin) / 4];
        auto cv = workspace[(reinterpret_cast<uintptr_t>(acc) - origin) / 4];
        auto gather = baseTables.ReinterpretCast<uint32_t>();
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Gather(data, av, gather, 0U, 256);
        AscendC::Gather(data[256], bv, gather, 0U, 256);
        AscendC::Gather(data[512], cv, gather, 0U, 256);
        AscendC::PipeBarrier<PIPE_V>();
        ascend_pqc::MlKemBaseMulReg(
            reinterpret_cast<__ubuf__ int32_t*>(data.GetPhyAddr()),
            reinterpret_cast<__ubuf__ int32_t*>(data[256].GetPhyAddr()),
            reinterpret_cast<__ubuf__ int32_t*>(baseTables[512].GetPhyAddr()),
            reinterpret_cast<__ubuf__ int32_t*>(data[512].GetPhyAddr()));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Gather(cv, data[512], gather[256], 0U, 256);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void multiply(
        __ubuf__ int32_t* acc, const __ubuf__ int32_t* a, const __ubuf__ int32_t* b, const __ubuf__ int32_t* baseRoots)
    {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
        if (vectorBase) {
            multiplyVector(acc, a, b);
            return;
        }
#endif
        muladd(acc, a, b, baseRoots);
    }
    __aicore__ inline void profileTransform(int64_t begin, bool inverse)
    {
        if (profile) {
            counters[inverse ? 4 : 3] += int32_t(AscendC::GetSystemCycle() - begin);
            ++counters[inverse ? 7 : 6];
        }
    }
    __aicore__ inline void transformDirect(__ubuf__ int32_t* a, bool inverse, int64_t begin)
    {
        // Workspace polynomials are 32-byte aligned. Transform them
        // in place instead of scalar-copying 256 coefficients twice.
        const uint32_t offset =
            (reinterpret_cast<uintptr_t>(a) - reinterpret_cast<uintptr_t>(workspace.GetPhyAddr())) / sizeof(int32_t);
        auto polynomial = workspace[offset];
        AscendC::PipeBarrier<PIPE_ALL>();
        bool reduced = false;
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
        if (fusedNtt) {
            ascend_pqc::MlKemNttVF(a, (__ubuf__ int32_t*)coefficientTables.GetPhyAddr(), inverse);
            reduced = true;
        } else
#endif
            ascend_pqc::MlKemCoefficientNtt(polynomial, data[1024], temp, scratch, coefficientTables, inverse);
        if (!reduced) {
            ascend_pqc::MlKemBarrett(polynomial, polynomial, scratch, 256);
            ascend_pqc::CanonicalizeSigned(polynomial, scratch, temp, kMlKemModulus, 256);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        profileTransform(begin, inverse);
    }
    __aicore__ inline void transformCopied(__ubuf__ int32_t* a, bool inverse, int64_t begin)
    {
        // Scalar core uses UB pointers; copy to the aligned math tensor.
        for (int i = 0; i < 256; ++i)
            data.SetValue(i, a[i]);
        AscendC::PipeBarrier<PIPE_ALL>();
        ascend_pqc::MlKemCoefficientNtt(data, data[1024], temp, scratch, coefficientTables, inverse);
        AscendC::PipeBarrier<PIPE_ALL>();
        for (int i = 0; i < 256; ++i)
            a[i] = mod(data.GetValue(i));
        profileTransform(begin, inverse);
    }
    __aicore__ inline void transformInterleaved(__ubuf__ int32_t* a, bool inverse, int64_t begin)
    {
        // Eight interleaved lanes keep even the len=2 butterfly addresses
        // aligned to a 32-byte vector block. Lane zero carries this request.
        AscendC::Duplicate(data, 0, 256 * 8);
        AscendC::PipeBarrier<PIPE_ALL>();
        for (int i = 0; i < 256; ++i)
            data.SetValue(i * 8, a[i]);
        AscendC::PipeBarrier<PIPE_ALL>();
        if (inverse) {
            ascend_pqc::MlKemInverseNtt(data, roots, 8, temp, scratch);
            // The existing native inverse is invNTT-to-Montgomery. The flow
            // uses canonical, ordinary field elements, so remove its R factor.
            ascend_pqc::MlKemFqMul(data, data, 1, scratch, 256 * 8);
        } else
            ascend_pqc::MlKemForwardNtt(data, roots, 8, temp, scratch);
        AscendC::PipeBarrier<PIPE_ALL>();
        for (int i = 0; i < 256; ++i)
            a[i] = mod(data.GetValue(i * 8));
        profileTransform(begin, inverse);
    }
    __aicore__ inline void transform(__ubuf__ int32_t* a, bool inverse)
    {
        int64_t begin = profile ? AscendC::GetSystemCycle() : 0;
        if (coefficient) {
            if (direct) {
                transformDirect(a, inverse, begin);
                return;
            }
            transformCopied(a, inverse, begin);
            return;
        }
        transformInterleaved(a, inverse, begin);
    }
    __aicore__ inline void permute(Lane a[25])
    {
        int64_t begin = profile ? AscendC::GetSystemCycle() : 0;
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
        for (int i = 0; i < 25; ++i) {
            state.SetValue(2 * i, a[i].lo);
            state.SetValue(2 * i + 1, a[i].hi);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        ascend_pqc::KeccakSinglePermutation(
            reinterpret_cast<__ubuf__ uint32_t*>(state.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint32_t*>(table.GetPhyAddr()));
        AscendC::PipeBarrier<PIPE_ALL>();
        for (int i = 0; i < 25; ++i) {
            a[i].lo = state.GetValue(2 * i);
            a[i].hi = state.GetValue(2 * i + 1);
        }
#else
        permutation(a);
#endif
        if (profile) {
            counters[2] += int32_t(AscendC::GetSystemCycle() - begin);
            ++counters[5];
        }
    }
};
