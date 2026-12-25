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
// Included after DeviceFastOperators, inside the candidate main's namespace.
struct DeviceEncapsOperators : DeviceFastOperators {
    __ubuf__ int32_t* rowProducts = nullptr;
    __aicore__ inline bool tryMatrixProduct(
        __ubuf__ int32_t* acc, const __ubuf__ int32_t* vector, int row, bool transpose)
    {
        if (rowProducts && !transpose) {
            copyWords((__ubuf__ uint8_t*)acc, (__ubuf__ uint8_t*)(rowProducts + row * 256), 1024);
            return true;
        }
        return DeviceFastOperators::tryMatrixProduct(acc, vector, row, transpose);
    }
    GM_ADDR encCache = nullptr;
    PqcMlkemEncapsNoiseTiling enc{};
    uint32_t request = 0;
    __ubuf__ int32_t* rBase = nullptr;
    __aicore__ inline bool tryHash2(
        __ubuf__ uint8_t* out, int n, const __ubuf__ uint8_t* a, int na, const __ubuf__ uint8_t* b, int nb, int rate,
        int suffix)
    {
        if (encCache && n == 64 && na == 32 && nb == 32 && rate == 72 && suffix == 6 && request < enc.batch) {
            AscendC::GlobalTensor<uint32_t> src;
            src.SetGlobalBuffer((__gm__ uint32_t*)(encCache + enc.krOffset + uint64_t(request) * 64));
            AscendC::DataCopy(hashOutput.ReinterpretCast<uint32_t>(), src, 16);
            AscendC::PipeBarrier<PIPE_ALL>();
            copyWords(out, (__ubuf__ uint8_t*)hashOutput.GetPhyAddr(), 64);
            return true;
        }
        return DeviceFastOperators::tryHash2(out, n, a, na, b, nb, rate, suffix);
    }
    __aicore__ inline bool tryNoise(__ubuf__ int32_t* out, const __ubuf__ uint8_t* seed, int nonce, int eta)
    {
        uint64_t offset = 0;
        if (encCache && pqc_mlkem_encnoise::NoiseOffset(enc, request, nonce, eta, offset)) {
            AscendC::GlobalTensor<int32_t> src;
            src.SetGlobalBuffer((__gm__ int32_t*)(encCache + offset), 256);
            const uintptr_t origin = reinterpret_cast<uintptr_t>(workspace.GetPhyAddr());
            const uintptr_t address = reinterpret_cast<uintptr_t>(out);
            const uint32_t word = uint32_t((address - origin) / 4);
            AscendC::DataCopy(workspace[word], src, 256);
            AscendC::PipeBarrier<PIPE_ALL>();
            return true;
        }
        // Invalid roles/eta never index the cache. The original exact path is
        // available for an unrelated caller; the Encaps engine uses fixed roles.
        return DeviceFastOperators::tryNoise(out, seed, nonce, eta);
    }
    // A single fused quadratic-ring dot replaces only final v=t^T*r.
    __aicore__ inline bool tryVectorProduct(
        __ubuf__ int32_t* out, const __ubuf__ int32_t* publicVector, const __ubuf__ int32_t* r, int k)
    {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
        if (naturalBase && vectorBase && k == int(matrixK) && k >= 2 && k <= 4) {
            ascend_pqc::MlKemMatrixDotVF<0>(
                out, const_cast<__ubuf__ int32_t*>(publicVector), const_cast<__ubuf__ int32_t*>(r),
                reinterpret_cast<__ubuf__ int32_t*>(baseTables[512].GetPhyAddr()), uint32_t(k), 0, false);
            AscendC::PipeBarrier<PIPE_ALL>();
            return true;
        }
#endif
        return false;
    }
    __aicore__ inline void transform(__ubuf__ int32_t* polynomial, bool inverse)
    {
        if (encCache && pqc_mlkem_encnoise::SkipRForward(
                            enc, reinterpret_cast<uintptr_t>(rBase), reinterpret_cast<uintptr_t>(polynomial), inverse))
            return;
        DeviceOperators::transform(polynomial, inverse);
    }
};
