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
    __aicore__ inline void multiply(
        __ubuf__ int32_t* acc, const __ubuf__ int32_t* a, const __ubuf__ int32_t* b, const __ubuf__ int32_t* baseRoots)
    {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
        if (vectorBase) {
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
            return;
        }
#endif
        muladd(acc, a, b, baseRoots);
    }
    __aicore__ inline void transformDirect(__ubuf__ int32_t* a, bool inverse)
    {
        // Workspace polynomials are 32-byte aligned and can be transformed in place.
        const uint32_t offset =
            (reinterpret_cast<uintptr_t>(a) - reinterpret_cast<uintptr_t>(workspace.GetPhyAddr())) / sizeof(int32_t);
        auto polynomial = workspace[offset];
        AscendC::PipeBarrier<PIPE_ALL>();
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
        if (fusedNtt) {
            ascend_pqc::MlKemNttVF(a, (__ubuf__ int32_t*)coefficientTables.GetPhyAddr(), inverse);
        } else
#endif
        {
            ascend_pqc::MlKemCoefficientNtt(polynomial, data[1024], temp, scratch, coefficientTables, inverse);
            ascend_pqc::MlKemBarrett(polynomial, polynomial, scratch, 256);
            ascend_pqc::CanonicalizeSigned(polynomial, scratch, temp, 3329, 256);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void transformInterleaved(__ubuf__ int32_t* a, bool inverse)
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
    }
    __aicore__ inline void transform(__ubuf__ int32_t* a, bool inverse)
    {
        const int64_t begin = profile ? AscendC::GetSystemCycle() : 0;
        if (!coefficient) {
            transformInterleaved(a, inverse);
        } else if (direct) {
            transformDirect(a, inverse);
        } else {
            // Scalar core uses UB pointers; copy to the aligned math tensor.
            for (int i = 0; i < 256; ++i)
                data.SetValue(i, a[i]);
            AscendC::PipeBarrier<PIPE_ALL>();
            ascend_pqc::MlKemCoefficientNtt(data, data[1024], temp, scratch, coefficientTables, inverse);
            AscendC::PipeBarrier<PIPE_ALL>();
            for (int i = 0; i < 256; ++i)
                a[i] = mod(data.GetValue(i));
        }
        if (profile) {
            counters[inverse ? 4 : 3] += int32_t(AscendC::GetSystemCycle() - begin);
            ++counters[inverse ? 7 : 6];
        }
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

__aicore__ inline DeviceOperators MakeDeviceOperators(
    AscendC::LocalTensor<int32_t> math, AscendC::LocalTensor<uint32_t> keccak, AscendC::LocalTensor<int32_t> statusUb,
    AscendC::LocalTensor<uint8_t> ub, AscendC::LocalTensor<int32_t> base, AscendC::LocalTensor<int32_t> coefficients,
    const PqcMlkemFlowTiling& tiling, bool profile)
{
    const bool coefficient = (tiling.operation & 512) != 0;
    return {
        {},
        math,
        math[256 * 8],
        math[512 * 8],
        math[768 * 8],
        keccak,
        keccak[64],
        reinterpret_cast<__ubuf__ int32_t*>(statusUb.GetPhyAddr()),
        profile,
        coefficients,
        coefficient,
        ub.ReinterpretCast<int32_t>(),
        (tiling.operation & 2048) != 0,
        base,
        (tiling.operation & 4096) != 0,
        (tiling.operation & 8192) != 0,
        (tiling.operation & 16384) != 0};
}

__aicore__ inline void LoadDeviceTables(
    DeviceOperators& ops, GM_ADDR nttTables, AscendC::GlobalTensor<int32_t>& payload, bool cachedTables)
{
    if (ops.vectorBase) {
#ifdef PQC_MLKEM_USE_FAST_VF
        if (cachedTables)
            AscendC::DataCopy(ops.baseTables, payload[pqc_mlkem_coeff::kBaseOffset], 640);
        else
#endif
            for (int i = 0; i < 128; ++i) {
                ops.baseTables.SetValue(i, 8 * i);
                ops.baseTables.SetValue(128 + i, 8 * i + 4);
                ops.baseTables.SetValue(256 + 2 * i, 4 * i);
                ops.baseTables.SetValue(257 + 2 * i, 4 * (128 + i));
                const int root = power(17, br7(i / 2) + 1);
                ops.baseTables.SetValue(512 + i, mod((i & 1 ? -root : root) * 2285));
            }
    }
    if (ops.coefficient) {
        AscendC::GlobalTensor<int32_t> lut;
        lut.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(nttTables), pqc_mlkem_coeff::kWords);
        AscendC::DataCopy(ops.coefficientTables, lut, pqc_mlkem_coeff::kNttWords);
    }
    if (!ops.coefficient)
        for (int i = 0; i < 128; ++i)
            ops.roots.SetValue(i, mod(power(17, br7(i)) * 2285)); // R=2^16 mod q
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    const uint32_t rcLo[24] = {1,      0x8082, 0x808a,     0x80008000, 0x808b,     0x80000001, 0x80008081, 0x8009,
                               0x8a,   0x88,   0x80008009, 0x8000000a, 0x8000808b, 0x8b,       0x8089,     0x8003,
                               0x8002, 0x80,   0x800a,     0x8000000a, 0x80008081, 0x8080,     0x80000001, 0x80008008};
    const uint32_t rcHi[24] = {0,          0,          0x80000000, 0x80000000, 0,          0,
                               0x80000000, 0x80000000, 0,          0,          0,          0,
                               0,          0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000,
                               0,          0x80000000, 0x80000000, 0x80000000, 0,          0x80000000};
#ifdef PQC_MLKEM_USE_FAST_VF
    if (cachedTables) {
        AscendC::GlobalTensor<uint32_t> kg;
        kg.SetGlobalBuffer(
            (__gm__ uint32_t*)nttTables + pqc_mlkem_coeff::kKeccakOffset, ascend_pqc::kKeccakSingleTableWords);
        AscendC::DataCopy(ops.table, kg, ascend_pqc::kKeccakSingleTableWords);
    } else
#endif
        ascend_pqc::InitKeccakSingleTables(ops.table, rcLo, rcHi);
#endif
    AscendC::PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void LoadRequest(
    AscendC::LocalTensor<uint8_t> inputUb, AscendC::GlobalTensor<uint8_t>& in, AscendC::LocalTensor<int32_t> statusUb,
    const PqcMlkemFlowTiling& tiling)
{
    using namespace pqc_mlkem_flow;
    const int operation = tiling.operation & 255;
    const bool compact = (tiling.operation & 1024) != 0;
    const int pkBytes = PublicKeyBytes(tiling.parameterSet);
    const int skBytes = SecretKeyBytes(tiling.parameterSet);
    const int ctBytes = CiphertextBytes(tiling.parameterSet);
    if (!compact)
        AscendC::DataCopy(inputUb, in, kBufferBytes);
    else if (operation == 0)
        AscendC::DataCopy(inputUb[kInputCoins], in, 64);
    else if (operation == 1) {
        AscendC::DataCopy(inputUb[kInputCoins], in, 32);
        AscendC::DataCopy(inputUb[kInputPk], in[64], pkBytes);
    } else {
        AscendC::DataCopy(inputUb[kInputSk], in, skBytes);
        AscendC::DataCopy(inputUb[kInputCt], in[skBytes], ctBytes);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::Duplicate(statusUb, 0, 8);
    AscendC::PipeBarrier<PIPE_ALL>();
}
