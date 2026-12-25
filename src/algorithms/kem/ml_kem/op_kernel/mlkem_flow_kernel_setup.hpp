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
 * Shared table load, compact input copy, cache binding, and workspace wipe
 * for the Encaps/KeyGen main kernel and the Decaps decrypt kernel.
 */
#pragma once
// 本头文件里的步长和槽位常量定义在 pqc_mlkem_flow，包含方不一定已经引入该命名空间。
using namespace pqc_mlkem_flow;

template <class Ops>
__aicore__ inline void MlKemFillBaseTables(Ops& ops, AscendC::GlobalTensor<int32_t>& payload, bool cachedTables)
{
    if (!ops.vectorBase)
        return;
    if (cachedTables)
        AscendC::DataCopy(ops.baseTables, payload[pqc_mlkem_coeff::kBaseOffset], 640);
    else
        for (int i = 0; i < 128; ++i) {
            ops.baseTables.SetValue(i, 8 * i);
            ops.baseTables.SetValue(128 + i, 8 * i + 4);
            ops.baseTables.SetValue(256 + 2 * i, 4 * i);
            ops.baseTables.SetValue(257 + 2 * i, 4 * (128 + i));
            const int root = power(17, br7(i / 2) + 1);
            ops.baseTables.SetValue(512 + i, mod((i & 1 ? -root : root) * kMlKemMontgomeryR));
        }
}

template <class Ops>
__aicore__ inline void MlKemFillNttTables(
    Ops& ops, GM_ADDR nttTables, bool coefficient)
{
    if (coefficient) {
        AscendC::GlobalTensor<int32_t> lut;
        lut.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(nttTables), pqc_mlkem_coeff::kWords);
        AscendC::DataCopy(ops.coefficientTables, lut, pqc_mlkem_coeff::kNttWords);
    }
    if (!coefficient)
        for (int i = 0; i < 128; ++i)
            ops.roots.SetValue(i, mod(power(17, br7(i)) * kMlKemMontgomeryR)); // R=2^16 mod q
}

template <class Ops>
__aicore__ inline void MlKemFillKeccakTables(Ops& ops, GM_ADDR nttTables, bool cachedTables)
{
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    const uint32_t rcLo[24] = {1,      0x8082, 0x808a,     0x80008000, 0x808b,     0x80000001, 0x80008081, 0x8009,
                               0x8a,   0x88,   0x80008009, 0x8000000a, 0x8000808b, 0x8b,       0x8089,     0x8003,
                               0x8002, 0x80,   0x800a,     0x8000000a, 0x80008081, 0x8080,     0x80000001, 0x80008008};
    const uint32_t rcHi[24] = {0,          0,          0x80000000, 0x80000000, 0,          0,
                               0x80000000, 0x80000000, 0,          0,          0,          0,
                               0,          0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000,
                               0,          0x80000000, 0x80000000, 0x80000000, 0,          0x80000000};
    if (cachedTables) {
        AscendC::GlobalTensor<uint32_t> kg;
        kg.SetGlobalBuffer(
            (__gm__ uint32_t*)nttTables + pqc_mlkem_coeff::kKeccakOffset, ascend_pqc::kKeccakSingleTableWords);
        AscendC::DataCopy(ops.table, kg, ascend_pqc::kKeccakSingleTableWords);
    } else
        ascend_pqc::InitKeccakSingleTables(ops.table, rcLo, rcHi);
#else
    (void)ops;
    (void)nttTables;
    (void)cachedTables;
#endif
}

__aicore__ inline void MlKemCopyFlowInput(
    AscendC::LocalTensor<uint8_t> ub, AscendC::GlobalTensor<uint8_t>& in, bool compact, int operation, int pkBytes,
    int skBytes, int ctBytes)
{
    auto inputUb = ub[offsetof(Workspace, input)];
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
}

template <class Ops>
__aicore__ inline void MlKemBindRequestCaches(
    Ops& ops, GM_ADDR matrix, PqcMlkemFlowTiling tiling, int operation, uint32_t request)
{
    ops.matrix = (tiling.operation & 1048576) ? matrix + uint64_t(request) * MatrixStride(tiling.parameterSet) : nullptr;
    ops.matrixK = tiling.parameterSet == 512 ? 2 : tiling.parameterSet == 768 ? 3 : 4;
    ops.matrixLocal = nullptr;
    ops.noise = (tiling.operation & 2097152) ?
                    matrix + uint64_t(tiling.batch) * (MatrixStride(tiling.parameterSet) + 64) +
                        uint64_t(request) * ops.matrixK * 2048 :
                    nullptr;
    ops.noiseNtt = (tiling.operation & 4194304) != 0;
    ops.deferPkHash = (operation == 0) && (tiling.operation & 134217728);
    ops.cachedKeygenRho = nullptr;
    ops.cachedKeygenSigma = nullptr;
    if (operation == 0 && (tiling.operation & 268435456) && (tiling.operation & 2097152)) {
        ops.cachedKeygenRho =
            matrix + uint64_t(tiling.batch) * MatrixStride(tiling.parameterSet) + uint64_t(request) * 32;
        ops.cachedKeygenSigma = matrix + uint64_t(tiling.batch) * (MatrixStride(tiling.parameterSet) + 32) +
                                uint64_t(request) * 32;
    }
    ops.cachedPkHash =
        (tiling.operation & 33554432) ?
            matrix + uint64_t(tiling.batch) * MatrixStride(tiling.parameterSet) + uint64_t(request) * 32 :
            nullptr;
    ops.cachedFallback = (tiling.operation & 67108864) ?
                             matrix + uint64_t(tiling.batch) * (MatrixStride(tiling.parameterSet) + 32) +
                                 uint64_t(request) * 32 :
                             nullptr;
}

__aicore__ inline void MlKemInitKeccakBuf(AscendC::TPipe& pipe, AscendC::TBuf<AscendC::TPosition::VECCALC>& keccakBuf)
{
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    pipe.InitBuffer(keccakBuf, (ascend_pqc::kKeccakSingleTableWords + 64) * 4);
#else
    pipe.InitBuffer(keccakBuf, 256);
#endif
}

__aicore__ inline void MlKemWipeFlowWorkspace(
    AscendC::LocalTensor<uint8_t> ub, uint32_t workBytes, AscendC::LocalTensor<int32_t> math,
    AscendC::LocalTensor<uint32_t> keccak, AscendC::LocalTensor<int32_t> matrixLocal, uint32_t localWords,
    AscendC::LocalTensor<uint8_t> hashInput, AscendC::LocalTensor<uint8_t> hashOutput)
{
    AscendC::Duplicate(ub.ReinterpretCast<uint32_t>(), 0U, workBytes / 4);
    AscendC::Duplicate(math, 0, 1024 * 8);
    AscendC::Duplicate(keccak, 0U, 64);
    AscendC::Duplicate(matrixLocal, 0, localWords);
    AscendC::Duplicate(hashInput.ReinterpretCast<uint32_t>(), 0U, 512);
    AscendC::Duplicate(hashOutput.ReinterpretCast<uint32_t>(), 0U, 256);
    AscendC::PipeBarrier<PIPE_ALL>();
}

/** 绑定本请求的 GM 视图，并清空输出区与状态字。 */
__aicore__ inline void MlKemOpenRequest(
    AscendC::GlobalTensor<uint8_t>& in, AscendC::GlobalTensor<uint8_t>& out, AscendC::GlobalTensor<int32_t>& result,
    AscendC::LocalTensor<uint8_t> ub, AscendC::LocalTensor<int32_t> statusUb, GM_ADDR input, GM_ADDR output,
    GM_ADDR status, uint32_t request, int inputStride, int outputStride, bool compact, int operation, int pkBytes,
    int skBytes, int ctBytes)
{
    in.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(input) + request * inputStride, inputStride);
    out.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(output) + request * outputStride, outputStride);
    result.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(status) + request * 8, 8);
    AscendC::Duplicate(ub.ReinterpretCast<uint32_t>()[offsetof(Workspace, output) / 4], 0U, kBufferBytes / 4);
    MlKemCopyFlowInput(ub, in, compact, operation, pkBytes, skBytes, ctBytes);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::Duplicate(statusUb, 0, 8);
    AscendC::PipeBarrier<PIPE_ALL>();
}

/** 组装 Encaps/Decaps 共用的标量算子视图。coefficientTables 由调用方选择。 */
__aicore__ inline DeviceOperators MlKemMakeBaseOperators(
    AscendC::LocalTensor<int32_t> math, AscendC::LocalTensor<uint32_t> keccak,
    AscendC::LocalTensor<int32_t> statusUb, AscendC::LocalTensor<int32_t> coefficientTables,
    AscendC::LocalTensor<uint8_t> ub, AscendC::LocalTensor<int32_t> baseTables, PqcMlkemFlowTiling tiling, bool profile,
    bool coefficient)
{
    return DeviceOperators{{},
                           math,
                           math[256 * 8],
                           math[512 * 8],
                           math[768 * 8],
                           keccak,
                           keccak[64],
                           reinterpret_cast<__ubuf__ int32_t*>(statusUb.GetPhyAddr()),
                           profile,
                           coefficientTables,
                           coefficient,
                           ub.ReinterpretCast<int32_t>(),
                           (tiling.operation & 2048) != 0,
                           baseTables,
                           (tiling.operation & 4096) != 0,
                           (tiling.operation & 8192) != 0,
                           (tiling.operation & 16384) != 0};
}

/** AIV 入口：Cube 核直接返回；越界 block 也返回。返回 false 表示本核不再继续。 */
__aicore__ inline bool MlKemKernelReady(int batch)
{
    if ASCEND_IS_AIC {
        return false;
    }
    const int requestBlock = AscendC::GetBlockIdx();
    return requestBlock < batch;
}
