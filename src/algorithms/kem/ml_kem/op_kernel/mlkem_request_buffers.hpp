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
// Included with DeviceFastOperators in the device implementation namespace.
using namespace AscendC;
using namespace pqc_mlkem_flow;
struct KemRequestBuffers {
    GM_ADDR input;
    GM_ADDR output;
    GM_ADDR matrix;
    GM_ADDR status;
    PqcMlkemFlowTiling tiling;
    TPipe pipe;
    TBuf<TPosition::VECCALC> workBuf, mathBuf, keccakBuf, statusBuf, coefficientBuf, baseBuf;
    TBuf<TPosition::VECCALC> hashInputBuf, hashOutputBuf, matrixLocalBuf;
    static constexpr uint32_t workBytes = (sizeof(Workspace) + 31U) & ~31U;
    LocalTensor<uint8_t> ub;
    LocalTensor<int32_t> math, statusUb;
    GlobalTensor<uint8_t> out;
    GlobalTensor<int32_t> result, payload;
    __ubuf__ Workspace* w;
    bool profile, compact;
    int operation, pkBytes, inputStride, outputStride;
    uint32_t mk, tileRequests, localWords;
    __aicore__ inline DeviceFastOperators Init(bool encaps)
    {
        pipe.InitBuffer(workBuf, workBytes);
        pipe.InitBuffer(mathBuf, 1024 * 8 * 4 + (encaps ? pqc_mlkem_coeff::kNttWords * 4 : 0));
        pipe.InitBuffer(statusBuf, 32);
        if (!encaps)
            pipe.InitBuffer(coefficientBuf, pqc_mlkem_coeff::kNttWords * 4);
        pipe.InitBuffer(baseBuf, 640 * 4);
        pipe.InitBuffer(keccakBuf, (ascend_pqc::kKeccakSingleTableWords + 64) * 4);
        ub = workBuf.Get<uint8_t>();
        w = reinterpret_cast<__ubuf__ Workspace*>(ub.GetPhyAddr());
        math = mathBuf.Get<int32_t>();
        statusUb = statusBuf.Get<int32_t>();
        profile = (tiling.operation & 256) != 0;
        operation = tiling.operation & 255;
        compact = (tiling.operation & 1024) != 0;
        pkBytes = PublicKeyBytes(tiling.parameterSet);
        inputStride = compact ? InputStride(tiling.parameterSet, operation) : kBufferBytes;
        outputStride = encaps ? (compact ? OutputStride(tiling.parameterSet, operation) : kBufferBytes) :
                                InputStride(tiling.parameterSet, 1);
        auto coefficients = encaps ? math[8192] : coefficientBuf.Get<int32_t>();
        auto baseOps = MakeDeviceOperators(
            math, keccakBuf.Get<uint32_t>(), statusUb, ub, baseBuf.Get<int32_t>(), coefficients, tiling, profile);
        pipe.InitBuffer(hashInputBuf, 2048);
        pipe.InitBuffer(hashOutputBuf, 1024);
        mk = tiling.parameterSet == 512 ? 2 : tiling.parameterSet == 768 ? 3 : 4;
        tileRequests = 64 / (mk * mk);
        localWords = encaps ? tileRequests * mk * 256 : 8;
        pipe.InitBuffer(matrixLocalBuf, localWords * 4);
        DeviceFastOperators fastOps{
            baseOps,
            hashInputBuf.Get<uint8_t>(),
            hashOutputBuf.Get<uint8_t>(),
            (tiling.operation & 32768) != 0,
            (tiling.operation & 65536) != 0,
            (tiling.operation & 131072) != 0,
            (tiling.operation & 262144) != 0};
        fastOps.baseReduction = (tiling.operation >> 23) & 3;
        return fastOps;
    }
    __aicore__ inline void LoadTables(DeviceFastOperators& ops, GM_ADDR nttTables)
    {
        payload.SetGlobalBuffer((__gm__ int32_t*)nttTables, pqc_mlkem_coeff::kWords);
        const bool cachedTables = (tiling.operation & 524288) != 0;
        LoadDeviceTables(ops, nttTables, payload, cachedTables);
    }
    __aicore__ inline void PrepareRequest(uint32_t request)
    {
        GlobalTensor<uint8_t> in;
        in.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(input) + request * inputStride, inputStride);
        out.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(output) + request * outputStride, outputStride);
        result.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(status) + request * 8, 8);
        auto inputUb = ub[offsetof(Workspace, input)];
        AscendC::Duplicate(ub.ReinterpretCast<uint32_t>()[offsetof(Workspace, output) / 4], 0U, kBufferBytes / 4);
        LoadRequest(inputUb, in, statusUb, tiling);
    }
    __aicore__ inline void StoreStatus(int code)
    {
        statusUb.SetValue(0, code);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(result, statusUb, 8);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void Erase()
    {
        AscendC::Duplicate(ub.ReinterpretCast<uint32_t>(), 0U, workBytes / 4);
        AscendC::Duplicate(math, 0, 1024 * 8);
        AscendC::Duplicate(keccakBuf.Get<uint32_t>(), 0U, 64);
        AscendC::Duplicate(matrixLocalBuf.Get<int32_t>(), 0, localWords);
        AscendC::Duplicate(hashInputBuf.Get<uint32_t>(), 0U, 512);
        AscendC::Duplicate(hashOutputBuf.Get<uint32_t>(), 0U, 256);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
};
