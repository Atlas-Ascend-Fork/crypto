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
 * ML-KEM batch Decaps decrypt-stage device kernel.
 *
 * Input: batch copies of (sk || ct); output: per-request candidate messages and intermediates.
 * Follow-on pipeline: re-encaps (reuse the Encaps kernel) then mlkem_decaps_select for CCA selection.
 * Core mapping: GetBlockIdx stripes across the batch.
 */
/* 本翻译单元是设备 kernel，tiling 辅助函数需要 __aicore__。 */
#define MLKEM_KERNEL_TU 1
#include "mlkem_ascend950_batch_math_constants.hpp"
#include "kernel_operator.h"
#include <stddef.h>
#include "mlkem_flow_tiling.hpp"
#include "mlkem_ascend950_batch_ntt_coeff_tables.hpp"
#include "mlkem_ascend950_batch_poly_ntt.hpp"
#include "pqc_keccak_single.hpp"
#include "mlkem_ascend950_batch_basemul_vf.hpp"
#include "mlkem_ascend950_batch_poly_ntt_vf.hpp"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
#include "mlkem_codec_vf.hpp"
#include "mlkem_ascend950_batch_matrix_dot_vf.hpp"
#endif
#include "mlkem_device_core.hpp"

namespace {
using namespace pqc_mlkem_device;
using namespace pqc_mlkem_flow;
#include "mlkem_flow_device_ops.hpp"
#include "mlkem_fast_operators.hpp"
#include "mlkem_flow_kernel_setup.hpp"

__aicore__ inline int DecapsCompute(
    DeviceFastOperators& ops, __ubuf__ Workspace* w, PqcMlkemFlowTiling tiling, int operation, int pkBytes,
    GM_ADDR matrix, int request)
{
    MlKemBindRequestCaches(ops, matrix, tiling, operation, uint32_t(request));
    Engine<decltype(ops)> engine(w, tiling.parameterSet, ops);
    const int k = ops.matrixK;
    /* The batch hash-cache kernel is not part of this component. When the
     * host does not publish H(pk), compute it from the secret-key copy. */
    if (ops.cachedPkHash)
        ops.readHash(w->hash, ops.cachedPkHash);
    else
        hash(w->hash, 32, w->input + kInputSk + 384 * k, pkBytes, ops);
    // FIPS 203 Section 7.3 hash check. A mismatch is an input-check failure,
    // not implicit rejection. Decrypt still runs so the later re-encrypt
    // and mask-select stages stay on the same control-flow path.
    int code = ops.different(w->hash, w->input + kInputSk + 384 * k + pkBytes, 32) ? 2 : 0;
    engine.pke_decrypt(w->message, w->input + kInputCt, w->input + kInputSk);
    ops.copyWords(w->output, w->message, 32);
    ops.copyWords(w->output + 64, w->input + kInputSk + 384 * k, pkBytes);
    return code;
}

__aicore__ inline void DecapsProcessRequest(
    DeviceFastOperators& ops, __ubuf__ Workspace* w, AscendC::LocalTensor<uint8_t> ub,
    AscendC::LocalTensor<int32_t> statusUb, PqcMlkemFlowTiling tiling, GM_ADDR input, GM_ADDR output, GM_ADDR status,
    GM_ADDR matrix, int request, bool compact, int operation, int pkBytes, int skBytes, int ctBytes, int inputStride,
    int outputStride)
{
    using namespace pqc_mlkem_flow;
    AscendC::GlobalTensor<uint8_t> in, out;
    AscendC::GlobalTensor<int32_t> result;
    auto outputUb = ub[offsetof(Workspace, output)];
    MlKemOpenRequest(
        in, out, result, ub, statusUb, input, output, status, uint32_t(request), inputStride, outputStride, compact,
        operation, pkBytes, skBytes, ctBytes);
    int code = 3;
    if (tiling.parameterSet == 512 || tiling.parameterSet == 768 || tiling.parameterSet == 1024)
        code = DecapsCompute(ops, w, tiling, operation, pkBytes, matrix, request);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopy(out, outputUb, 32);
    AscendC::DataCopy(out[64], outputUb[64], pkBytes);
    AscendC::PipeBarrier<PIPE_ALL>();
    statusUb.SetValue(0, code);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopy(result, statusUb, 8);
    AscendC::PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void DecapsBindOperators(
    DeviceFastOperators& ops, AscendC::TPipe& pipe, AscendC::TBuf<AscendC::TPosition::VECCALC>& keccakBuf,
    AscendC::TBuf<AscendC::TPosition::VECCALC>& coefficientBuf, AscendC::TBuf<AscendC::TPosition::VECCALC>& baseBuf,
    AscendC::LocalTensor<uint8_t> ub, AscendC::LocalTensor<int32_t> statusUb,
    AscendC::TBuf<AscendC::TPosition::VECCALC>& hashInputBuf, AscendC::TBuf<AscendC::TPosition::VECCALC>& hashOutputBuf,
    AscendC::TBuf<AscendC::TPosition::VECCALC>& matrixLocalBuf, PqcMlkemFlowTiling tiling,
    AscendC::LocalTensor<int32_t> math, bool profile, bool coefficient, uint32_t& localWords)
{
    DeviceOperators baseOps = MlKemMakeBaseOperators(
        math, keccakBuf.Get<uint32_t>(), statusUb, coefficientBuf.Get<int32_t>(), ub, baseBuf.Get<int32_t>(), tiling,
        profile, coefficient);
    pipe.InitBuffer(hashInputBuf, 2048);
    pipe.InitBuffer(hashOutputBuf, 1024);
    localWords = 8;
    pipe.InitBuffer(matrixLocalBuf, localWords * 4);
    DeviceFastOperators bound{baseOps,
                              hashInputBuf.Get<uint8_t>(),
                              hashOutputBuf.Get<uint8_t>(),
                              (tiling.operation & 32768) != 0,
                              (tiling.operation & 65536) != 0,
                              (tiling.operation & 131072) != 0,
                              (tiling.operation & 262144) != 0};
    ops = bound;
    ops.baseReduction = (tiling.operation >> 23) & 3;
}

__aicore__ inline void DecapsInitPipe(
    AscendC::TPipe& pipe, AscendC::TBuf<AscendC::TPosition::VECCALC>& workBuf,
    AscendC::TBuf<AscendC::TPosition::VECCALC>& mathBuf, AscendC::TBuf<AscendC::TPosition::VECCALC>& keccakBuf,
    AscendC::TBuf<AscendC::TPosition::VECCALC>& statusBuf, AscendC::TBuf<AscendC::TPosition::VECCALC>& coefficientBuf,
    AscendC::TBuf<AscendC::TPosition::VECCALC>& baseBuf, uint32_t workBytes)
{
    pipe.InitBuffer(workBuf, workBytes);
    pipe.InitBuffer(mathBuf, 1024 * 8 * 4);
    pipe.InitBuffer(statusBuf, 32);
    pipe.InitBuffer(coefficientBuf, pqc_mlkem_coeff::kNttWords * 4);
    pipe.InitBuffer(baseBuf, 640 * 4);
    MlKemInitKeccakBuf(pipe, keccakBuf);
}

__aicore__ inline void DecapsReadFlags(
    PqcMlkemFlowTiling tiling, bool& profile, int& operation, bool& compact, int& pkBytes, int& skBytes, int& ctBytes,
    int& inputStride, int& outputStride, bool& coefficient)
{
    using namespace pqc_mlkem_flow;
    profile = (tiling.operation & 256) != 0;
    operation = tiling.operation & 255;
    compact = (tiling.operation & 1024) != 0;
    pkBytes = PublicKeyBytes(tiling.parameterSet);
    skBytes = SecretKeyBytes(tiling.parameterSet);
    ctBytes = CiphertextBytes(tiling.parameterSet);
    inputStride = compact ? InputStride(tiling.parameterSet, operation) : kBufferBytes;
    outputStride = InputStride(tiling.parameterSet, 1);
    coefficient = (tiling.operation & 512) != 0;
}
} // namespace

// Device entry: batch Decaps decrypt stage; typically followed by re-encaps + mlkem_decaps_select.
extern "C" __global__ __aicore__ void mlkem_decaps_decrypt(GM_ADDR input,
                                                           GM_ADDR output,
                                                           GM_ADDR nttTables,
                                                           GM_ADDR status,
                                                           PqcMlkemFlowTiling tiling
                                                           ,
                                                           GM_ADDR matrix
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (!MlKemKernelReady(tiling.batch))
        return;
    const int requestBlock = AscendC::GetBlockIdx();
    using namespace pqc_mlkem_flow;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> workBuf, mathBuf, keccakBuf, statusBuf,
        coefficientBuf, baseBuf;
    constexpr uint32_t workBytes = (sizeof(Workspace) + 31U) & ~31U;
    DecapsInitPipe(pipe, workBuf, mathBuf, keccakBuf, statusBuf, coefficientBuf, baseBuf, workBytes);
    auto ub = workBuf.Get<uint8_t>();
    auto* w = reinterpret_cast<__ubuf__ Workspace*>(ub.GetPhyAddr());
    auto math = mathBuf.Get<int32_t>();
    auto statusUb = statusBuf.Get<int32_t>();
    bool profile = false, compact = false, coefficient = false;
    int operation = 0, pkBytes = 0, skBytes = 0, ctBytes = 0, inputStride = 0, outputStride = 0;
    DecapsReadFlags(tiling, profile, operation, compact, pkBytes, skBytes, ctBytes, inputStride, outputStride, coefficient);
    DeviceFastOperators ops{};
    AscendC::TBuf<AscendC::TPosition::VECCALC> hashInputBuf, hashOutputBuf, matrixLocalBuf;
    uint32_t localWords = 0;
    DecapsBindOperators(
        ops, pipe, keccakBuf, coefficientBuf, baseBuf, ub, statusUb, hashInputBuf, hashOutputBuf, matrixLocalBuf, tiling,
        math, profile, coefficient, localWords);
    AscendC::GlobalTensor<int32_t> payload;
    payload.SetGlobalBuffer((__gm__ int32_t*) nttTables, pqc_mlkem_coeff::kWords);
    const bool cachedTables = (tiling.operation & 524288) != 0;
    MlKemFillBaseTables(ops, payload, cachedTables);
    MlKemFillNttTables(ops, nttTables, coefficient);
    MlKemFillKeccakTables(ops, nttTables, cachedTables);
    AscendC::PipeBarrier<PIPE_ALL>();
    for (int request = requestBlock; request < tiling.batch; request += tiling.blocks)
        DecapsProcessRequest(
            ops, w, ub, statusUb, tiling, input, output, status, matrix, request, compact, operation, pkBytes, skBytes,
            ctBytes, inputStride, outputStride);
    // No secret workspace crosses the launch boundary.
    MlKemWipeFlowWorkspace(
        ub, workBytes, math, keccakBuf.Get<uint32_t>(), matrixLocalBuf.Get<int32_t>(), localWords,
        hashInputBuf.Get<uint8_t>(), hashOutputBuf.Get<uint8_t>());
}
