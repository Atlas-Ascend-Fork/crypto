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
 * ML-KEM Encaps (and isomorphic KeyGen fast path) device entry: AIV-only batch kernel.
 *
 * Role: stripe-parallel Encaps arithmetic (NTT/basemul/codec) over tiling.batch independent requests.
 * Inputs: GM input/output/nttTables/status + PqcMlkemFlowTiling;
 *       the fast path also takes matrix / encCache / noise tiling.
 * Core mapping: requestBlock = GetBlockIdx(); walk the batch with stride blocks*tileRequests.
 * Note: this is the canonical encaps/keygen/decaps main kernel after duplicate copies were merged.
 */
// Isolated Encaps-only entry: exact original arithmetic plus bounded caches.
/* 本翻译单元是设备 kernel，tiling 辅助函数需要 __aicore__。 */
#define MLKEM_KERNEL_TU 1
#include "mlkem_ascend950_batch_math_constants.hpp"
#include "kernel_operator.h"
#include <stddef.h>
#include "mlkem_encaps_noise_tiling.hpp"
#include "mlkem_flow_tiling.hpp"
#include "mlkem_ascend950_batch_ntt_coeff_tables.hpp"
#include "mlkem_ascend950_batch_poly_ntt.hpp"
#include "pqc_keccak_single.hpp"
#include "mlkem_ascend950_batch_basemul_vf.hpp"
#include "mlkem_ascend950_batch_poly_ntt_vf.hpp"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
#include "mlkem_codec_vf.hpp"
#include "mlkem_matrix_consume.hpp"
#include "mlkem_ascend950_batch_matrix_dot_vf.hpp"
#endif
#include "mlkem_encaps_vdot_core.hpp"

namespace {
using namespace pqc_mlkem_device;
using namespace pqc_mlkem_flow;
#include "mlkem_flow_device_ops.hpp"
// Order is fixed: DeviceFastOperators first, then DeviceEncapsOperators (do not let clang-format reorder).
#include "mlkem_fast_operators.hpp"
#include "mlkem_encaps_vdot_operators.hpp"
#include "mlkem_flow_kernel_setup.hpp"

__aicore__ inline bool EncapsPathValid(PqcMlkemFlowTiling tiling, int operation, bool compact, bool encValid)
{
    return (operation == 0 || operation == 1 || encValid) &&
           (tiling.parameterSet == 512 || tiling.parameterSet == 768 || tiling.parameterSet == 1024);
}

__aicore__ inline int EncapsCompute(
    DeviceEncapsOperators& ops, __ubuf__ Workspace* w, PqcMlkemFlowTiling tiling, int operation, int pkBytes,
    GM_ADDR matrix, GM_ADDR encCache, AscendC::LocalTensor<int32_t> matrixLocal, uint32_t request, uint32_t tile,
    uint32_t mk)
{
    ops.request = uint32_t(request);
    MlKemBindRequestCaches(ops, matrix, tiling, operation, request);
    ops.rowProducts = encCache == nullptr ? nullptr :
        (__ubuf__ int32_t*)matrixLocal[(request - tile) * mk * 256].GetPhyAddr();
    Engine<decltype(ops)> engine(w, tiling.parameterSet, ops);
    if (operation == 0)
        return engine.keygen(w->output + kOutputPk, w->output + kOutputSk, w->input + kInputCoins);
    if (operation == 1) {
        if (tiling.operation & 1073741824) {
            hash(w->hash, 32, w->input + kInputPk, pkBytes, ops);
            hash2(w->kr, 64, w->input + kInputCoins, 32, w->hash, 32, 72, 6, ops);
            engine.pke_encrypt(w->output + kOutputCt, w->input + kInputPk, w->input + kInputCoins, w->kr + 32);
            ops.copyBytes(w->output + kOutputSs, w->kr, 32);
            return 0;
        }
        return engine.encaps(w->output + kOutputCt, w->output + kOutputSs, w->input + kInputPk, w->input + kInputCoins);
    }
    return 3;
}

__aicore__ inline void EncapsStoreOutput(
    AscendC::GlobalTensor<uint8_t>& out, AscendC::LocalTensor<uint8_t> outputUb, bool compact, int operation,
    int pkBytes, int skBytes, int ctBytes)
{
    if (!compact)
        AscendC::DataCopy(out, outputUb, kBufferBytes);
    else if (operation == 0) {
        AscendC::DataCopy(out, outputUb[kOutputPk], pkBytes);
        AscendC::DataCopy(out[pkBytes], outputUb[kOutputSk], skBytes);
    } else if (operation == 1) {
        AscendC::DataCopy(out, outputUb[kOutputCt], ctBytes);
        AscendC::DataCopy(out[ctBytes], outputUb[kOutputSs], 32);
    } else
        AscendC::DataCopy(out, outputUb[kOutputSs], 32);
}

__aicore__ inline void EncapsProcessRequest(
    DeviceEncapsOperators& ops, __ubuf__ Workspace* w, AscendC::LocalTensor<uint8_t> ub,
    AscendC::LocalTensor<int32_t> statusUb, PqcMlkemFlowTiling tiling, GM_ADDR input, GM_ADDR output, GM_ADDR status,
    GM_ADDR matrix, GM_ADDR encCache, AscendC::LocalTensor<int32_t> matrixLocal, uint32_t request, uint32_t tile,
    uint32_t mk, bool compact, int operation, bool profile, bool encValid, int pkBytes, int skBytes, int ctBytes,
    int inputStride, int outputStride)
{
    using namespace pqc_mlkem_flow;
    AscendC::GlobalTensor<uint8_t> in, out;
    AscendC::GlobalTensor<int32_t> result;
    auto outputUb = ub[offsetof(Workspace, output)];
    MlKemOpenRequest(
        in, out, result, ub, statusUb, input, output, status, request, inputStride, outputStride, compact, operation,
        pkBytes, skBytes, ctBytes);
    int64_t begin = profile ? AscendC::GetSystemCycle() : 0;
    int code = 3;
    if (EncapsPathValid(tiling, operation, compact, encValid))
        code = EncapsCompute(ops, w, tiling, operation, pkBytes, matrix, encCache, matrixLocal, request, tile, mk);
    AscendC::PipeBarrier<PIPE_ALL>();
    if (profile)
        statusUb.SetValue(1, int32_t(AscendC::GetSystemCycle() - begin));
    EncapsStoreOutput(out, outputUb, compact, operation, pkBytes, skBytes, ctBytes);
    AscendC::PipeBarrier<PIPE_ALL>();
    statusUb.SetValue(0, code);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopy(result, statusUb, 8);
    AscendC::PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void EncapsBindOperators(
    DeviceEncapsOperators& ops, AscendC::TPipe& pipe, AscendC::TBuf<AscendC::TPosition::VECCALC>& mathBuf,
    AscendC::TBuf<AscendC::TPosition::VECCALC>& keccakBuf, AscendC::TBuf<AscendC::TPosition::VECCALC>& baseBuf,
    AscendC::LocalTensor<uint8_t> ub, AscendC::LocalTensor<int32_t> statusUb,
    AscendC::TBuf<AscendC::TPosition::VECCALC>& hashInputBuf, AscendC::TBuf<AscendC::TPosition::VECCALC>& hashOutputBuf,
    AscendC::TBuf<AscendC::TPosition::VECCALC>& matrixLocalBuf, PqcMlkemFlowTiling tiling,
    AscendC::LocalTensor<int32_t> math, bool profile, bool coefficient, GM_ADDR encCache,
    PqcMlkemEncapsNoiseTiling encTiling, __ubuf__ Workspace* w, bool compact, int operation, uint32_t& mk,
    uint32_t& tileRequests, uint32_t& localWords, bool& encValid)
{
    using namespace pqc_mlkem_flow;
    DeviceOperators baseOps = MlKemMakeBaseOperators(
        math, keccakBuf.Get<uint32_t>(), statusUb, mathBuf.Get<int32_t>()[8192], ub, baseBuf.Get<int32_t>(), tiling,
        profile, coefficient);
    pipe.InitBuffer(hashInputBuf, 2048);
    pipe.InitBuffer(hashOutputBuf, 1024);
    mk = tiling.parameterSet == 512 ? 2 : tiling.parameterSet == 768 ? 3 : 4;
    tileRequests = 64 / (mk * mk);
    localWords = tileRequests * mk * 256;
    pipe.InitBuffer(matrixLocalBuf, localWords * 4);
    DeviceFastOperators fastOps{
        baseOps,
        hashInputBuf.Get<uint8_t>(),
        hashOutputBuf.Get<uint8_t>(),
        (tiling.operation & 32768) != 0,
        (tiling.operation & 65536) != 0,
        (tiling.operation & 131072) != 0,
        (tiling.operation & 262144) != 0};
    static_cast<DeviceFastOperators&>(ops) = fastOps;
    ops.encCache = encCache;
    ops.enc = encTiling;
    ops.rBase = w->r[0];
    encValid = pqc_mlkem_encnoise::Valid(encTiling) && encTiling.parameter == uint32_t(tiling.parameterSet) &&
               encTiling.batch == uint32_t(tiling.batch) && encTiling.blocks == uint32_t(tiling.blocks) &&
               operation == 1 && compact && (tiling.operation & 1048576) &&
               !(tiling.operation & (2097152 | 4194304));
    ops.baseReduction = (tiling.operation >> 23) & 3;
}

__aicore__ inline void EncapsRunTiles(
    DeviceEncapsOperators& ops, AscendC::TPipe& pipe, __ubuf__ Workspace* w, AscendC::LocalTensor<uint8_t> ub,
    AscendC::LocalTensor<int32_t> statusUb, PqcMlkemFlowTiling tiling, GM_ADDR input, GM_ADDR output, GM_ADDR status,
    GM_ADDR nttTables, GM_ADDR matrix, GM_ADDR encCache, AscendC::TBuf<AscendC::TPosition::VECCALC>& mathBuf,
    AscendC::TBuf<AscendC::TPosition::VECCALC>& matrixLocalBuf, int requestBlock, uint32_t tileRequests, uint32_t mk,
    bool compact, int operation, bool profile, bool encValid, int pkBytes, int skBytes, int ctBytes, int inputStride,
    int outputStride)
{
    AscendC::GlobalTensor<int32_t> payload;
    payload.SetGlobalBuffer((__gm__ int32_t*)nttTables, pqc_mlkem_coeff::kWords);
    const bool cachedTables = (tiling.operation & 524288) != 0;
    const bool coefficient = (tiling.operation & 512) != 0;
    MlKemFillBaseTables(ops, payload, cachedTables);
    MlKemFillNttTables(ops, nttTables, coefficient);
    MlKemFillKeccakTables(ops, nttTables, cachedTables);
    AscendC::PipeBarrier<PIPE_ALL>();
    ascend_pqc::KemMatrixConsume consume;
    consume.Init(pipe);
    for (uint32_t tile = requestBlock * tileRequests; tile < uint32_t(tiling.batch);
         tile += tiling.blocks * tileRequests) {
        const uint32_t tileCount =
            uint32_t(tiling.batch) - tile < tileRequests ? uint32_t(tiling.batch) - tile : tileRequests;
        if (encCache != nullptr) {
            consume.Expand(
                input, encCache, ops.enc, tile, tileCount, mathBuf.Get<uint32_t>(), matrixLocalBuf.Get<int32_t>(),
                ub.ReinterpretCast<int32_t>()[offsetof(Workspace, r) / 4], ops.baseTables);
        }
        AscendC::DataCopy(ops.coefficientTables, payload, pqc_mlkem_coeff::kNttWords);
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t request = tile; request < tile + tileCount; ++request)
            EncapsProcessRequest(
                ops, w, ub, statusUb, tiling, input, output, status, matrix, encCache, matrixLocalBuf.Get<int32_t>(),
                request, tile, mk, compact, operation, profile, encValid, pkBytes, skBytes, ctBytes, inputStride,
                outputStride);
    }
    consume.Erase();
}
} // namespace

// Device entry: mlkem_encaps_noise_main; core mapping and parameters are in the file header and tiling.
extern "C" __global__ __aicore__ void mlkem_encaps_noise_main(
    GM_ADDR input, GM_ADDR output, GM_ADDR nttTables, GM_ADDR status, PqcMlkemFlowTiling tiling
    ,
    GM_ADDR matrix, GM_ADDR encCache, PqcMlkemEncapsNoiseTiling encTiling
)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (!MlKemKernelReady(tiling.batch))
        return;
    const int requestBlock = AscendC::GetBlockIdx();
    using namespace pqc_mlkem_flow;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> workBuf, mathBuf, keccakBuf, statusBuf, coefficientBuf, baseBuf;
    constexpr uint32_t workBytes = (sizeof(Workspace) + 31U) & ~31U;
    pipe.InitBuffer(workBuf, workBytes);
    pipe.InitBuffer(mathBuf, 1024 * 8 * 4 + pqc_mlkem_coeff::kNttWords * 4);
    pipe.InitBuffer(statusBuf, 32);
    // The sampled matrix aliases the arithmetic/table storage between tile phases.
    pipe.InitBuffer(baseBuf, 640 * 4);
    MlKemInitKeccakBuf(pipe, keccakBuf);
    auto ub = workBuf.Get<uint8_t>();
    auto* w = reinterpret_cast<__ubuf__ Workspace*>(ub.GetPhyAddr());
    auto math = mathBuf.Get<int32_t>();
    auto statusUb = statusBuf.Get<int32_t>();
    const bool profile = (tiling.operation & 256) != 0;
    const int operation = tiling.operation & 255;
    const bool compact = (tiling.operation & 1024) != 0;
    const int pkBytes = PublicKeyBytes(tiling.parameterSet), skBytes = SecretKeyBytes(tiling.parameterSet),
              ctBytes = CiphertextBytes(tiling.parameterSet);
    const int inputStride = compact ? InputStride(tiling.parameterSet, operation) : kBufferBytes;
    const int outputStride = compact ? OutputStride(tiling.parameterSet, operation) : kBufferBytes;
    const bool coefficient = (tiling.operation & 512) != 0;
    DeviceEncapsOperators ops{};
    AscendC::TBuf<AscendC::TPosition::VECCALC> hashInputBuf, hashOutputBuf, matrixLocalBuf;
    uint32_t mk = 0, tileRequests = 0, localWords = 0;
    bool encValid = false;
    EncapsBindOperators(
        ops, pipe, mathBuf, keccakBuf, baseBuf, ub, statusUb, hashInputBuf, hashOutputBuf, matrixLocalBuf, tiling, math,
        profile, coefficient, encCache, encTiling, w, compact, operation, mk, tileRequests, localWords, encValid);
    EncapsRunTiles(
        ops, pipe, w, ub, statusUb, tiling, input, output, status, nttTables, matrix, encCache, mathBuf, matrixLocalBuf,
        requestBlock, tileRequests, mk, compact, operation, profile, encValid, pkBytes, skBytes, ctBytes, inputStride,
        outputStride);
    // No secret workspace crosses the launch boundary.
    MlKemWipeFlowWorkspace(
        ub, workBytes, math, keccakBuf.Get<uint32_t>(), matrixLocalBuf.Get<int32_t>(), localWords,
        hashInputBuf.Get<uint8_t>(), hashOutputBuf.Get<uint8_t>());
}
