/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Isolated Encaps-only entry: exact original arithmetic plus bounded caches.
#define PQC_MLKEM_FAST_KERNEL 1
#define PQC_MLKEM_DYNAMIC_BASE 0
#define PQC_MLKEM_BASE_REDUCTION 0
#include "kernel_operator.h"
#include <stddef.h>
#define PQC_ENCAPS_FN __aicore__ inline
#include "../../op_host/mlkem_encaps_noise_tiling.hpp"
#define PQC_MLKEM_TILING_FN __aicore__ inline
#include "../../op_host/mlkem_flow_tiling.hpp"
#include "../../op_host/mlkem_coefficient_tables.hpp"
#include "../../../../../math/pqc/op_kernel/mlkem_ntt.hpp"
#include "../../../../../primitives/keccak/op_kernel/pqc/keccak_single.hpp"
#include "../../../../../math/pqc/op_kernel/mlkem_basemul_vf.hpp"
#include "../../../../../math/pqc/op_kernel/common/mlkem_ntt_vf.hpp"
#ifndef PQC_MLKEM_KEYGEN_HASH_PIPELINE
#define PQC_MLKEM_KEYGEN_HASH_PIPELINE 0
#endif
#if defined(PQC_MLKEM_FAST_KERNEL) && defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
#define PQC_MLKEM_USE_FAST_VF 1
#include "../mlkem_codec_vf.hpp"
#include "../mlkem_matrix_consume.hpp"
#if PQC_MLKEM_FUSED_DOT
#include "../mlkem_matrix_dot_vf.hpp"
#endif
#endif
#define PQC_MLKEM_FN __aicore__ inline
#define PQC_MLKEM_MEM __ubuf__
#include "../mlkem_device_core.hpp"

namespace {
using namespace pqc_mlkem_device;
#include "../mlkem_device_operators.hpp"
#ifdef PQC_MLKEM_USE_FAST_VF
#include "../mlkem_fast_operators.hpp"
#include "../mlkem_encaps_vdot_operators.hpp"

__aicore__ inline bool ValidEncapsulation(const PqcMlkemFlowTiling& flow, const PqcMlkemEncapsNoiseTiling& noise)
{
    return pqc_mlkem_encnoise::Valid(noise) && noise.parameter == uint32_t(flow.parameterSet) &&
           noise.batch == uint32_t(flow.batch) && noise.blocks == uint32_t(flow.blocks) &&
           (flow.operation & 255) == 1 && (flow.operation & 1024) && (flow.operation & 1048576) &&
           (flow.operation & 33554432) && !(flow.operation & (2097152 | 4194304));
}

__aicore__ inline int RunEncapsulation(
    __ubuf__ Workspace* w, DeviceEncapsOperators& ops, const PqcMlkemFlowTiling& tiling)
{
    using namespace pqc_mlkem_flow;
    Engine<DeviceEncapsOperators> engine(w, tiling.parameterSet, ops);
#if PQC_MLKEM_REENCRYPT
    if (tiling.operation & 1073741824) {
        hash(w->hash, 32, w->input + kInputPk, PublicKeyBytes(tiling.parameterSet), ops);
        hash2(w->kr, 64, w->input + kInputCoins, 32, w->hash, 32, 72, 6, ops);
        engine.pke_encrypt(w->output + kOutputCt, w->input + kInputPk, w->input + kInputCoins, w->kr + 32);
        ops.copyBytes(w->output + kOutputSs, w->kr, 32);
        return 0;
    }
#endif
    return engine.encaps(w->output + kOutputCt, w->output + kOutputSs, w->input + kInputPk, w->input + kInputCoins);
}
#include "../mlkem_request_buffers.hpp"
struct KemEncapsulation : KemRequestBuffers {
    GM_ADDR encCache;
    PqcMlkemEncapsNoiseTiling encTiling;
    bool encValid;
    __aicore__ inline void StoreOutput()
    {
        auto outputUb = ub[offsetof(Workspace, output)];
        const int skBytes = SecretKeyBytes(tiling.parameterSet), ctBytes = CiphertextBytes(tiling.parameterSet);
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
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void ProcessRequest(DeviceEncapsOperators& ops, uint32_t tile, uint32_t request)
    {
        PrepareRequest(request);
        int64_t begin = profile ? AscendC::GetSystemCycle() : 0;
        int code = 3;
        if (encValid) {
            ops.request = uint32_t(request);
#ifdef PQC_MLKEM_USE_FAST_VF
            BindRequestCache(ops, matrix, tiling, request);
#if PQC_MLKEM_FUSED_DOT
            ops.rowProducts =
                (__ubuf__ int32_t*)matrixLocalBuf.Get<int32_t>()[(request - tile) * mk * 256].GetPhyAddr();
#endif
#endif
            code = RunEncapsulation(w, ops, tiling);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        if (profile)
            statusUb.SetValue(1, int32_t(AscendC::GetSystemCycle() - begin));
        StoreOutput();
        StoreStatus(code);
    }
    __aicore__ inline void Run(GM_ADDR nttTables, int requestBlock)
    {
        DeviceEncapsOperators ops{};
        static_cast<DeviceFastOperators&>(ops) = Init(true);
        ops.encCache = encCache;
        ops.enc = encTiling;
        ops.rBase = w->r[0];
        encValid = ValidEncapsulation(tiling, encTiling);
        LoadTables(ops, nttTables);
        ascend_pqc::KemMatrixConsume consume;
        consume.Init(pipe);
        for (uint32_t tile = requestBlock * tileRequests; tile < uint32_t(tiling.batch);
             tile += tiling.blocks * tileRequests) {
            const uint32_t tileCount =
                uint32_t(tiling.batch) - tile < tileRequests ? uint32_t(tiling.batch) - tile : tileRequests;
            consume.Expand(
                input, encCache, encTiling, tile, tileCount, mathBuf.Get<uint32_t>(), matrixLocalBuf.Get<int32_t>(),
                ub.ReinterpretCast<int32_t>()[offsetof(Workspace, r) / 4], ops.baseTables);
            AscendC::DataCopy(ops.coefficientTables, payload, pqc_mlkem_coeff::kNttWords);
            AscendC::PipeBarrier<PIPE_ALL>();
            for (uint32_t request = tile; request < tile + tileCount; ++request) {
                ProcessRequest(ops, tile, request);
            }
        }
        consume.Erase();
        Erase();
    }
};
#endif
} // namespace

extern "C" __global__ __aicore__ void mlkem_encaps_noise_main(
    GM_ADDR input, GM_ADDR output, GM_ADDR nttTables, GM_ADDR status, PqcMlkemFlowTiling tiling
#ifdef PQC_MLKEM_FAST_KERNEL
    ,
    GM_ADDR matrix, GM_ADDR encCache, PqcMlkemEncapsNoiseTiling encTiling
#endif
)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef PQC_MLKEM_USE_FAST_VF
    if ASCEND_IS_AIV {
        const int requestBlock = AscendC::GetBlockIdx();
        if (requestBlock >= tiling.batch)
            return;
        KemEncapsulation kernel;
        kernel.input = input;
        kernel.output = output;
        kernel.status = status;
        kernel.matrix = matrix;
        kernel.tiling = tiling;
        kernel.encCache = encCache;
        kernel.encTiling = encTiling;
        kernel.Run(nttTables, requestBlock);
    }
#endif
}
