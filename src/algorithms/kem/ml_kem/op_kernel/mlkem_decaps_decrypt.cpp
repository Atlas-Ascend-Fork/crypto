/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#define PQC_MLKEM_FAST_KERNEL 1
#include "kernel_operator.h"
#include <stddef.h>
#define PQC_MLKEM_TILING_FN __aicore__ inline
#include "../op_host/mlkem_flow_tiling.hpp"
#include "../op_host/mlkem_coefficient_tables.hpp"
#include "../../../../math/pqc/op_kernel/mlkem_ntt.hpp"
#include "../../../../primitives/keccak/op_kernel/pqc/keccak_single.hpp"
#include "../../../../math/pqc/op_kernel/mlkem_basemul_vf.hpp"
#include "../../../../math/pqc/op_kernel/common/mlkem_ntt_vf.hpp"
#ifndef PQC_MLKEM_KEYGEN_HASH_PIPELINE
#define PQC_MLKEM_KEYGEN_HASH_PIPELINE 0
#endif
#if defined(PQC_MLKEM_FAST_KERNEL) && defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
#define PQC_MLKEM_USE_FAST_VF 1
#include "mlkem_codec_vf.hpp"
#if PQC_MLKEM_FUSED_DOT
#include "mlkem_matrix_dot_vf.hpp"
#endif
#endif
#define PQC_MLKEM_FN __aicore__ inline
#define PQC_MLKEM_MEM __ubuf__
#include "mlkem_device_core.hpp"

namespace {
using namespace pqc_mlkem_device;
#include "mlkem_device_operators.hpp"
#ifdef PQC_MLKEM_USE_FAST_VF
#include "mlkem_fast_operators.hpp"
#include "mlkem_request_buffers.hpp"
struct KemDecryption : KemRequestBuffers {
    __aicore__ inline void Decrypt(DeviceFastOperators& ops, int request)
    {
        PrepareRequest(request);
        auto outputUb = ub[offsetof(Workspace, output)];
        int code = 3;
        if (tiling.parameterSet == 512 || tiling.parameterSet == 768 || tiling.parameterSet == 1024) {
#ifdef PQC_MLKEM_USE_FAST_VF
            BindRequestCache(ops, matrix, tiling, request);
#endif
            Engine<DeviceFastOperators> engine(w, tiling.parameterSet, ops);
            ops.readHash(w->hash, ops.cachedPkHash);
            const int k = ops.matrixK;
            code = ops.different(w->hash, w->input + kInputSk + 384 * k + pkBytes, 32) ? 2 : 0;
            // The CCA check is preserved in the final stage. Decrypt every item;
            // invalid key status remains separate from the re-encryption status.
            engine.pke_decrypt(w->message, w->input + kInputCt, w->input + kInputSk);
            ops.copyWords(w->output, w->message, 32);
            ops.copyWords(w->output + 64, w->input + kInputSk + 384 * k, pkBytes);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(out, outputUb, 32);
        AscendC::DataCopy(out[64], outputUb[64], pkBytes);

        AscendC::PipeBarrier<PIPE_ALL>();
        StoreStatus(code);
    }
    __aicore__ inline void Run(GM_ADDR nttTables, int requestBlock)
    {
        auto ops = Init(false);
        LoadTables(ops, nttTables);
        for (int request = requestBlock; request < tiling.batch; request += tiling.blocks) {
            Decrypt(ops, request);
        }
        Erase();
    }
};
#endif
} // namespace

extern "C" __global__ __aicore__ void mlkem_decaps_decrypt(
    GM_ADDR input, GM_ADDR output, GM_ADDR nttTables, GM_ADDR status, PqcMlkemFlowTiling tiling
#ifdef PQC_MLKEM_FAST_KERNEL
    ,
    GM_ADDR matrix
#endif
)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef PQC_MLKEM_USE_FAST_VF
    if ASCEND_IS_AIC {
        return;
    }
    const int requestBlock = AscendC::GetBlockIdx();
    if (requestBlock >= tiling.batch)
        return;
    KemDecryption kernel;
    kernel.input = input;
    kernel.output = output;
    kernel.status = status;
    kernel.matrix = matrix;
    kernel.tiling = tiling;
    kernel.Run(nttTables, requestBlock);
#endif
}
