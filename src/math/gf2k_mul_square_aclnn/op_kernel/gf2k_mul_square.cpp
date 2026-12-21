/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstddef>

#include "gf2k_mul_square.h"
#include "gf2k_mul_square_tiling_data.h"
#include "gf2k_mul_square_tiling_key.h"
#include "kernel_operator.h"

static_assert(sizeof(Gf2kMulSquareTilingData) == 24U, "24B packed tiling struct");
static_assert(
    offsetof(Gf2kMulSquareTilingData, packed0) == 0U && offsetof(Gf2kMulSquareTilingData, totalN) == 8U &&
        offsetof(Gf2kMulSquareTilingData, chunksPerCore) == 12U &&
        offsetof(Gf2kMulSquareTilingData, remChunks) == 16U && offsetof(Gf2kMulSquareTilingData, alignRows) == 20U,
    "Gf2kMulSquareTilingData layout invariant");

#if !defined(__DAV_C220_CUBE__)
namespace {

template <uint32_t schMode>
__aicore__ inline __attribute__((always_inline)) void DispatchK8(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR tiling)
{
    if constexpr (schMode == GF2K_TPL_TINY_K8_MUL) {
        const uint32_t totalN = reinterpret_cast<const __gm__ uint32_t*>(tiling)[0] & 0xFFFFFFU;
        Gf2kKernel::RunTinyK8Mul(a, b, c, totalN);
    } else {
        uint32_t totalN = 0U;
        uint32_t chunksPerCore = 0U;
        uint32_t remChunks = 0U;
        uint32_t alignRows = 1U;
        Gf2kKernel::LoadTilingPacked(tiling, totalN, chunksPerCore, remChunks, alignRows);
        if constexpr (schMode == GF2K_TPL_K8_MUL) {
            Gf2kKernel::RunK8MulLargeOnly(a, b, c, totalN, chunksPerCore, remChunks, alignRows);
        } else if constexpr (schMode == GF2K_TPL_K8_MUL_SINGLE) {
            Gf2kKernel::RunK8MulSingle512POnly(a, b, c, totalN, chunksPerCore, remChunks, alignRows);
        } else if constexpr (schMode == GF2K_TPL_K8_SQ) {
            (void)b;
            Gf2kKernel::RunK8SquareMultiOnly(a, c, totalN, chunksPerCore, remChunks, alignRows);
        } else if constexpr (schMode == GF2K_TPL_K8_SQ_SINGLE) {
            (void)b;
            Gf2kKernel::RunK8SquareSingle15K(a, c, totalN, chunksPerCore, remChunks, alignRows);
        }
    }
}

template <uint32_t schMode>
__aicore__ inline __attribute__((always_inline)) void DispatchK128Mul(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR tiling)
{
    if constexpr (schMode == GF2K_TPL_K128_MUL) {
        GET_TILING_DATA_WITH_STRUCT(Gf2kMulSquareTilingData, tilingData, tiling);
        uint32_t rowBegin = 0U;
        uint32_t myRows = 0U;
        Gf2kKernel::ComputeCoreSlice(
            tilingData.totalN, tilingData.chunksPerCore, tilingData.remChunks, tilingData.alignRows, rowBegin, myRows);
        if (myRows == 0U) {
            return;
        }
        if (myRows > 32U) {
            AscendC::InitSocState();
            Gf2kKernel::SetFullMaskNorm();
        }
        Gf2kKernel::RunMul128Large(a, b, c, rowBegin, myRows, tilingData.totalN);
    } else {
        uint32_t totalN = 0U;
        uint32_t chunksPerCore = 0U;
        uint32_t remChunks = 0U;
        uint32_t alignRows = 1U;
        Gf2kKernel::LoadTilingPacked(tiling, totalN, chunksPerCore, remChunks, alignRows);
        uint32_t rowBegin = 0U;
        uint32_t myRows = totalN;
        if constexpr (schMode == GF2K_TPL_TINY_K128_MUL) {
            if (__builtin_expect(!(chunksPerCore * alignRows >= totalN && remChunks == 0U), 0)) {
                Gf2kKernel::ComputeCoreSlice(totalN, chunksPerCore, remChunks, alignRows, rowBegin, myRows);
            }
            Gf2kKernel::RunMul128Tiny(a, b, c, rowBegin, myRows, totalN);
        } else if constexpr (schMode == GF2K_TPL_VEC32_K128_MUL) {
            Gf2kKernel::ComputeCoreSlice(totalN, chunksPerCore, remChunks, alignRows, rowBegin, myRows);
            if (myRows == 0U) {
                return;
            }
            AscendC::InitSocState();
            Gf2kKernel::SetFullMaskNorm();
            Gf2kKernel::RunMul128Vec32(a, b, c, rowBegin, myRows, totalN);
        }
    }
}

template <uint32_t schMode>
__aicore__ inline __attribute__((always_inline)) void DispatchK128Square(GM_ADDR a, GM_ADDR c, GM_ADDR tiling)
{
    uint32_t totalN = 0U;
    uint32_t chunksPerCore = 0U;
    uint32_t remChunks = 0U;
    uint32_t alignRows = 1U;
    Gf2kKernel::LoadTilingPacked(tiling, totalN, chunksPerCore, remChunks, alignRows);
    if constexpr (schMode == GF2K_TPL_TINY_K128_SQ) {
        Gf2kKernel::RunTinySq128(a, c, totalN, chunksPerCore, remChunks, alignRows);
    } else if constexpr (schMode == GF2K_TPL_K128_SQ) {
        Gf2kKernel::RunSq128MultiEntry(a, c, totalN, chunksPerCore, remChunks, alignRows);
    } else if constexpr (schMode == GF2K_TPL_K128_SQ_SINGLE) {
        Gf2kKernel::RunSq128SingleEntry(a, c, totalN, chunksPerCore, remChunks, alignRows);
    }
}

} // namespace
#endif

template <uint32_t schMode>
__global__ __aicore__ void gf2k_mul_square(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(Gf2kMulSquareTilingData);
#if !defined(__DAV_C220_CUBE__)
    if constexpr (
        schMode == GF2K_TPL_TINY_K8_MUL || schMode == GF2K_TPL_K8_MUL || schMode == GF2K_TPL_K8_MUL_SINGLE ||
        schMode == GF2K_TPL_K8_SQ || schMode == GF2K_TPL_K8_SQ_SINGLE) {
        DispatchK8<schMode>(a, b, c, tiling);
    } else if constexpr (
        schMode == GF2K_TPL_TINY_K128_MUL || schMode == GF2K_TPL_VEC32_K128_MUL || schMode == GF2K_TPL_K128_MUL) {
        DispatchK128Mul<schMode>(a, b, c, tiling);
    } else {
        (void)b;
        DispatchK128Square<schMode>(a, c, tiling);
    }
#else
    (void)a;
    (void)b;
    (void)c;
    (void)tiling;
#endif
}
