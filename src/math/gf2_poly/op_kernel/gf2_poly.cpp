/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_operator.h"
#include "gf2_poly_tiling_data.h"
#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
#include "gf2_poly_common.hpp"
#include "gf2_poly_m8.hpp"
#include "gf2_poly_m32_m64.hpp"
#include "gf2_poly_reduce_wide.hpp"
#include "gf2_poly_wide32.hpp"
#include "gf2_poly_micro.hpp"

namespace NsGf2Poly {

template <typename OpType>
static __aicore__ __attribute__((always_inline)) inline void RunOp5(
    GM_ADDR a, GM_ADDR b, GM_ADDR t, GM_ADDR modPoly, GM_ADDR y, const Gf2PolyTilingData* td)
{
    OpType op;
    op.Init(a, b, t, modPoly, y, td);
    op.Process();
}

template <uint32_t schMode>
static __aicore__ __attribute__((always_inline)) inline void DispatchM8(
    GM_ADDR a, GM_ADDR b, GM_ADDR t, GM_ADDR modPoly, GM_ADDR y, const Gf2PolyTilingData* td)
{
    if constexpr (schMode == GF2POLY_TPL_M8_MUL) {
        RunOp5<Gf2PolyM8<OP_MODE_MUL>>(a, b, t, modPoly, y, td);
    } else if constexpr (schMode == GF2POLY_TPL_M8_RED) {
        RunOp5<Gf2PolyM8<OP_MODE_REDUCE>>(a, b, t, modPoly, y, td);
    } else if constexpr (schMode == GF2POLY_TPL_M8_TINY_MUL) {
        RunOp5<Gf2PolyM8Tiny<OP_MODE_MUL>>(a, b, t, modPoly, y, td);
    } else if constexpr (schMode == GF2POLY_TPL_M8_TINY_MR) {
        RunOp5<Gf2PolyM8Tiny<OP_MODE_MUL_REDUCE>>(a, b, t, modPoly, y, td);
    } else if constexpr (schMode == GF2POLY_TPL_M8_TINY_RED) {
        RunOp5<Gf2PolyM8Tiny<OP_MODE_REDUCE>>(a, b, t, modPoly, y, td);
    } else if constexpr (schMode == GF2POLY_TPL_M8_SINGLE_MUL) {
        RunOp5<Gf2PolyM8SingleTile<OP_MODE_MUL>>(a, b, t, modPoly, y, td);
    } else if constexpr (schMode == GF2POLY_TPL_M8_SINGLE_MR) {
        RunOp5<Gf2PolyM8<OP_MODE_MUL_REDUCE>>(a, b, t, modPoly, y, td);
    } else if constexpr (schMode == GF2POLY_TPL_M8_SINGLE_RED) {
        RunOp5<Gf2PolyM8SingleTile<OP_MODE_REDUCE>>(a, b, t, modPoly, y, td);
    }
}

template <uint32_t schMode>
static __aicore__ __attribute__((always_inline)) inline void DispatchM32M64(
    GM_ADDR a, GM_ADDR b, GM_ADDR t, GM_ADDR modPoly, GM_ADDR y, const Gf2PolyTilingData* td)
{
    if constexpr (schMode == GF2POLY_TPL_M32_MUL) {
        RunOp5<Gf2PolyM32_64<1, OP_MODE_MUL>>(a, b, t, modPoly, y, td);
    } else if constexpr (schMode == GF2POLY_TPL_M32_MR) {
        RunOp5<Gf2PolyM32_64<1, OP_MODE_MUL_REDUCE>>(a, b, t, modPoly, y, td);
    } else if constexpr (schMode == GF2POLY_TPL_M32_RED) {
        RunOp5<Gf2PolyM32_64<1, OP_MODE_REDUCE>>(a, b, t, modPoly, y, td);
    } else if constexpr (schMode == GF2POLY_TPL_M64_MUL) {
        RunOp5<Gf2PolyM32_64<2, OP_MODE_MUL>>(a, b, t, modPoly, y, td);
    } else if constexpr (schMode == GF2POLY_TPL_M64_MR) {
        RunOp5<Gf2PolyM32_64<2, OP_MODE_MUL_REDUCE>>(a, b, t, modPoly, y, td);
    } else if constexpr (schMode == GF2POLY_TPL_M64_RED) {
        RunOp5<Gf2PolyM32_64<2, OP_MODE_REDUCE>>(a, b, t, modPoly, y, td);
    } else if constexpr (schMode == GF2POLY_TPL_M64_MR_SW) {
        RunOp5<Gf2PolyM64SingleWave<2, OP_MODE_MUL_REDUCE>>(a, b, t, modPoly, y, td);
    }
}

template <uint32_t schMode>
static __aicore__ __attribute__((always_inline)) inline void DispatchWide(
    GM_ADDR a, GM_ADDR b, GM_ADDR t, GM_ADDR modPoly, GM_ADDR y, const Gf2PolyTilingData* td)
{
    if constexpr (schMode == GF2POLY_TPL_M128_RED) {
        RunOp5<Gf2PolyM32Plus<8, OP_MODE_REDUCE>>(a, b, t, modPoly, y, td);
    } else if constexpr (schMode == GF2POLY_TPL_M256_RED) {
        RunOp5<Gf2PolyM32Plus<16, OP_MODE_REDUCE>>(a, b, t, modPoly, y, td);
    } else if constexpr (schMode == GF2POLY_TPL_M128_MUL_WIDE32) {
        RunOp5<Gf2PolyWide32<4, OP_MODE_MUL>>(a, b, t, modPoly, y, td);
    } else if constexpr (schMode == GF2POLY_TPL_M128_MR_WIDE32) {
        RunOp5<Gf2PolyWide32<4, OP_MODE_MUL_REDUCE>>(a, b, t, modPoly, y, td);
    } else if constexpr (schMode == GF2POLY_TPL_M256_MUL_WIDE32) {
        RunOp5<Gf2PolyWide32<8, OP_MODE_MUL>>(a, b, t, modPoly, y, td);
    } else if constexpr (schMode == GF2POLY_TPL_M256_MR_WIDE32) {
        RunOp5<Gf2PolyWide32<8, OP_MODE_MUL_REDUCE>>(a, b, t, modPoly, y, td);
    } else if constexpr (schMode == GF2POLY_TPL_M256_TINY_MUL) {
        Gf2PolyM256TinyMul op;
        op.Init(a, b, y, td);
        op.Process();
    } else if constexpr (schMode == GF2POLY_TPL_M128_TINY_RED) {
        Gf2PolyTinyReduce<4> op;
        op.Init(t, modPoly, y, td);
        op.Process();
    } else if constexpr (schMode == GF2POLY_TPL_M256_TINY_RED) {
        Gf2PolyTinyReduce<8> op;
        op.Init(t, modPoly, y, td);
        op.Process();
    }
}

} // namespace NsGf2Poly
#endif

template <uint32_t schMode>
__global__ __aicore__ void Gf2PolyKernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR t, GM_ADDR modPoly, GM_ADDR y, Gf2PolyTilingData tilingData)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
    NsGf2Poly::DispatchM8<schMode>(a, b, t, modPoly, y, &tilingData);
    NsGf2Poly::DispatchM32M64<schMode>(a, b, t, modPoly, y, &tilingData);
    NsGf2Poly::DispatchWide<schMode>(a, b, t, modPoly, y, &tilingData);
#else
    (void)a;
    (void)b;
    (void)t;
    (void)modPoly;
    (void)y;
    (void)tilingData;
#endif
}
