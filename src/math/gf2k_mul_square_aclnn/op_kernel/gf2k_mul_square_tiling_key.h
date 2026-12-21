/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GF2K_MUL_SQUARE_TILING_KEY_H
#define GF2K_MUL_SQUARE_TILING_KEY_H

#include "ascendc/host_api/tiling/template_argument.h"

#define GF2K_TPL_TINY_K8_MUL 0
#define GF2K_TPL_K8_MUL 1
#define GF2K_TPL_K8_SQ 2
#define GF2K_TPL_TINY_K128_MUL 3
#define GF2K_TPL_K128_MUL 4
#define GF2K_TPL_TINY_K128_SQ 5
#define GF2K_TPL_K128_SQ 6
#define GF2K_TPL_VEC32_K128_MUL 7
#define GF2K_TPL_K8_MUL_SINGLE 8
#define GF2K_TPL_K8_SQ_SINGLE 9
#define GF2K_TPL_K128_SQ_SINGLE 10

ASCENDC_TPL_ARGS_DECL(
    Gf2kMulSquare,
    ASCENDC_TPL_UINT_DECL(
        schMode, 4, ASCENDC_TPL_UI_LIST, GF2K_TPL_TINY_K8_MUL, GF2K_TPL_K8_MUL, GF2K_TPL_K8_SQ, GF2K_TPL_TINY_K128_MUL,
        GF2K_TPL_K128_MUL, GF2K_TPL_TINY_K128_SQ, GF2K_TPL_K128_SQ, GF2K_TPL_VEC32_K128_MUL, GF2K_TPL_K8_MUL_SINGLE,
        GF2K_TPL_K8_SQ_SINGLE, GF2K_TPL_K128_SQ_SINGLE));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(
    schMode, ASCENDC_TPL_UI_LIST, GF2K_TPL_TINY_K8_MUL, GF2K_TPL_K8_MUL, GF2K_TPL_K8_SQ, GF2K_TPL_TINY_K128_MUL,
    GF2K_TPL_K128_MUL, GF2K_TPL_TINY_K128_SQ, GF2K_TPL_K128_SQ, GF2K_TPL_VEC32_K128_MUL, GF2K_TPL_K8_MUL_SINGLE,
    GF2K_TPL_K8_SQ_SINGLE, GF2K_TPL_K128_SQ_SINGLE)));

#endif
