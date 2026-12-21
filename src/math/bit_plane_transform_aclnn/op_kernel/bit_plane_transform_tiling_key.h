/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BIT_PLANE_TRANSFORM_TILING_KEY_H
#define BIT_PLANE_TRANSFORM_TILING_KEY_H

#include "ascendc/host_api/tiling/template_argument.h"

#define BPT_TPL_TRANS_C1 0
#define BPT_TPL_TRANS_C4 1
#define BPT_TPL_TRANS_C8 2
#define BPT_TPL_TRANS_C16 3
#define BPT_TPL_TRANS_C32 4
#define BPT_TPL_INV_C1 5
#define BPT_TPL_INV_C4 6
#define BPT_TPL_INV_C8 7
#define BPT_TPL_INV_C16 8
#define BPT_TPL_INV_C32 9
#define BPT_TPL_TINY_TRANS_C1 10
#define BPT_TPL_TINY_INV_C1 11
#define BPT_TPL_TINY_INV_C4 13

ASCENDC_TPL_ARGS_DECL(
    BitPlaneTransform,
    ASCENDC_TPL_UINT_DECL(
        schMode, 4, ASCENDC_TPL_UI_LIST, BPT_TPL_TINY_TRANS_C1, BPT_TPL_TINY_INV_C1, BPT_TPL_TINY_INV_C4,
        BPT_TPL_TRANS_C8, BPT_TPL_TRANS_C1, BPT_TPL_TRANS_C4, BPT_TPL_INV_C1, BPT_TPL_INV_C4, BPT_TPL_INV_C16,
        BPT_TPL_TRANS_C16, BPT_TPL_INV_C8, BPT_TPL_TRANS_C32, BPT_TPL_INV_C32));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
    ASCENDC_TPL_UINT_SEL(
        schMode, ASCENDC_TPL_UI_LIST, BPT_TPL_TINY_TRANS_C1, BPT_TPL_TINY_INV_C1, BPT_TPL_TINY_INV_C4, BPT_TPL_TRANS_C8,
        BPT_TPL_TRANS_C1, BPT_TPL_TRANS_C4, BPT_TPL_INV_C1, BPT_TPL_INV_C4, BPT_TPL_INV_C16, BPT_TPL_TRANS_C16,
        BPT_TPL_INV_C8, BPT_TPL_TRANS_C32, BPT_TPL_INV_C32)));

#endif // BIT_PLANE_TRANSFORM_TILING_KEY_H
