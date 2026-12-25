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

/* Sign 与 Verify 共用的 flow 头文件。路径差异留在各自的 .cpp 里。 */
#include "mldsa_batch_tiling.hpp"
#include "mldsa_ascend950_batch_mod_arith.hpp"
#include "pqc_keccak_single.hpp"
#include "mldsa_ascend950_batch_keccak_dual_mask.hpp"
#include "mldsa_ascend950_batch_mod_arith_vf.hpp"
#include "mldsa_ascend950_batch_mont_ntt.hpp"
#include "mldsa_ascend950_batch_matrix_dot_vf.hpp"
#include "mldsa_ascend950_batch_lazy_dot_vf.hpp"
#define MlDsaMatrixDotVF MlDsaLazyDotVF
#include "mldsa_postprocess_vf.hpp"
