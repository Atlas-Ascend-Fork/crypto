# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.16)
project(pqc_mldsa_independent_npu LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(SOC_VERSION "Ascend950PR_9589")
set(RUN_MODE "npu")
include("${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake")

ascendc_library(pqc_mldsa_independent_npu SHARED
    "${CMAKE_CURRENT_LIST_DIR}/../flow/mldsa_independent.cpp"
)
ascendc_compile_definitions(pqc_mldsa_independent_npu PRIVATE
    PQC_MLDSA_SIGN_KERNEL=1
    PQC_MLDSA_MANY_Y=1
    PQC_MLDSA_SPARSE_VERIFY=0
    PQC_MLDSA_REGISTER_NTT=0
    PQC_MLDSA_FUSED_DOT=1
    PQC_MLDSA_DIRECT_CHALLENGE=1
    PQC_MLDSA_VECTOR_IO=1
    PQC_MLDSA_SPARSE_WINDOW=1
    PQC_MLDSA_LAZY_DOT=1
    PQC_MLDSA_MONT_NTT=2
    PQC_MLDSA_REGISTER_NTT_MASK=3
    PQC_SINGLE_THETA_TREE=0
    PQC_MLDSA_DUAL_Y=1
    PQC_MLDSA_QUAD_Y=1
)
ascendc_compile_options(pqc_mldsa_independent_npu PRIVATE
    --cce-auto-sync=off
    --cce-long-scbz=true
    --cce-simd-vf-fusion=true
)
