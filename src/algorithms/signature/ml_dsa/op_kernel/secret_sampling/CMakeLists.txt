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
project(pqc_mldsa_noise_cube_npu LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(SOC_VERSION "Ascend950PR_9589")
set(RUN_MODE "npu")
include("${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake")

ascendc_library(pqc_mldsa_noise_cube_npu SHARED
    "${CMAKE_CURRENT_LIST_DIR}/../mldsa_keygen_noise_cube.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../mldsa_keygen_noise_s2_batch.cpp"
)
ascendc_compile_definitions(pqc_mldsa_noise_cube_npu PRIVATE
    PQC_BATCH_PERMUTATION_MODE=8
    PQC_MATRIX_VECTOR_INIT=1
    PQC_ETA_LUT=0
    PQC_ETA_REGISTER_LUT=1
    PQC_BATCH_REGISTER_PAIR=3
    PQC_ETA_WORD_REGISTER=0
)
ascendc_compile_options(pqc_mldsa_noise_cube_npu PRIVATE
    --cce-auto-sync=off
    --cce-long-scbz=true
    --cce-simd-vf-fusion=false
)
target_link_options(pqc_mldsa_noise_cube_npu PRIVATE "-Wl,--enable-new-dtags")
