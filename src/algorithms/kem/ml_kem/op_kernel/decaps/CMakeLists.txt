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
project(pqc_mlkem_encnoise_npu LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(SOC_VERSION "Ascend950PR_9589")
set(RUN_MODE "npu")
include("${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake")

ascendc_library(pqc_mlkem_encnoise_npu SHARED
    "${CMAKE_CURRENT_LIST_DIR}/../mlkem_encaps_prepare.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../mlkem_encaps_noise.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../common/mlkem_encaps_main.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../mlkem_encaps_noise_cube.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../mlkem_matrix_batch.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../mlkem_decaps_decrypt.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../mlkem_decaps_select.cpp"
)
ascendc_compile_definitions(pqc_mlkem_encnoise_npu PRIVATE
    PQC_MLKEM_REENCRYPT=1
    PQC_BATCH_REGISTER_PAIR=3
    PQC_ETA_WORD_REGISTER=0
    PQC_BATCH_PERMUTATION_MODE=8
    PQC_MLKEM_FUSED_DOT=1
    PQC_MLKEM_REGISTER_NTT=0
    PQC_MLKEM_REGISTER_NTT_MASK=3
    PQC_MLKEM_KEYGEN_HASH_PIPELINE=1
    PQC_SINGLE_THETA_TREE=0
    PQC_NOISE_CUBE_PIPELINE=1
    PQC_MATRIX_POLY_LAYOUT=3
    PQC_MATRIX_VECTOR_INIT=1
    PQC_MLKEM_MATRIX_GROUPED_SAMPLE=1
    PQC_MLKEM_MATRIX_BURST_STORE=1
    PQC_PIPELINE_VARIANT=0
)
ascendc_compile_options(pqc_mlkem_encnoise_npu PRIVATE
    -O2
    --cce-auto-sync=off
    --cce-long-scbz=true
    --cce-simd-vf-fusion=false
)
