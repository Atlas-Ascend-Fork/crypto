# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

cmake_minimum_required(VERSION 3.16)
option(CANN_BUILD_DEVICE "Build ML_DSA device kernels" OFF)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(cann_crypto_ml_dsa LANGUAGES C CXX)
    include(CTest)
endif()
option(CANN_BUILD_TESTS "Build ML_DSA tests" ${BUILD_TESTING})
set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
get_filename_component(ML_DSA_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)

# Host-only builds record kernel launches in a stub dispatcher instead of
# calling the AscendC runtime, so the host UT can check launch sequences.
add_library(cann_crypto_ml_dsa STATIC
    op_host/ml_dsa_launch.cpp
    op_host/ml_dsa_runtime.cpp
)
target_include_directories(cann_crypto_ml_dsa PUBLIC
    "$<BUILD_INTERFACE:${ML_DSA_REPO_ROOT}/include>"
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/op_host>"
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/op_kernel>"
    "$<BUILD_INTERFACE:${ML_DSA_REPO_ROOT}/src/algorithms/pqc_shared>"
)
target_compile_options(cann_crypto_ml_dsa PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall> $<$<COMPILE_LANGUAGE:CXX>:-Wextra> $<$<COMPILE_LANGUAGE:CXX>:-Werror>)
if(CANN_BUILD_DEVICE)
    if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH AND DEFINED ENV{ASCEND_HOME_PATH})
        set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}")
    endif()
    if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
        set(CMAKE_ASC_RUN_MODE npu)
        set(CMAKE_ASC_ARCHITECTURES dav-3510)
        find_package(ASC REQUIRED)
        enable_language(ASC)
    endif()
    target_compile_definitions(cann_crypto_ml_dsa PRIVATE CANN_CRYPTO_WITH_CANN=1)
    target_include_directories(cann_crypto_ml_dsa PRIVATE
        "${ASCEND_CANN_PACKAGE_PATH}/x86_64-linux/include"
        "${ASCEND_CANN_PACKAGE_PATH}/include")
    set(ML_DSA_KERNELS
        op_kernel/mldsa_keygen_noise_s2_batch.cpp
        op_kernel/mldsa_keygen_noise_cube.cpp
        op_kernel/mldsa_keygen_matrix_fused.cpp
        op_kernel/mldsa_matrix_batch.cpp
        op_kernel/mldsa_flow_sign_batch.cpp
        op_kernel/mldsa_flow_verify_batch.cpp
        op_host/ml_dsa_device.asc)
    set_source_files_properties(${ML_DSA_KERNELS} PROPERTIES LANGUAGE ASC)
    target_sources(cann_crypto_ml_dsa PRIVATE ${ML_DSA_KERNELS})
    target_compile_options(cann_crypto_ml_dsa PRIVATE $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-3510>)
    target_link_directories(cann_crypto_ml_dsa PUBLIC "${ASCEND_CANN_PACKAGE_PATH}/lib64" "${ASCEND_CANN_PACKAGE_PATH}/x86_64-linux/lib64")
    target_link_libraries(cann_crypto_ml_dsa PUBLIC ascendcl)
    set_target_properties(cann_crypto_ml_dsa PROPERTIES LINKER_LANGUAGE ASC)
else()
    target_compile_definitions(cann_crypto_ml_dsa PUBLIC CANN_CRYPTO_HOST_STUB=1)
endif()

if(CANN_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

if(CANN_BUILD_DEVICE)
    add_executable(ml_dsa_batch_example examples/ml_dsa_batch_example.cpp)
    target_link_libraries(ml_dsa_batch_example PRIVATE cann_crypto_ml_dsa ascendcl runtime ascendc_runtime profapi unified_dlog mmpa c_sec)
    target_include_directories(ml_dsa_batch_example PRIVATE
        "${ASCEND_CANN_PACKAGE_PATH}/x86_64-linux/include"
        "${ASCEND_CANN_PACKAGE_PATH}/include")
    target_link_directories(ml_dsa_batch_example PRIVATE
        "${ASCEND_CANN_PACKAGE_PATH}/lib64"
        "${ASCEND_CANN_PACKAGE_PATH}/x86_64-linux/lib64")
endif()
