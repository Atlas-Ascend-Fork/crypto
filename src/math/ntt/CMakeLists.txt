# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.16)
option(CANN_BUILD_DEVICE "Build the direct NTT kernel library" OFF)
option(CANN_BUILD_TESTS "Build NTT tests" ON)
set(_crypto_ascend_cmake "${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CryptoAscend.cmake")
if(EXISTS "${_crypto_ascend_cmake}")
    include("${_crypto_ascend_cmake}")
    set(NTT_IN_CRYPTO_TREE ON)
else()
    set(NTT_IN_CRYPTO_TREE OFF)
    set(ASCEND_COMPUTE_UNIT "ascend910b" CACHE STRING "Target Ascend product")
    if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
        set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest" CACHE PATH "CANN SDK root")
    endif()
endif()
set(RUN_MODE "npu" CACHE STRING "Execution mode: npu or sim")
set_property(CACHE RUN_MODE PROPERTY STRINGS npu sim)

set(NTT_FHE_GENERATED_DIR "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/fhe/generated" CACHE PATH
    "Generated Ascend C FHE NTT epilogue schedule headers")
if(NOT EXISTS "${NTT_FHE_GENERATED_DIR}/ntt_schedule.h")
    message(FATAL_ERROR
        "Generated FHE NTT headers missing at ${NTT_FHE_GENERATED_DIR}. "
        "Run: python3 scripts/fhe_codegen/generate_headers.py")
endif()

set(NTT_USE_ASC OFF)
if(CANN_BUILD_DEVICE)
    if(NTT_IN_CRYPTO_TREE)
        crypto_check_soc(NTT ascend910b ascend910_93)
    endif()
    if(NOT RUN_MODE STREQUAL "npu" AND NOT RUN_MODE STREQUAL "sim")
        message(FATAL_ERROR "RUN_MODE must be npu or sim")
    endif()
    if(RUN_MODE STREQUAL "sim" AND NOT ASCEND_COMPUTE_UNIT STREQUAL "ascend910b")
        message(FATAL_ERROR "Local NTT Camodel validation uses the Ascend910B1 model (ascend910b)")
    endif()
    if(NTT_IN_CRYPTO_TREE AND (CMAKE_ASC_COMPILER_LOADED OR ASC_FOUND
       OR EXISTS "${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake/ASCConfig.cmake"
       OR EXISTS "${ASCEND_CANN_PACKAGE_PATH}/ASCConfig.cmake"
       OR EXISTS "${ASCEND_CANN_PACKAGE_PATH}/lib64/cmake/asc-config.cmake"
       OR NOT EXISTS "${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake"))
        crypto_prepare_asc()
        set(NTT_USE_ASC ON)
    endif()
endif()

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(cann_crypto_ntt LANGUAGES C CXX)
    if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
        set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
    endif()
    include(CTest)
endif()
if(CANN_BUILD_DEVICE AND NTT_USE_ASC AND NTT_IN_CRYPTO_TREE)
    crypto_enable_asc()
endif()
option(CANN_BUILD_CPU_DEBUG_TESTS "Build Kernel UT with GTest and tikicpulib" OFF)
set(CANN_CPU_DEBUG_SOC "Ascend910B1" CACHE STRING "Full SoC name used by tikicpulib")
set(CANN_KERNEL_UT_TIMEOUT 1800 CACHE STRING "Timeout in seconds for each Kernel UT executable")

add_library(cann_crypto_ntt STATIC
    op_host/ntt_launch.cpp
    op_host/ntt_tiling.cpp
    op_host/ntt_fhe_tiling.cpp
)
target_compile_features(cann_crypto_ntt PUBLIC cxx_std_17)
target_include_directories(cann_crypto_ntt PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/op_host"
    "${NTT_FHE_GENERATED_DIR}"
)
set_target_properties(cann_crypto_ntt PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_options(cann_crypto_ntt PRIVATE -Wall -Wextra -Wpedantic -Werror)

# Pure Host simulation runtime for the 31-bit FHE negacyclic NTT/INTT path (zero CANN dependency).
add_library(cann_crypto_ntt_fhe_sim STATIC op_host/ntt_fhe_runtime.cpp)
target_compile_definitions(cann_crypto_ntt_fhe_sim PRIVATE CANN_CRYPTO_NTT_FHE_HOST_SIM)
target_compile_features(cann_crypto_ntt_fhe_sim PUBLIC cxx_std_17)
target_link_libraries(cann_crypto_ntt_fhe_sim PUBLIC cann_crypto_ntt)
set_target_properties(cann_crypto_ntt_fhe_sim PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_options(cann_crypto_ntt_fhe_sim PRIVATE -Wall -Wextra -Wpedantic -Werror)

if(CANN_BUILD_CPU_DEBUG_TESTS AND NOT CANN_BUILD_TESTS)
    message(FATAL_ERROR "CANN_BUILD_CPU_DEBUG_TESTS requires CANN_BUILD_TESTS=ON")
endif()
if(CANN_BUILD_DEVICE)
    include(cmake/npu_lib.cmake)
endif()
if(CANN_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
