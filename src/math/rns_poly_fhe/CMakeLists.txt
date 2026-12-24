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
option(CANN_BUILD_DEVICE "Build the direct FHE RNS polynomial arithmetic Ascend C device library" OFF)
option(CANN_BUILD_TESTS "Build FHE RNS polynomial arithmetic tests" ON)
option(CANN_BUILD_CPU_DEBUG_TESTS "Build Kernel UT with GTest and tikicpulib (not implemented)" OFF)

set(_crypto_ascend_cmake "${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CryptoAscend.cmake")
if(EXISTS "${_crypto_ascend_cmake}")
    include("${_crypto_ascend_cmake}")
    set(RNS_POLY_FHE_IN_CRYPTO_TREE ON)
else()
    set(RNS_POLY_FHE_IN_CRYPTO_TREE OFF)
    set(ASCEND_COMPUTE_UNIT "ascend910b" CACHE STRING "Target Ascend product")
    if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
        set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest" CACHE PATH "CANN SDK root")
    endif()
endif()

if(CANN_BUILD_CPU_DEBUG_TESTS AND (NOT CANN_CRYPTO_ROOT_BUILD OR CANN_CRYPTO_COMPONENTS STREQUAL "math/rns_poly_fhe"))
    message(FATAL_ERROR "rns_poly_fhe does not provide tikicpulib CPU Kernel UT; use --ophost or --st")
endif()

# Detect whether CANN 9.0+ native ASC language or CANN 8.3 ascendc.cmake is available.
set(RNS_POLY_FHE_USE_ASC OFF)
if(CANN_BUILD_DEVICE)
    if(RNS_POLY_FHE_IN_CRYPTO_TREE)
        crypto_check_soc(RNS_POLY_FHE ascend910b ascend910_93 ascend950)
        if(CMAKE_ASC_COMPILER_LOADED OR ASC_FOUND)
            set(RNS_POLY_FHE_USE_ASC ON)
        elseif(EXISTS "${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake/ASCConfig.cmake"
               OR EXISTS "${ASCEND_CANN_PACKAGE_PATH}/ASCConfig.cmake")
            crypto_prepare_asc()
            set(RNS_POLY_FHE_USE_ASC ON)
        endif()
    endif()
endif()

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(cann_crypto_rns_poly_fhe LANGUAGES C CXX)
    if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
        set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
    endif()
    include(CTest)
endif()

if(CANN_BUILD_DEVICE AND RNS_POLY_FHE_USE_ASC AND RNS_POLY_FHE_IN_CRYPTO_TREE)
    crypto_enable_asc()
endif()

# Pure Host library: parameter validation, dispatch/tiling queries, and CPU-simulation
# runtime (zero CANN dependency; passes cann/crypto Host UT gate).
add_library(cann_crypto_rns_poly_fhe STATIC
    op_host/rns_poly_fhe_tiling.cpp
    op_host/rns_poly_fhe_runtime.cpp
)
target_compile_definitions(cann_crypto_rns_poly_fhe PRIVATE CANN_CRYPTO_RNS_POLY_FHE_HOST_SIM)
target_compile_features(cann_crypto_rns_poly_fhe PUBLIC cxx_std_17)
target_include_directories(cann_crypto_rns_poly_fhe PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/op_host"
)
set_target_properties(cann_crypto_rns_poly_fhe PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_options(cann_crypto_rns_poly_fhe PRIVATE -Wall -Wextra -Wpedantic -Werror)

if(CANN_BUILD_DEVICE)
    include(cmake/npu_lib.cmake)
endif()

if(CANN_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
