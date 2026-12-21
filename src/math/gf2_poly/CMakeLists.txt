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
option(CANN_BUILD_DEVICE "Build the direct Gf2Poly Ascend C kernel library" OFF)
option(CANN_BUILD_TESTS "Build Gf2Poly tests" ON)
option(CANN_BUILD_CPU_DEBUG_TESTS "Build Kernel UT with GTest and tikicpulib (not implemented)" OFF)
include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CryptoAscend.cmake")

if(CANN_BUILD_CPU_DEBUG_TESTS AND (NOT CANN_CRYPTO_ROOT_BUILD OR CANN_CRYPTO_COMPONENTS STREQUAL "math/gf2_poly"))
    message(FATAL_ERROR "Gf2Poly does not provide tikicpulib CPU Kernel UT; use --ophost or --st")
endif()

if(CANN_BUILD_DEVICE)
    crypto_check_soc(Gf2Poly ascend910b ascend910_93)
    crypto_prepare_asc()
endif()
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(cann_crypto_gf2_poly LANGUAGES C CXX)
    include(CTest)
endif()
if(CANN_BUILD_DEVICE)
    crypto_enable_asc()
endif()

add_library(cann_crypto_gf2_poly STATIC op_host/gf2_poly_tiling.cpp op_host/gf2_poly_launch.cpp)
target_compile_features(cann_crypto_gf2_poly PUBLIC cxx_std_17)
target_include_directories(cann_crypto_gf2_poly PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/op_host")
set_target_properties(cann_crypto_gf2_poly PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(MSVC)
    target_compile_options(cann_crypto_gf2_poly PRIVATE /W4)
else()
    target_compile_options(cann_crypto_gf2_poly PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()

if(CANN_BUILD_DEVICE)
    include(cmake/npu_lib.cmake)
endif()
if(CANN_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
