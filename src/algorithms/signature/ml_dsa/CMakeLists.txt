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
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(cann_crypto_ml_dsa LANGUAGES C CXX)
    include(CTest)
    option(CANN_BUILD_TESTS "Build Host tests" ON)
endif()

# The Ascend 950 kernels use the AscendC SDK. Keep their generated launchers
# and same-named libraries isolated from one another and from the ASC build.
option(CANN_PQC_BUILD_ASCEND950 "Build Ascend 950 PQC kernels with the AscendC SDK" OFF)
if(CANN_BUILD_DEVICE AND ASCEND_COMPUTE_UNIT STREQUAL "ascend950pr_9589")
    set(CANN_PQC_BUILD_ASCEND950 ON)
endif()
if(CANN_BUILD_DEVICE AND NOT CANN_PQC_BUILD_ASCEND950)
    message(STATUS "Skipping ML-DSA device kernels: target requires Ascend950PR_9589")
endif()
if(CANN_PQC_BUILD_ASCEND950)
    if(NOT ASCEND_CANN_PACKAGE_PATH)
        set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_CANN_PACKAGE_PATH}")
    endif()
    if(NOT EXISTS "${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
        message(FATAL_ERROR "Set ASCEND_CANN_PACKAGE_PATH to the CANN 9.1.0 toolkit with AscendC support")
    endif()
    include(ExternalProject)
    foreach(variant IN ITEMS matrix secret_sampling sign verify)
        ExternalProject_Add(ml_dsa_${variant}
            SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/${variant}"
            BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/device/${variant}"
            DOWNLOAD_COMMAND ""
            UPDATE_COMMAND ""
            CMAKE_ARGS "-DASCEND_CANN_PACKAGE_PATH:PATH=${ASCEND_CANN_PACKAGE_PATH}"
                       -DSOC_VERSION=Ascend950PR_9589 -DRUN_MODE=npu -DCMAKE_BUILD_TYPE=Release
            BUILD_ALWAYS ON
            INSTALL_COMMAND "")
    endforeach()
endif()

if(CANN_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
