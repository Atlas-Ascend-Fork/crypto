# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

cmake_minimum_required(VERSION 3.16)

# The ASC package generator defines fixed target names and writes into the
# top-level autogen directory. Keep each operator's build tree independent.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR AND BUILD_ACLNN_PACKAGE)
    project(bit_plane_transform_package LANGUAGES C CXX)
    find_package(ASC REQUIRED)
    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CANN_HOST_ARCH "${CMAKE_SYSTEM_PROCESSOR}-linux")
    set(ARCH32_COMPUTE_UNITS ascend910b ascend910_93)
    set(ARCH35_COMPUTE_UNITS ascend950)
    set(OP_COMPILE_JOBS 4 CACHE STRING "Concurrent ASC jobs")
    set(package_name bit_plane_transform_custom)
    npu_op_package(${package_name} TYPE RUN CONFIG INSTALL_PATH "${CMAKE_BINARY_DIR}")
    add_subdirectory(op_host)
    add_subdirectory(op_kernel)
    return()
endif()

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(cann_crypto_bit_plane_transform_aclnn LANGUAGES CXX)
    include(CTest)
    option(CANN_BUILD_TESTS "Build BitPlaneTransform tests" "${BUILD_TESTING}")
    option(CANN_BUILD_DEVICE "Build BitPlaneTransform for Ascend" OFF)
endif()

if(CANN_BUILD_DEVICE)
    include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CryptoAscend.cmake")
    crypto_check_soc(BitPlaneTransform ascend910b ascend910_93)
    set(opp_dir "${CMAKE_CURRENT_BINARY_DIR}/opp")
    set(vendor_dir "${opp_dir}/packages/vendors/bit_plane_transform_custom")
    add_custom_target(bit_plane_transform_aclnn_package ALL
        COMMAND "${CMAKE_COMMAND}" -S "${CMAKE_CURRENT_SOURCE_DIR}" -B "${opp_dir}"
                -DBUILD_ACLNN_PACKAGE=ON -DASCEND_COMPUTE_UNIT=${ASCEND_COMPUTE_UNIT}
                "-DCMAKE_PREFIX_PATH=${ASCEND_CANN_PACKAGE_PATH}"
        COMMAND "${CMAKE_COMMAND}" --build "${opp_dir}" --target all --parallel 4
        COMMAND "${CMAKE_COMMAND}" --build "${opp_dir}" --target binary --parallel 4
        COMMAND "${CMAKE_COMMAND}" --build "${opp_dir}" --target package --parallel 4
        COMMAND "${CMAKE_COMMAND}" --build "${opp_dir}" --target install --parallel 4
        VERBATIM)
endif()

if(CANN_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
