# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
cmake_minimum_required(VERSION 3.16)
include("${CMAKE_CURRENT_SOURCE_DIR}/../../../../../cmake/CryptoAscend.cmake")
crypto_check_soc(uint256 ascend910b)
crypto_prepare_asc()
project(uint256_device_validation LANGUAGES CXX)
crypto_enable_asc()
set(CMAKE_CXX_STANDARD 17)
include(CTest)
add_executable(uint256_device_test uint256_device_test.asc ../../op_host/uint256_cpu.cpp)
target_include_directories(uint256_device_test PRIVATE ../.. ../../op_kernel)
set_target_properties(uint256_device_test PROPERTIES LINKER_LANGUAGE ASC)
target_compile_options(uint256_device_test PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=${CRYPTO_NPU_ARCH}>
    $<$<COMPILE_LANGUAGE:ASC>:-std=c++17>)
if(BUILD_TESTING)
    add_test(NAME uint256_device COMMAND uint256_device_test)
    set_tests_properties(uint256_device PROPERTIES LABELS "npu;uint256" TIMEOUT 180)
endif()
