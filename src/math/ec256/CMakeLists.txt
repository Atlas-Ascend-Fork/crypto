# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
cmake_minimum_required(VERSION 3.16)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(cann_crypto_ec256 LANGUAGES CXX)
    include(CTest)
endif()
if(NOT TARGET cann_crypto_uint256)
    add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../uint256" "${CMAKE_CURRENT_BINARY_DIR}/uint256")
endif()
add_library(cann_crypto_ec256 STATIC op_host/ec256_cpu.cpp)
target_compile_features(cann_crypto_ec256 PUBLIC cxx_std_17)
target_include_directories(cann_crypto_ec256 PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(cann_crypto_ec256 PUBLIC cann_crypto_uint256)
set_target_properties(cann_crypto_ec256 PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
foreach(target cann_crypto_ec256 ec256_cpu_test ec256_openssl_test)
    if(TARGET ${target})
        if(MSVC)
            target_compile_options(${target} PRIVATE /W4)
        else()
            target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Werror)
        endif()
    endif()
endforeach()
