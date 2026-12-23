# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
cmake_minimum_required(VERSION 3.16)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(cann_crypto_sm3_cpu LANGUAGES CXX)
endif()
list(PREPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake")
find_package(SecureC REQUIRED)
add_library(cann_crypto_sm3_cpu STATIC op_host/sm3_cpu.cpp)
target_link_libraries(cann_crypto_sm3_cpu PUBLIC CannCrypto::securec)
target_compile_features(cann_crypto_sm3_cpu PUBLIC cxx_std_17)
target_include_directories(cann_crypto_sm3_cpu PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/op_host")
set_target_properties(cann_crypto_sm3_cpu PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(MSVC)
    target_compile_options(cann_crypto_sm3_cpu PRIVATE /W4)
else()
    target_compile_options(cann_crypto_sm3_cpu PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()
