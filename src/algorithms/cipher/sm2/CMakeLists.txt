# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
cmake_minimum_required(VERSION 3.16)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(cann_crypto_sm2_cipher VERSION 0.3.0 LANGUAGES C CXX)
    include(CTest)
endif()
option(CANN_BUILD_TESTS "Build SM2 cipher API tests" ${BUILD_TESTING})
option(CANN_BUILD_DEVICE "Build native SM2 private operations" OFF)
get_filename_component(SM2_CIPHER_REPO "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)
# SM2 is one package. The repository's cipher-category discovery delegates to
# the same component; it never creates a second library or install target.
if(NOT TARGET cann_crypto_sm2_service)
    add_subdirectory("${SM2_CIPHER_REPO}/src/algorithms/signature/sm2" "${CMAKE_CURRENT_BINARY_DIR}/sm2")
endif()
