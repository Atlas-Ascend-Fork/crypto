# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
cmake_minimum_required(VERSION 3.16)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(cann_crypto_sm2_private_engine LANGUAGES CXX)
    include(CTest)
endif()
option(CANN_BUILD_DEVICE "Build native SM2 private arithmetic" OFF)
get_filename_component(SM2_ENGINE_REPO "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
if(CANN_BUILD_DEVICE)
    include("${SM2_ENGINE_REPO}/src/primitives/sm2/cmake/Sm2Device.cmake")
    cann_crypto_enable_sm2_device()
endif()
if(NOT TARGET cann_crypto_uint256)
    add_subdirectory("${SM2_ENGINE_REPO}/src/math/uint256" "${CMAKE_CURRENT_BINARY_DIR}/uint256")
endif()
add_library(cann_crypto_sm2_private_engine OBJECT op_host/random.cpp)
target_compile_features(cann_crypto_sm2_private_engine PUBLIC cxx_std_17)
target_link_libraries(cann_crypto_sm2_private_engine PRIVATE cann_crypto_uint256)
target_include_directories(cann_crypto_sm2_private_engine PRIVATE "${SM2_ENGINE_REPO}/include")
set_target_properties(cann_crypto_sm2_private_engine PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
if(CANN_BUILD_DEVICE)
    target_sources(cann_crypto_sm2_private_engine PRIVATE op_host/device_runtime.cpp op_host/device_dispatch.cpp op_kernel/sign_batch.asc op_kernel/encrypt_batch.asc op_kernel/decrypt_batch.asc)
    target_compile_definitions(cann_crypto_sm2_private_engine PRIVATE CANN_CRYPTO_SM2_HAS_NPU=1)
    cann_crypto_configure_sm2_device_target(cann_crypto_sm2_private_engine)
    set_target_properties(cann_crypto_sm2_private_engine PROPERTIES LINKER_LANGUAGE ASC)
endif()
