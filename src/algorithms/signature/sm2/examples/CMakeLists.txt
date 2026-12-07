# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
cmake_minimum_required(VERSION 3.16)
project(sm2_consumer LANGUAGES C)
find_package(CannCryptoSm2 0.3 CONFIG REQUIRED)
option(SM2_EXAMPLE_NPU "Enable --npu and initialize caller-owned ACL resources" OFF)
add_executable(sm2_example sm2.c)
set_target_properties(sm2_example PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON)
target_link_libraries(sm2_example PRIVATE CannCrypto::sm2)
if(SM2_EXAMPLE_NPU)
    find_path(SM2_SECUREC_INCLUDE securec.h HINTS "${CANN_SECUREC_ROOT}/include" "$ENV{ASCEND_TOOLKIT_HOME}/include" "$ENV{ASCEND_INSTALL_PATH}/include" "$ENV{ASCEND_HOME_PATH}/include")
    find_library(SM2_SECUREC_LIBRARY NAMES c_sec boundscheck securec HINTS "${CANN_SECUREC_ROOT}/lib" "${CANN_SECUREC_ROOT}/lib64" "$ENV{ASCEND_TOOLKIT_HOME}/lib64" "$ENV{ASCEND_INSTALL_PATH}/lib64" "$ENV{ASCEND_HOME_PATH}/lib64")
    if(NOT SM2_SECUREC_INCLUDE OR NOT SM2_SECUREC_LIBRARY)
        message(FATAL_ERROR "NPU example requires an existing secure-C installation")
    endif()
    target_include_directories(sm2_example PRIVATE "${SM2_SECUREC_INCLUDE}")
    target_link_libraries(sm2_example PRIVATE "${SM2_SECUREC_LIBRARY}")
    if(NOT CannCryptoSm2_NPU_AVAILABLE)
        message(FATAL_ERROR "Install an NPU-enabled CannCryptoSm2 package first")
    endif()
    find_path(SM2_ACL_INCLUDE acl/acl_rt.h HINTS
        "$ENV{ASCEND_TOOLKIT_HOME}/include" "$ENV{ASCEND_INSTALL_PATH}/include" "$ENV{ASCEND_HOME_PATH}/include")
    find_library(SM2_ACL_LIBRARY ascendcl HINTS
        "$ENV{ASCEND_TOOLKIT_HOME}/lib64" "$ENV{ASCEND_INSTALL_PATH}/lib64" "$ENV{ASCEND_HOME_PATH}/lib64")
    if(NOT SM2_ACL_INCLUDE OR NOT SM2_ACL_LIBRARY)
        message(FATAL_ERROR "Load the CANN environment before configuring the NPU example")
    endif()
    target_include_directories(sm2_example PRIVATE "${SM2_ACL_INCLUDE}")
    target_link_libraries(sm2_example PRIVATE "${SM2_ACL_LIBRARY}")
    target_compile_definitions(sm2_example PRIVATE SM2_EXAMPLE_NPU=1)
endif()
enable_testing()
add_test(NAME sm2_installed_contract COMMAND sm2_example)
if(SM2_EXAMPLE_NPU)
    add_test(NAME sm2_installed_roundtrip COMMAND sm2_example --npu)
    set_tests_properties(sm2_installed_roundtrip PROPERTIES LABELS device RUN_SERIAL TRUE TIMEOUT 1200)
endif()
