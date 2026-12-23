# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
cmake_minimum_required(VERSION 3.16)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(sm2_npu_validation LANGUAGES C CXX)
    include(CTest)
endif()
set(CMAKE_CXX_STANDARD 17)
get_filename_component(S "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
get_filename_component(ROOT "${S}/../../../.." ABSOLUTE)
include("${ROOT}/src/primitives/sm2/cmake/Sm2Device.cmake")
cann_crypto_enable_sm2_device()
if(NOT TARGET cann_crypto_sm2_npu)
    add_subdirectory("${S}/op_kernel" "${CMAKE_CURRENT_BINARY_DIR}/sm2_npu")
endif()
function(configure_npu_test target)
    cann_crypto_configure_sm2_device_target(${target})
    set_target_properties(${target} PROPERTIES LINKER_LANGUAGE ASC)
endfunction()
add_executable(sm2_npu_test sm2_npu_test.cpp
    "${S}/op_host/sm2_verify_cpu.cpp" "${S}/op_host/sm2_message_cpu.cpp"
    "${ROOT}/src/math/ec256/op_host/ec256_cpu.cpp"
    "${ROOT}/src/math/uint256/op_host/uint256_cpu.cpp" "${ROOT}/src/primitives/sm3/op_host/sm3_cpu.cpp")
list(PREPEND CMAKE_MODULE_PATH "${ROOT}/cmake")
find_package(SecureC REQUIRED)
target_include_directories(sm2_npu_test PRIVATE "${ROOT}/src/primitives/sm3/op_host")
target_link_libraries(sm2_npu_test PRIVATE cann_crypto_sm2_npu CannCrypto::securec)
configure_npu_test(sm2_npu_test)
add_test(NAME sm2_npu COMMAND sm2_npu_test)
set_tests_properties(sm2_npu PROPERTIES TIMEOUT 1200 RUN_SERIAL TRUE LABELS "device;npu;sm2")
add_executable(math_npu_test "${ROOT}/src/math/uint256/tests/st/math_npu_test.asc" "${ROOT}/src/math/uint256/op_host/uint256_cpu.cpp")
target_include_directories(math_npu_test PRIVATE "${S}" "${ROOT}/src/math/uint256")
configure_npu_test(math_npu_test)
add_test(NAME math_npu COMMAND math_npu_test)
set_tests_properties(math_npu PROPERTIES TIMEOUT 600 RUN_SERIAL TRUE LABELS "device;npu;uint256")
add_executable(ec_npu_test "${ROOT}/src/math/ec256/tests/st/ec_npu_test.asc" "${ROOT}/src/math/ec256/op_host/ec256_cpu.cpp" "${ROOT}/src/math/uint256/op_host/uint256_cpu.cpp")
target_include_directories(ec_npu_test PRIVATE "${S}" "${ROOT}/src/math/ec256" "${ROOT}/src/math/uint256")
configure_npu_test(ec_npu_test)
add_test(NAME ec_npu COMMAND ec_npu_test)
set_tests_properties(ec_npu PROPERTIES TIMEOUT 1200 RUN_SERIAL TRUE LABELS "device;npu;ec256")
