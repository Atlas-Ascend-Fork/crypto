# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
find_package(OpenSSL 1.1.1 REQUIRED COMPONENTS Crypto)
add_executable(sm4_model_test st/test_sm4.cpp ../op_host/sm4_api.cpp)
target_compile_features(sm4_model_test PRIVATE cxx_std_17)
target_compile_definitions(sm4_model_test PRIVATE CANN_CRYPTO_SM4_HAS_NPU=1)
target_include_directories(sm4_model_test PRIVATE "${SM4_ROOT}/include")
target_link_libraries(sm4_model_test PRIVATE OpenSSL::Crypto)
add_test(NAME sm4_model COMMAND sm4_model_test)
set_tests_properties(sm4_model PROPERTIES LABELS "host;sm4" TIMEOUT 120)

add_executable(sm4_c_consumer ut/op_host/test_sm4_consumer.c)
target_compile_features(sm4_c_consumer PRIVATE c_std_11)
target_link_libraries(sm4_c_consumer PRIVATE CannCrypto::sm4)
if(NOT CANN_BUILD_DEVICE)
    target_compile_definitions(sm4_c_consumer PRIVATE SM4_EXPECT_HOST_ONLY=1)
endif()
add_test(NAME sm4_public_c COMMAND sm4_c_consumer)
set_tests_properties(sm4_public_c PROPERTIES LABELS "host;sm4")

# Exercise the production Host scheduler using a mock CANN runtime.
add_executable(sm4_runtime_test ut/op_host/test_sm4_runtime.cpp ../op_host/sm4_runtime.cpp)
target_compile_features(sm4_runtime_test PRIVATE cxx_std_17)
target_include_directories(sm4_runtime_test BEFORE PRIVATE "${SM4_ROOT}/include" "${CMAKE_CURRENT_SOURCE_DIR}/ut/op_host/stubs")
add_test(NAME sm4_runtime COMMAND sm4_runtime_test)
set_tests_properties(sm4_runtime PROPERTIES LABELS "host;sm4")

if(CANN_BUILD_DEVICE)
    add_executable(sm4_npu_test st/test_sm4.cpp)
    target_compile_features(sm4_npu_test PRIVATE cxx_std_17)
    target_compile_definitions(sm4_npu_test PRIVATE SM4_TEST_NATIVE=1)
    target_include_directories(sm4_npu_test PRIVATE "${SM4_ACL_INCLUDE}")
    target_link_libraries(sm4_npu_test PRIVATE CannCrypto::sm4 OpenSSL::Crypto "${SM4_ASCENDCL}")
    add_test(NAME sm4_npu COMMAND sm4_npu_test)
    set_tests_properties(sm4_npu PROPERTIES LABELS "device;sm4" RUN_SERIAL TRUE TIMEOUT 300)
endif()
