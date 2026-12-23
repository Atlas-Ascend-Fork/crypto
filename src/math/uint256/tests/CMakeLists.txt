# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
add_executable(uint256_cpu_test ut/op_host/test_uint256_cpu.cpp)
target_link_libraries(uint256_cpu_test PRIVATE cann_crypto_uint256)
# Only tests know about SM2; the math library has no algorithm-layer dependency.
target_include_directories(uint256_cpu_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../..")
add_test(NAME uint256_cpu COMMAND uint256_cpu_test)

option(CRYPTO_UINT256_OPENSSL_TESTS "Run independent OpenSSL BIGNUM differential tests" OFF)
if(CRYPTO_UINT256_OPENSSL_TESTS)
    find_package(OpenSSL 1.1.1 REQUIRED COMPONENTS Crypto)
    add_executable(uint256_openssl_test ut/op_host/test_uint256_openssl.cpp)
    target_link_libraries(uint256_openssl_test PRIVATE cann_crypto_uint256 OpenSSL::Crypto)
    target_include_directories(uint256_openssl_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../..")
    add_test(NAME uint256_openssl COMMAND uint256_openssl_test)
endif()
