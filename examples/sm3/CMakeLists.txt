# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
cmake_minimum_required(VERSION 3.16)
project(sm3_consumer LANGUAGES C)
find_package(CannCryptoSm3 CONFIG REQUIRED)
add_executable(sm3_consumer hash.c)
target_link_libraries(sm3_consumer PRIVATE CannCrypto::sm3)
include(CTest)
add_test(NAME sm3_consumer COMMAND sm3_consumer)
target_include_directories(sm3_consumer PRIVATE "$ENV{ASCEND_HOME_PATH}/include")
target_link_directories(sm3_consumer PRIVATE "$ENV{ASCEND_HOME_PATH}/lib64")
target_link_libraries(sm3_consumer PRIVATE ascendcl)
set_tests_properties(sm3_consumer PROPERTIES PASS_REGULAR_EXPRESSION "66c7f0f462eeedd9d1f2d46bdc10e4e24167c4875cf2f7a2297da02b8f4ba8e0")
