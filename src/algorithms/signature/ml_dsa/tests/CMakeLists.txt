# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

add_executable(test_ml_dsa_public_header ut/op_host/test_public_header.c)
target_link_libraries(test_ml_dsa_public_header PRIVATE cann_crypto_ml_dsa)
if(CANN_BUILD_DEVICE)
    target_link_libraries(test_ml_dsa_public_header PRIVATE runtime ascendc_runtime profapi unified_dlog mmpa c_sec)
endif()
target_compile_options(test_ml_dsa_public_header PRIVATE -Wall -Wextra -Werror)
add_test(NAME ml_dsa_public_header COMMAND test_ml_dsa_public_header)
set_tests_properties(ml_dsa_public_header PROPERTIES LABELS "host;ut")

if(NOT CANN_BUILD_DEVICE)
add_executable(test_ml_dsa_host ut/op_host/test_ml_dsa_host.cpp)
target_link_libraries(test_ml_dsa_host PRIVATE cann_crypto_ml_dsa)
target_include_directories(test_ml_dsa_host PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../pqc_shared")
target_compile_options(test_ml_dsa_host PRIVATE -Wall -Wextra -Werror)
add_test(NAME ml_dsa_host COMMAND test_ml_dsa_host)
set_tests_properties(ml_dsa_host PROPERTIES LABELS "host;ut")
endif()

if(CANN_BUILD_DEVICE)
    add_executable(test_ml_dsa_device st/test_ml_dsa_device.cpp)
    target_link_libraries(test_ml_dsa_device PRIVATE cann_crypto_ml_dsa ascendcl runtime ascendc_runtime profapi unified_dlog mmpa c_sec)
    target_include_directories(test_ml_dsa_device PRIVATE
        "${ASCEND_CANN_PACKAGE_PATH}/x86_64-linux/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/../op_host"
        "${CMAKE_CURRENT_SOURCE_DIR}/../op_kernel"
        "${CMAKE_CURRENT_SOURCE_DIR}/st"
        "${CMAKE_CURRENT_SOURCE_DIR}/../../../pqc_shared")
    target_link_directories(test_ml_dsa_device PRIVATE
        "${ASCEND_CANN_PACKAGE_PATH}/lib64"
        "${ASCEND_CANN_PACKAGE_PATH}/x86_64-linux/lib64")
    add_test(NAME ml_dsa_device COMMAND test_ml_dsa_device)
    set_tests_properties(ml_dsa_device PROPERTIES LABELS "device")

    set(ML_DSA_ACVP_PARTS
        "${CMAKE_CURRENT_SOURCE_DIR}/assets/ml_dsa_acvp.txt.part00"
        "${CMAKE_CURRENT_SOURCE_DIR}/assets/ml_dsa_acvp.txt.part01"
        "${CMAKE_CURRENT_SOURCE_DIR}/assets/ml_dsa_acvp.txt.part02"
        "${CMAKE_CURRENT_SOURCE_DIR}/assets/ml_dsa_acvp.txt.part03"
        "${CMAKE_CURRENT_SOURCE_DIR}/assets/ml_dsa_acvp.txt.part04"
        "${CMAKE_CURRENT_SOURCE_DIR}/assets/ml_dsa_acvp.txt.part05"
        "${CMAKE_CURRENT_SOURCE_DIR}/assets/ml_dsa_acvp.txt.part06"
        "${CMAKE_CURRENT_SOURCE_DIR}/assets/ml_dsa_acvp.txt.part07"
        "${CMAKE_CURRENT_SOURCE_DIR}/assets/ml_dsa_acvp.txt.part08")
    set(ML_DSA_ACVP_JOINED "${CMAKE_CURRENT_BINARY_DIR}/ml_dsa_acvp.txt")
    string(REPLACE ";" "|" ML_DSA_ACVP_PART_ARG "${ML_DSA_ACVP_PARTS}")
    add_custom_command(
        OUTPUT "${ML_DSA_ACVP_JOINED}"
        COMMAND "${CMAKE_COMMAND}"
            "-DOUT=${ML_DSA_ACVP_JOINED}"
            "-DPARTS=${ML_DSA_ACVP_PART_ARG}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/join_acvp.cmake"
        DEPENDS ${ML_DSA_ACVP_PARTS} "${CMAKE_CURRENT_SOURCE_DIR}/cmake/join_acvp.cmake"
        COMMENT "Join ML-DSA ACVP vector parts"
        VERBATIM)
    add_custom_target(ml_dsa_acvp_vectors DEPENDS "${ML_DSA_ACVP_JOINED}")

    add_executable(test_ml_dsa_kat st/test_ml_dsa_kat.cpp)
    add_dependencies(test_ml_dsa_kat ml_dsa_acvp_vectors)
    target_compile_definitions(test_ml_dsa_kat PRIVATE "ML_DSA_KAT_ASSET=\"${ML_DSA_ACVP_JOINED}\"")
    target_link_libraries(test_ml_dsa_kat PRIVATE cann_crypto_ml_dsa ascendcl runtime ascendc_runtime profapi unified_dlog mmpa c_sec)
    target_include_directories(test_ml_dsa_kat PRIVATE
        "${ASCEND_CANN_PACKAGE_PATH}/x86_64-linux/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/../../../pqc_shared")
    target_link_directories(test_ml_dsa_kat PRIVATE
        "${ASCEND_CANN_PACKAGE_PATH}/lib64"
        "${ASCEND_CANN_PACKAGE_PATH}/x86_64-linux/lib64")
    add_test(NAME ml_dsa_kat COMMAND test_ml_dsa_kat "${ML_DSA_ACVP_JOINED}")
    set_tests_properties(ml_dsa_kat PROPERTIES LABELS "device")

    add_executable(test_ml_dsa_latency st/test_ml_dsa_latency.cpp)
    target_link_libraries(test_ml_dsa_latency PRIVATE cann_crypto_ml_dsa ascendcl runtime ascendc_runtime profapi unified_dlog mmpa c_sec)
    target_include_directories(test_ml_dsa_latency PRIVATE
        "${ASCEND_CANN_PACKAGE_PATH}/x86_64-linux/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/../../../pqc_shared")
    target_link_directories(test_ml_dsa_latency PRIVATE
        "${ASCEND_CANN_PACKAGE_PATH}/lib64"
        "${ASCEND_CANN_PACKAGE_PATH}/x86_64-linux/lib64")
    add_test(NAME ml_dsa_latency COMMAND test_ml_dsa_latency)
    set_tests_properties(ml_dsa_latency PROPERTIES LABELS "device")
endif()
