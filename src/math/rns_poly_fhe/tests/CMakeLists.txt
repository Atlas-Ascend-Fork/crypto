# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

find_package(Python3 3.9 REQUIRED COMPONENTS Interpreter)
add_subdirectory(ut)

if(CANN_BUILD_DEVICE)
    add_executable(rns_poly_fhe_device_st st/test_rns_poly_fhe_device.cpp)
    target_compile_features(rns_poly_fhe_device_st PRIVATE cxx_std_17)
    target_compile_options(rns_poly_fhe_device_st PRIVATE -Wall -Wextra -Werror)
    target_include_directories(rns_poly_fhe_device_st PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(rns_poly_fhe_device_st PRIVATE cann_crypto_rns_poly_fhe_device ascendcl)
    target_link_options(rns_poly_fhe_device_st PRIVATE
        "-Wl,-rpath,${CMAKE_BINARY_DIR}/lib"
        "-Wl,-rpath,${ASCEND_CANN_PACKAGE_PATH}/lib64"
    )
    add_test(NAME rns_poly_fhe_device_vector COMMAND rns_poly_fhe_device_st)
    add_test(NAME rns_poly_fhe_device_scalar COMMAND rns_poly_fhe_device_st)
    set_tests_properties(rns_poly_fhe_device_vector PROPERTIES LABELS "st;device")
    set_tests_properties(rns_poly_fhe_device_scalar PROPERTIES
        LABELS "st;device"
        ENVIRONMENT "CANN_RNS_POLY_FHE_OPTIMIZED=0"
    )
endif()
