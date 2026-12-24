# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

add_executable(rns_poly_fhe_host_ut test_rns_poly_fhe_host.cpp)
target_compile_features(rns_poly_fhe_host_ut PRIVATE cxx_std_17)
target_compile_options(rns_poly_fhe_host_ut PRIVATE -Wall -Wextra -Wpedantic -Werror)
target_include_directories(rns_poly_fhe_host_ut PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../..")
target_link_libraries(rns_poly_fhe_host_ut PRIVATE cann_crypto_rns_poly_fhe)

add_test(NAME rns_poly_fhe_host COMMAND rns_poly_fhe_host_ut)
set_tests_properties(rns_poly_fhe_host PROPERTIES LABELS "ut;host")

add_test(
    NAME rns_poly_fhe_kat_py
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/test_rns_poly_fhe_kat.py"
)
set_tests_properties(rns_poly_fhe_kat_py PROPERTIES LABELS "ut;host")
