# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

add_executable(gf2_poly_host_test test_gf2_poly_host.cpp)
target_compile_features(gf2_poly_host_test PRIVATE cxx_std_17)
target_link_libraries(gf2_poly_host_test PRIVATE cann_crypto_gf2_poly)
if(MSVC)
    target_compile_options(gf2_poly_host_test PRIVATE /W4)
else()
    target_compile_options(gf2_poly_host_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()
add_test(NAME gf2_poly_host COMMAND gf2_poly_host_test)
set_tests_properties(gf2_poly_host PROPERTIES LABELS "ut;host_ut")
