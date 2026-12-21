# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

add_subdirectory(ut/op_host)
if(CANN_BUILD_DEVICE)
    add_executable(gf2_poly_device_test st/test_gf2_poly_device.cpp)
    target_compile_features(gf2_poly_device_test PRIVATE cxx_std_17)
    target_compile_options(gf2_poly_device_test PRIVATE -Wall -Wextra -Werror)
    target_link_libraries(gf2_poly_device_test PRIVATE
        cann_crypto_gf2_poly_device cann_crypto_gf2_poly "${GF2_POLY_ASCENDCL}")
    add_test(NAME gf2_poly_device COMMAND gf2_poly_device_test)
    set_tests_properties(gf2_poly_device PROPERTIES LABELS "st;device" RESOURCE_LOCK ascend_device TIMEOUT 600)
endif()
