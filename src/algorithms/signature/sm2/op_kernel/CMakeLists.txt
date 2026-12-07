# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ASC must already be enabled by the component or standalone test entry.
add_library(cann_crypto_sm2_npu STATIC sm2_verify.asc)
target_compile_features(cann_crypto_sm2_npu PUBLIC cxx_std_17)
target_include_directories(cann_crypto_sm2_npu PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/.."
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../../math/ec256"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../../math/uint256")
cann_crypto_configure_sm2_device_target(cann_crypto_sm2_npu)
set_target_properties(cann_crypto_sm2_npu PROPERTIES POSITION_INDEPENDENT_CODE ON)
