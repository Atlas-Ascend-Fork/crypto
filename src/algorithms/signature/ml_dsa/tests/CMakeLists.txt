# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

add_executable(ml_dsa_tiling_test ut/op_host/test_tiling.cpp)
target_compile_features(ml_dsa_tiling_test PRIVATE cxx_std_17)
target_include_directories(ml_dsa_tiling_test PRIVATE "../op_host" "../../../../math/pqc/op_host")
target_compile_options(ml_dsa_tiling_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME ml_dsa_tiling_test COMMAND ml_dsa_tiling_test)
