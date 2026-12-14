# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

include_guard(GLOBAL)
option(CANN_BUILD_DEVICE "Build direct Ascend C kernel libraries" OFF)
include("${CMAKE_CURRENT_LIST_DIR}/../../../../cmake/CryptoAscend.cmake")

if(CANN_BUILD_DEVICE)
    if(NOT CMAKE_HOST_SYSTEM_NAME STREQUAL "Linux")
        message(FATAL_ERROR "Device compilation requires Linux and the CANN toolkit")
    endif()
    crypto_check_soc("Keccak and SHAKE" ascend910b ascend910_93)
    if(NOT EXISTS "${ASCEND_CANN_PACKAGE_PATH}/include/acl/acl.h")
        message(FATAL_ERROR "Set ASCEND_CANN_PACKAGE_PATH to the CANN installation directory")
    endif()
    crypto_prepare_asc()
endif()
