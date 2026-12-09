# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
include_guard(GLOBAL)
if(NOT TARGET CannCrypto::securec)
    set(CANN_SECUREC_ROOT "" CACHE PATH "Existing secure-C installation (never downloaded by this build)")
    find_path(CANN_SECUREC_INCLUDE_DIR securec.h HINTS
        "${CANN_SECUREC_ROOT}/include" "$ENV{ASCEND_TOOLKIT_HOME}/include"
        "$ENV{ASCEND_INSTALL_PATH}/include" "$ENV{ASCEND_HOME_PATH}/include")
    find_library(CANN_SECUREC_LIBRARY NAMES c_sec boundscheck securec HINTS
        "${CANN_SECUREC_ROOT}/lib" "${CANN_SECUREC_ROOT}/lib64"
        "$ENV{ASCEND_TOOLKIT_HOME}/lib64" "$ENV{ASCEND_INSTALL_PATH}/lib64" "$ENV{ASCEND_HOME_PATH}/lib64")
    if(NOT CANN_SECUREC_INCLUDE_DIR OR NOT CANN_SECUREC_LIBRARY)
        message(FATAL_ERROR "securec.h and secure-C library required: set CANN_SECUREC_ROOT or CANN_SECUREC_INCLUDE_DIR/CANN_SECUREC_LIBRARY")
    endif()
    add_library(CannCrypto::securec UNKNOWN IMPORTED GLOBAL)
    set_target_properties(CannCrypto::securec PROPERTIES
        IMPORTED_LOCATION "${CANN_SECUREC_LIBRARY}"
        INTERFACE_INCLUDE_DIRECTORIES "${CANN_SECUREC_INCLUDE_DIR}")
endif()
