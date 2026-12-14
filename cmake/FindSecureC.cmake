# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
set(CANN_SECUREC_ROOT "" CACHE PATH "Existing secure-C installation")
set(_securec_roots "${CANN_SECUREC_ROOT}" "${ASCEND_CANN_PACKAGE_PATH}"
    "$ENV{ASCEND_HOME_PATH}" "$ENV{ASCEND_TOOLKIT_HOME}" "$ENV{ASCEND_INSTALL_PATH}")
find_path(CANN_SECUREC_INCLUDE_DIR securec.h HINTS ${_securec_roots} PATH_SUFFIXES include)
find_library(CANN_SECUREC_LIBRARY NAMES c_sec boundscheck securec HINTS ${_securec_roots}
    PATH_SUFFIXES lib lib64)
unset(_securec_roots)
include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(SecureC
    REQUIRED_VARS CANN_SECUREC_INCLUDE_DIR CANN_SECUREC_LIBRARY
    REASON_FAILURE_MESSAGE "Set CANN_SECUREC_ROOT to an existing secure-C installation")
if(SecureC_FOUND AND NOT TARGET CannCrypto::securec)
    add_library(CannCrypto::securec UNKNOWN IMPORTED GLOBAL)
    set_target_properties(CannCrypto::securec PROPERTIES
        IMPORTED_LOCATION "${CANN_SECUREC_LIBRARY}"
        INTERFACE_INCLUDE_DIRECTORIES "${CANN_SECUREC_INCLUDE_DIR}")
endif()
