# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
include_guard(GLOBAL)
include("${CMAKE_CURRENT_LIST_DIR}/../../../../cmake/CryptoAscend.cmake")

macro(cann_crypto_enable_sm2_device)
    crypto_check_soc(SM2 ascend910b)
    set(CRYPTO_SM2_NPU_ARCH "dav-2201" CACHE STRING "SM2 AI Core architecture for Ascend 910B")
    if(NOT CRYPTO_SM2_NPU_ARCH STREQUAL "dav-2201")
        message(FATAL_ERROR "All SM2 kernels require dav-2201 / Ascend 910B in this implementation")
    endif()
    crypto_enable_asc()
endmacro()

function(cann_crypto_configure_sm2_device_target target)
    find_path(CANN_SM2_ACL_INCLUDE acl/acl_rt.h HINTS ${CRYPTO_SDK_INCLUDE_HINTS})
    find_path(CANN_SM2_PLATFORM_INCLUDE tiling/platform/platform_ascendc.h HINTS ${CRYPTO_SDK_INCLUDE_HINTS})
    find_library(CANN_SM2_ASCENDCL ascendcl HINTS ${CRYPTO_SDK_LIBRARY_HINTS})
    find_library(CANN_SM2_PLATFORM platform HINTS ${CRYPTO_SDK_LIBRARY_HINTS})
    find_library(CANN_SM2_TILING tiling_api HINTS ${CRYPTO_SDK_LIBRARY_HINTS})
    foreach(required CANN_SM2_ACL_INCLUDE CANN_SM2_PLATFORM_INCLUDE
                     CANN_SM2_ASCENDCL CANN_SM2_PLATFORM CANN_SM2_TILING)
        if(NOT ${required})
            message(FATAL_ERROR "Missing ${required}: load the matching CANN environment before configuring SM2")
        endif()
    endforeach()
    target_include_directories(${target} PRIVATE "${CANN_SM2_ACL_INCLUDE}" "${CANN_SM2_PLATFORM_INCLUDE}")
    target_link_libraries(${target} PRIVATE
        "${CANN_SM2_ASCENDCL}" "${CANN_SM2_PLATFORM}" "${CANN_SM2_TILING}" ${CMAKE_DL_LIBS})
    target_compile_options(${target} PRIVATE
        $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=${CRYPTO_SM2_NPU_ARCH}>
        $<$<COMPILE_LANGUAGE:ASC>:-std=c++17>
        $<$<COMPILE_LANGUAGE:ASC>:-O2>)
endfunction()
