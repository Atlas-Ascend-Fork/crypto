# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
include_guard(GLOBAL)
macro(cann_crypto_enable_ascend_910b)
    if(DEFINED ASCEND_COMPUTE_UNIT AND NOT ASCEND_COMPUTE_UNIT STREQUAL "ascend910b")
        message(FATAL_ERROR "SM2 currently validates ascend910b / CANN 9.0 only")
    endif()
    set(CRYPTO_SM2_NPU_ARCH "dav-2201" CACHE STRING "SM2 AI Core architecture for Ascend 910B")
    if(NOT CRYPTO_SM2_NPU_ARCH STREQUAL "dav-2201")
        message(FATAL_ERROR "All SM2 kernels require dav-2201 / Ascend 910B in this implementation")
    endif()
    if(NOT CMAKE_ASC_COMPILER_LOADED)
        set(CANN_SM2_SAVED_CXX_RELEASE "${CMAKE_CXX_FLAGS_RELEASE}")
        set(CANN_SM2_SAVED_C_RELEASE "${CMAKE_C_FLAGS_RELEASE}")
        set(CMAKE_ASC_RUN_MODE npu CACHE STRING "SM2 device execution mode")
        find_package(ASC REQUIRED HINTS
            "$ENV{ASCEND_TOOLKIT_HOME}/compiler/tikcpp/ascendc_kernel_cmake"
            "$ENV{ASCEND_INSTALL_PATH}/compiler/tikcpp/ascendc_kernel_cmake"
            "$ENV{ASCEND_HOME_PATH}/compiler/tikcpp/ascendc_kernel_cmake")
        enable_language(ASC)
        if(NOT CMAKE_SHARED_LIBRARY_RUNTIME_ASC_FLAG)
            set(CMAKE_SHARED_LIBRARY_RUNTIME_ASC_FLAG "-Wl,-rpath,")
            set(CMAKE_SHARED_LIBRARY_RUNTIME_ASC_FLAG_SEP ":")
        endif()
        set(CMAKE_CXX_FLAGS_RELEASE "${CANN_SM2_SAVED_CXX_RELEASE}")
        set(CMAKE_C_FLAGS_RELEASE "${CANN_SM2_SAVED_C_RELEASE}")
    endif()
endmacro()

# Keep verification, private operations and native arithmetic regression on
# the same SDK search paths and compiler target. No SDK lookup in host builds.
function(cann_crypto_configure_sm2_device_target target)
    find_path(CANN_SM2_ACL_INCLUDE acl/acl_rt.h HINTS
        "$ENV{ASCEND_TOOLKIT_HOME}/include" "$ENV{ASCEND_INSTALL_PATH}/include"
        "$ENV{ASCEND_HOME_PATH}/include")
    find_path(CANN_SM2_PLATFORM_INCLUDE tiling/platform/platform_ascendc.h HINTS
        "$ENV{ASCEND_TOOLKIT_HOME}/include" "$ENV{ASCEND_TOOLKIT_HOME}/include/experiment"
        "$ENV{ASCEND_INSTALL_PATH}/include" "$ENV{ASCEND_INSTALL_PATH}/include/experiment"
        "$ENV{ASCEND_HOME_PATH}/include" "$ENV{ASCEND_HOME_PATH}/include/experiment")
    set(sm2_sdk_libraries
        "$ENV{ASCEND_TOOLKIT_HOME}/lib64" "$ENV{ASCEND_INSTALL_PATH}/lib64"
        "$ENV{ASCEND_HOME_PATH}/lib64")
    find_library(CANN_SM2_ASCENDCL ascendcl HINTS ${sm2_sdk_libraries})
    find_library(CANN_SM2_PLATFORM platform HINTS ${sm2_sdk_libraries})
    find_library(CANN_SM2_TILING tiling_api HINTS ${sm2_sdk_libraries})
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
