# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

set(GF2_POLY_MODULE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
find_path(GF2_POLY_ACL_INCLUDE acl/acl.h HINTS ${CRYPTO_SDK_INCLUDE_HINTS})
find_path(GF2_POLY_PLATFORM_INCLUDE tiling/platform/platform_ascendc.h HINTS ${CRYPTO_SDK_INCLUDE_HINTS})
find_library(GF2_POLY_ASCENDCL ascendcl HINTS ${CRYPTO_SDK_LIBRARY_HINTS})
find_library(GF2_POLY_PLATFORM platform HINTS ${CRYPTO_SDK_LIBRARY_HINTS})
find_library(GF2_POLY_TILING tiling_api HINTS ${CRYPTO_SDK_LIBRARY_HINTS})
foreach(required GF2_POLY_ACL_INCLUDE GF2_POLY_PLATFORM_INCLUDE GF2_POLY_ASCENDCL GF2_POLY_PLATFORM GF2_POLY_TILING)
    if(NOT ${required})
        message(FATAL_ERROR "Missing ${required}. Load the CANN environment before configuring.")
    endif()
endforeach()

add_library(cann_crypto_gf2_poly_device SHARED
    "${GF2_POLY_MODULE_DIR}/op_host/gf2_poly_npu_launch.cpp"
    "${GF2_POLY_MODULE_DIR}/op_kernel/gf2_poly_launch.asc")
set_target_properties(cann_crypto_gf2_poly_device PROPERTIES LINKER_LANGUAGE ASC POSITION_INDEPENDENT_CODE ON)
target_compile_features(cann_crypto_gf2_poly_device PUBLIC cxx_std_17)
target_compile_options(cann_crypto_gf2_poly_device PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=${CRYPTO_NPU_ARCH}>
    $<$<COMPILE_LANGUAGE:ASC>:-std=c++17>)
target_include_directories(cann_crypto_gf2_poly_device PUBLIC
    "${GF2_POLY_MODULE_DIR}" "${GF2_POLY_MODULE_DIR}/op_host"
    "${GF2_POLY_ACL_INCLUDE}" "${GF2_POLY_PLATFORM_INCLUDE}")
target_link_libraries(cann_crypto_gf2_poly_device PUBLIC cann_crypto_gf2_poly
    PRIVATE "${GF2_POLY_ASCENDCL}" "${GF2_POLY_PLATFORM}" "${GF2_POLY_TILING}")

add_executable(gf2_poly_kernellaunch_example "${GF2_POLY_MODULE_DIR}/examples/main.cpp")
target_compile_features(gf2_poly_kernellaunch_example PRIVATE cxx_std_17)
target_compile_options(gf2_poly_kernellaunch_example PRIVATE -Wall -Wextra -Werror)
target_link_libraries(gf2_poly_kernellaunch_example PRIVATE
    cann_crypto_gf2_poly_device cann_crypto_gf2_poly "${GF2_POLY_ASCENDCL}")

install(TARGETS cann_crypto_gf2_poly cann_crypto_gf2_poly_device gf2_poly_kernellaunch_example
    LIBRARY DESTINATION lib ARCHIVE DESTINATION lib RUNTIME DESTINATION bin)
install(FILES "${GF2_POLY_MODULE_DIR}/op_host/gf2_poly_internal.h"
    DESTINATION include/cann_crypto/gf2_poly)
install(FILES "${GF2_POLY_MODULE_DIR}/op_kernel/gf2_poly_tiling_data.h"
    DESTINATION include/cann_crypto/gf2_poly/op_kernel)
