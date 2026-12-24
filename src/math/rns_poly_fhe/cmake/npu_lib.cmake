# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

set(RNS_POLY_FHE_MODULE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
if(NOT EXISTS "${ASCEND_CANN_PACKAGE_PATH}/include/acl/acl.h")
    message(FATAL_ERROR "Set ASCEND_CANN_PACKAGE_PATH to the installed CANN SDK")
endif()

# Map ASCEND_COMPUTE_UNIT to concrete SoC version when building with CANN 8.3 ascendc.cmake.
if(NOT DEFINED SOC_VERSION OR "${SOC_VERSION}" STREQUAL "")
    if(ASCEND_COMPUTE_UNIT STREQUAL "ascend950")
        set(SOC_VERSION "Ascend950PR_9579")
    elseif(ASCEND_COMPUTE_UNIT STREQUAL "ascend910_93")
        set(SOC_VERSION "Ascend910_9391")
    else()
        set(SOC_VERSION "Ascend910B3")
    endif()
endif()

find_library(RNS_POLY_FHE_UNIFIED_DLOG unified_dlog
    PATHS "${ASCEND_CANN_PACKAGE_PATH}/lib64"
    NO_DEFAULT_PATH)
set(_rns_poly_fhe_extra_cann_libs)
if(RNS_POLY_FHE_UNIFIED_DLOG)
    list(APPEND _rns_poly_fhe_extra_cann_libs "${RNS_POLY_FHE_UNIFIED_DLOG}")
endif()

if(RNS_POLY_FHE_USE_ASC)
    # CANN 9.0+ native ASC language build (matches cann/crypto CI).
    add_library(cann_crypto_rns_poly_fhe_device SHARED
        "${RNS_POLY_FHE_MODULE_DIR}/op_host/rns_poly_fhe_tiling.cpp"
        "${RNS_POLY_FHE_MODULE_DIR}/op_host/rns_poly_fhe_runtime.cpp"
        "${RNS_POLY_FHE_MODULE_DIR}/op_kernel/rns_poly_fhe_launch.asc"
    )
    set_target_properties(cann_crypto_rns_poly_fhe_device PROPERTIES
        LINKER_LANGUAGE ASC
        POSITION_INDEPENDENT_CODE ON
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
    )
    target_compile_features(cann_crypto_rns_poly_fhe_device PUBLIC cxx_std_17)
    target_compile_definitions(cann_crypto_rns_poly_fhe_device PRIVATE CANN_CRYPTO_RNS_POLY_FHE_USE_ASC)
    target_compile_options(cann_crypto_rns_poly_fhe_device PRIVATE
        $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=${CRYPTO_NPU_ARCH}>
    )
    target_include_directories(cann_crypto_rns_poly_fhe_device PUBLIC
        "${RNS_POLY_FHE_MODULE_DIR}"
        "${RNS_POLY_FHE_MODULE_DIR}/op_host"
        "${RNS_POLY_FHE_MODULE_DIR}/op_kernel"
        "${ASCEND_CANN_PACKAGE_PATH}/include"
    )
    target_link_directories(cann_crypto_rns_poly_fhe_device PUBLIC "${ASCEND_CANN_PACKAGE_PATH}/lib64")
    target_link_libraries(cann_crypto_rns_poly_fhe_device PRIVATE
        ascendcl tiling_api register platform dl ${_rns_poly_fhe_extra_cann_libs}
    )
else()
    # CANN 8.3.x ascendc.cmake build (verified on Ascend 910B3 with CANN 8.3.RC1).
    # Keep one __global__ __aicore__ entry per TU for CANN 8.3 ELF registration metadata.
    set(_ascendc_cmake "${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
    if(NOT EXISTS "${_ascendc_cmake}")
        message(FATAL_ERROR
            "Neither CANN 9 ASC language nor CANN 8.3 ascendc.cmake found under ${ASCEND_CANN_PACKAGE_PATH}")
    endif()
    include("${_ascendc_cmake}")

    ascendc_library(cann_crypto_rns_poly_fhe_kernels STATIC
        "${RNS_POLY_FHE_MODULE_DIR}/op_kernel/rns_binary_scalar_u32.cpp"
        "${RNS_POLY_FHE_MODULE_DIR}/op_kernel/rns_binary_vector_u32.cpp"
        "${RNS_POLY_FHE_MODULE_DIR}/op_kernel/rns_ct_mul_scalar_u32.cpp"
        "${RNS_POLY_FHE_MODULE_DIR}/op_kernel/rns_ct_mul_vector_u32.cpp"
        "${RNS_POLY_FHE_MODULE_DIR}/op_kernel/rns_ct_square_vector_u32.cpp"
        "${RNS_POLY_FHE_MODULE_DIR}/op_kernel/rns_mac_scalar_u32.cpp"
        "${RNS_POLY_FHE_MODULE_DIR}/op_kernel/rns_mac_vector_u32.cpp"
        "${RNS_POLY_FHE_MODULE_DIR}/op_kernel/rns_ks_ip_scalar_u32.cpp"
        "${RNS_POLY_FHE_MODULE_DIR}/op_kernel/rns_ks_ip_vector_u32.cpp"
    )
    ascendc_include_directories(cann_crypto_rns_poly_fhe_kernels PRIVATE
        "${RNS_POLY_FHE_MODULE_DIR}/op_kernel"
    )

    add_library(cann_crypto_rns_poly_fhe_device SHARED
        "${RNS_POLY_FHE_MODULE_DIR}/op_host/rns_poly_fhe_tiling.cpp"
        "${RNS_POLY_FHE_MODULE_DIR}/op_host/rns_poly_fhe_runtime.cpp"
    )
    set_target_properties(cann_crypto_rns_poly_fhe_device PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
    )
    target_compile_features(cann_crypto_rns_poly_fhe_device PUBLIC cxx_std_17)
    target_include_directories(cann_crypto_rns_poly_fhe_device PUBLIC
        "${RNS_POLY_FHE_MODULE_DIR}"
        "${RNS_POLY_FHE_MODULE_DIR}/op_host"
        "${RNS_POLY_FHE_MODULE_DIR}/op_kernel"
        "${ASCEND_CANN_PACKAGE_PATH}/include"
    )
    target_link_directories(cann_crypto_rns_poly_fhe_device PUBLIC "${ASCEND_CANN_PACKAGE_PATH}/lib64")
    target_link_libraries(cann_crypto_rns_poly_fhe_device PRIVATE
        cann_crypto_rns_poly_fhe_kernels
        ascendcl tiling_api register platform dl ${_rns_poly_fhe_extra_cann_libs}
    )
endif()

add_executable(rns_poly_fhe_example "${RNS_POLY_FHE_MODULE_DIR}/examples/main.cpp")
target_compile_features(rns_poly_fhe_example PRIVATE cxx_std_17)
target_compile_options(rns_poly_fhe_example PRIVATE -Wall -Wextra -Werror)
target_link_libraries(rns_poly_fhe_example PRIVATE cann_crypto_rns_poly_fhe_device ascendcl)
target_link_options(rns_poly_fhe_example PRIVATE
    "-Wl,-rpath,${CMAKE_BINARY_DIR}/lib"
    "-Wl,-rpath,${ASCEND_CANN_PACKAGE_PATH}/lib64"
)
set_target_properties(rns_poly_fhe_example PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

install(TARGETS cann_crypto_rns_poly_fhe cann_crypto_rns_poly_fhe_device rns_poly_fhe_example
    LIBRARY DESTINATION lib ARCHIVE DESTINATION lib RUNTIME DESTINATION bin)
install(FILES
    "${RNS_POLY_FHE_MODULE_DIR}/op_host/rns_poly_fhe_internal.h"
    "${RNS_POLY_FHE_MODULE_DIR}/op_host/rns_poly_fhe_ops.h"
    DESTINATION include/cann_crypto/rns_poly_fhe)
install(FILES "${RNS_POLY_FHE_MODULE_DIR}/LICENSE" DESTINATION share/licenses/cann_crypto_rns_poly_fhe)
