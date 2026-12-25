# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

set(NTT_MODULE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
set(NTT_FHE_KERNEL_DIR "${NTT_MODULE_DIR}/op_kernel/fhe")
if(NOT EXISTS "${ASCEND_CANN_PACKAGE_PATH}/include/acl/acl.h")
    message(FATAL_ERROR "Set ASCEND_CANN_PACKAGE_PATH to the installed CANN SDK")
endif()

if(NOT DEFINED SOC_VERSION OR "${SOC_VERSION}" STREQUAL "")
    if(ASCEND_COMPUTE_UNIT STREQUAL "ascend910_93")
        set(SOC_VERSION "Ascend910_9391")
    else()
        set(SOC_VERSION "Ascend910B3")
    endif()
endif()

find_library(NTT_UNIFIED_DLOG unified_dlog
    PATHS "${ASCEND_CANN_PACKAGE_PATH}/lib64"
    NO_DEFAULT_PATH)
set(_ntt_extra_cann_libs)
if(NTT_UNIFIED_DLOG)
    list(APPEND _ntt_extra_cann_libs "${NTT_UNIFIED_DLOG}")
endif()

if(NTT_USE_ASC)
    # CANN 9.0+ native ASC build: unified device library for PQC/28-bit RNS NTT and 31-bit FHE NTT/INTT.
    # Keep AIV-only, AIC-only, and MIX AIC:AIV=1:2 kernels in separate .asc TUs.
    add_library(cann_crypto_ntt_device SHARED
        "${NTT_MODULE_DIR}/op_host/ntt_npu_launch.cpp"
        "${NTT_MODULE_DIR}/op_host/ntt_fhe_runtime.cpp"
        "${NTT_MODULE_DIR}/op_kernel/ntt_launch.asc"
        "${NTT_FHE_KERNEL_DIR}/ntt_fhe_vector_launch.asc"
        "${NTT_FHE_KERNEL_DIR}/ntt_fhe_cube_batch_launch.asc"
        "${NTT_FHE_KERNEL_DIR}/ntt_fhe_cube_limb_launch.asc"
        "${NTT_FHE_KERNEL_DIR}/ntt_fhe_middle_ring_launch.asc"
        "${NTT_FHE_KERNEL_DIR}/ntt_fhe_finish_ring_launch.asc"
    )
    set_target_properties(cann_crypto_ntt_device PROPERTIES
        LINKER_LANGUAGE ASC
        POSITION_INDEPENDENT_CODE ON
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
    )
    target_compile_features(cann_crypto_ntt_device PUBLIC cxx_std_17)
    target_compile_definitions(cann_crypto_ntt_device PRIVATE
        CANN_CRYPTO_NTT_FHE_USE_ASC
        HAVE_WORKSPACE
        HAVE_TILING
    )
    target_compile_options(cann_crypto_ntt_device PRIVATE
        $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=${CRYPTO_NPU_ARCH}>
    )
    target_include_directories(cann_crypto_ntt_device PUBLIC
        "${NTT_MODULE_DIR}"
        "${NTT_MODULE_DIR}/op_host"
        "${NTT_FHE_KERNEL_DIR}"
        "${NTT_FHE_GENERATED_DIR}"
        "${ASCEND_CANN_PACKAGE_PATH}/include"
    )
    target_link_directories(cann_crypto_ntt_device PUBLIC "${ASCEND_CANN_PACKAGE_PATH}/lib64")
    target_link_libraries(cann_crypto_ntt_device PRIVATE
        cann_crypto_ntt ascendcl tiling_api register platform dl ${_ntt_extra_cann_libs}
    )

    add_executable(ntt_kernellaunch_example "${NTT_MODULE_DIR}/examples/main.cpp")
    target_compile_features(ntt_kernellaunch_example PRIVATE cxx_std_17)
    target_compile_options(ntt_kernellaunch_example PRIVATE -Wall -Wextra -Werror)
    target_link_libraries(ntt_kernellaunch_example PRIVATE cann_crypto_ntt_device cann_crypto_ntt ascendcl)
    set_target_properties(ntt_kernellaunch_example PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )
else()
    # CANN 8.3.x ascendc.cmake fallback for FHE 31-bit NTT/INTT (verified on Ascend 910B3 + CANN 8.3.RC1).
    set(_ascendc_cmake "${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
    if(NOT EXISTS "${_ascendc_cmake}")
        message(FATAL_ERROR
            "Neither CANN 9 ASC language nor CANN 8.3 ascendc.cmake found under ${ASCEND_CANN_PACKAGE_PATH}")
    endif()
    include("${_ascendc_cmake}")

    ascendc_library(cann_crypto_ntt_fhe_vector_kernels STATIC
        "${NTT_FHE_KERNEL_DIR}/ntt_scalar_u32.cpp"
        "${NTT_FHE_KERNEL_DIR}/vector_ntt_deep_u32.cpp"
        "${NTT_FHE_KERNEL_DIR}/vector_ntt_local_deep_u32.cpp"
        "${NTT_FHE_KERNEL_DIR}/bat_mat_ntt_u32.cpp"
        "${NTT_FHE_KERNEL_DIR}/mat_prepare_roots_u32.cpp"
        "${NTT_FHE_KERNEL_DIR}/mat_transpose_u32.cpp"
        "${NTT_FHE_KERNEL_DIR}/vector_mat_ntt_u32.cpp"
        "${NTT_FHE_KERNEL_DIR}/matrix_adapters.cpp"
        "${NTT_FHE_KERNEL_DIR}/fused_middle.cpp"
        "${NTT_FHE_KERNEL_DIR}/fused_middle_rowsums.cpp"
    )
    ascendc_include_directories(cann_crypto_ntt_fhe_vector_kernels PRIVATE
        "${NTT_FHE_KERNEL_DIR}"
        "${NTT_FHE_GENERATED_DIR}"
    )

    ascendc_library(cann_crypto_ntt_fhe_cube_kernels STATIC
        "${NTT_FHE_KERNEL_DIR}/bat_matmul_batch_int8.cpp"
        "${NTT_FHE_KERNEL_DIR}/matmul_limb_grid_int8.cpp"
    )
    ascendc_include_directories(cann_crypto_ntt_fhe_cube_kernels PRIVATE
        "${NTT_FHE_KERNEL_DIR}"
        "${NTT_FHE_GENERATED_DIR}"
    )
    ascendc_compile_definitions(cann_crypto_ntt_fhe_cube_kernels PRIVATE HAVE_WORKSPACE HAVE_TILING)

    ascendc_library(cann_crypto_ntt_fhe_handoff_kernels STATIC
        "${NTT_FHE_KERNEL_DIR}/matmul_middle_ring.cpp"
        "${NTT_FHE_KERNEL_DIR}/matmul_finish_ring.cpp"
    )
    ascendc_include_directories(cann_crypto_ntt_fhe_handoff_kernels PRIVATE
        "${NTT_FHE_KERNEL_DIR}"
        "${NTT_FHE_GENERATED_DIR}"
    )
    ascendc_compile_definitions(cann_crypto_ntt_fhe_handoff_kernels PRIVATE HAVE_WORKSPACE HAVE_TILING)

    add_library(cann_crypto_ntt_device SHARED "${NTT_MODULE_DIR}/op_host/ntt_fhe_runtime.cpp")
    set_target_properties(cann_crypto_ntt_device PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
    )
    target_compile_features(cann_crypto_ntt_device PUBLIC cxx_std_17)
    target_include_directories(cann_crypto_ntt_device PUBLIC
        "${NTT_MODULE_DIR}"
        "${NTT_MODULE_DIR}/op_host"
        "${NTT_FHE_KERNEL_DIR}"
        "${NTT_FHE_GENERATED_DIR}"
        "${ASCEND_CANN_PACKAGE_PATH}/include"
    )
    target_link_directories(cann_crypto_ntt_device PUBLIC "${ASCEND_CANN_PACKAGE_PATH}/lib64")
    target_link_libraries(cann_crypto_ntt_device PRIVATE
        cann_crypto_ntt
        cann_crypto_ntt_fhe_vector_kernels
        cann_crypto_ntt_fhe_cube_kernels
        cann_crypto_ntt_fhe_handoff_kernels
        ascendcl tiling_api register platform dl ${_ntt_extra_cann_libs}
    )
endif()

add_executable(ntt_fhe_example "${NTT_MODULE_DIR}/examples/fhe_main.cpp")
target_compile_features(ntt_fhe_example PRIVATE cxx_std_17)
target_compile_options(ntt_fhe_example PRIVATE -Wall -Wextra -Werror)
target_link_libraries(ntt_fhe_example PRIVATE cann_crypto_ntt_device cann_crypto_ntt ascendcl)
target_link_options(ntt_fhe_example PRIVATE
    "-Wl,-rpath,${CMAKE_BINARY_DIR}/lib"
    "-Wl,-rpath,${ASCEND_CANN_PACKAGE_PATH}/lib64"
)
set_target_properties(ntt_fhe_example PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

if(NTT_USE_ASC AND RUN_MODE STREQUAL "sim")
    set(NTT_SIM_LIB "${ASCEND_CANN_PACKAGE_PATH}/tools/simulator/Ascend910B1/lib")
    if(NOT EXISTS "${NTT_SIM_LIB}/libruntime_camodel.so")
        message(FATAL_ERROR "Camodel is missing for Ascend910B1")
    endif()
    set(NTT_SIM_COMPAT "${CMAKE_BINARY_DIR}/simulator_compat")
    file(MAKE_DIRECTORY "${NTT_SIM_COMPAT}")
    file(CREATE_LINK "${NTT_SIM_LIB}/libruntime_camodel.so" "${NTT_SIM_COMPAT}/libruntime.so" SYMBOLIC)
    file(CREATE_LINK "${NTT_SIM_LIB}/libnpu_drv_camodel.so" "${NTT_SIM_COMPAT}/libascend_hal.so" SYMBOLIC)
    file(CREATE_LINK "${NTT_SIM_LIB}/libnpu_drv.so" "${NTT_SIM_COMPAT}/libnpu_drv.so" SYMBOLIC)
    target_link_directories(cann_crypto_ntt_device PRIVATE "${NTT_SIM_COMPAT}" "${NTT_SIM_LIB}")
    target_link_directories(ntt_kernellaunch_example PRIVATE "${NTT_SIM_COMPAT}" "${NTT_SIM_LIB}")
    target_link_directories(ntt_fhe_example PRIVATE "${NTT_SIM_COMPAT}" "${NTT_SIM_LIB}")
    target_link_libraries(cann_crypto_ntt_device PRIVATE runtime_camodel npu_drv_camodel)
    target_link_libraries(ntt_kernellaunch_example PRIVATE runtime_camodel npu_drv_camodel)
    target_link_libraries(ntt_fhe_example PRIVATE runtime_camodel npu_drv_camodel)
    target_link_options(ntt_kernellaunch_example PRIVATE -Wl,--allow-shlib-undefined)
    target_link_options(ntt_fhe_example PRIVATE -Wl,--allow-shlib-undefined)
endif()

set(_ntt_install_targets cann_crypto_ntt cann_crypto_ntt_fhe_sim cann_crypto_ntt_device ntt_fhe_example)
if(NTT_USE_ASC)
    list(APPEND _ntt_install_targets ntt_kernellaunch_example)
endif()
install(TARGETS ${_ntt_install_targets}
    LIBRARY DESTINATION lib ARCHIVE DESTINATION lib RUNTIME DESTINATION bin)
install(FILES
    "${NTT_MODULE_DIR}/op_host/ntt_internal.h"
    "${NTT_MODULE_DIR}/op_host/ntt_fhe_internal.h"
    "${NTT_MODULE_DIR}/op_host/ntt_fhe_ops.h"
    DESTINATION include/cann_crypto/ntt)
install(FILES "${NTT_MODULE_DIR}/op_kernel/ntt_tiling_data.h" DESTINATION include/cann_crypto/ntt/op_kernel)
install(DIRECTORY "${NTT_MODULE_DIR}/scripts/"
    DESTINATION share/cann_crypto_ntt/ntt_data FILES_MATCHING PATTERN "*.py")
install(FILES "${NTT_MODULE_DIR}/LICENSE" DESTINATION share/licenses/cann_crypto_ntt)
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
    set(CPACK_GENERATOR TGZ)
    set(CPACK_PACKAGE_NAME cann_crypto_ntt)
    set(CPACK_PACKAGE_FILE_NAME "cann_crypto_ntt-${ASCEND_COMPUTE_UNIT}-${RUN_MODE}")
    include(CPack)
endif()
