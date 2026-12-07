# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
cmake_minimum_required(VERSION 3.16)
set(SM4_VERSION 1.0.0)
set(SM4_ABI_VERSION 1)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(cann_crypto_sm4 VERSION ${SM4_VERSION} LANGUAGES C CXX)
    include(CTest)
endif()

option(CANN_BUILD_DEVICE "Build the Ascend 910B device implementation" OFF)
option(CANN_BUILD_TESTS "Build SM4 correctness tests" ${BUILD_TESTING})
get_filename_component(SM4_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)

if(CANN_BUILD_DEVICE)
    if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
        message(FATAL_ERROR "The SM4 device build requires Linux and CANN")
    endif()
    if(DEFINED ASCEND_COMPUTE_UNIT AND NOT ASCEND_COMPUTE_UNIT STREQUAL "ascend910b")
        message(FATAL_ERROR "The SM4 implementation targets Ascend 910B")
    endif()

    # CANN's package has reset per-configuration C++ flags in prior builds.
    foreach(config DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
        set(sm4_saved_${config} "${CMAKE_CXX_FLAGS_${config}}")
    endforeach()
    set(CMAKE_ASC_RUN_MODE npu CACHE STRING "ASC execution mode")
    set(sm4_sdk_roots "$ENV{ASCEND_TOOLKIT_HOME}" "$ENV{ASCEND_INSTALL_PATH}" "$ENV{ASCEND_HOME_PATH}")
    set(sm4_asc_hints)
    set(sm4_include_hints)
    set(sm4_library_hints)
    foreach(root IN LISTS sm4_sdk_roots)
        if(root)
            list(APPEND sm4_asc_hints "${root}/compiler/tikcpp/ascendc_kernel_cmake")
            list(APPEND sm4_include_hints "${root}/include" "${root}/include/experiment")
            list(APPEND sm4_library_hints "${root}/lib64")
        endif()
    endforeach()
    find_package(ASC REQUIRED HINTS ${sm4_asc_hints})
    enable_language(ASC)
    if(NOT CMAKE_SHARED_LIBRARY_RUNTIME_ASC_FLAG)
        set(CMAKE_SHARED_LIBRARY_RUNTIME_ASC_FLAG "-Wl,-rpath,")
        set(CMAKE_SHARED_LIBRARY_RUNTIME_ASC_FLAG_SEP ":")
    endif()
    foreach(config DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
        set(CMAKE_CXX_FLAGS_${config} "${sm4_saved_${config}}")
    endforeach()

    find_path(SM4_ACL_INCLUDE acl/acl.h HINTS ${sm4_include_hints})
    find_path(SM4_PLATFORM_INCLUDE tiling/platform/platform_ascendc.h HINTS ${sm4_include_hints})
    find_library(SM4_ASCENDCL ascendcl HINTS ${sm4_library_hints})
    find_library(SM4_PLATFORM platform HINTS ${sm4_library_hints})
    find_library(SM4_TILING tiling_api HINTS ${sm4_library_hints})
    foreach(required SM4_ACL_INCLUDE SM4_PLATFORM_INCLUDE SM4_ASCENDCL SM4_PLATFORM SM4_TILING)
        if(NOT ${required})
            message(FATAL_ERROR "Missing ${required}. Load the CANN environment before configuring.")
        endif()
    endforeach()
endif()

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
add_library(cann_crypto_sm4 SHARED op_host/sm4_api.cpp)
add_library(CannCrypto::sm4 ALIAS cann_crypto_sm4)
target_compile_features(cann_crypto_sm4 PRIVATE cxx_std_17)
target_include_directories(cann_crypto_sm4 PUBLIC
    "$<BUILD_INTERFACE:${SM4_ROOT}/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
set_target_properties(cann_crypto_sm4 PROPERTIES EXPORT_NAME sm4 VERSION ${SM4_VERSION} SOVERSION ${SM4_ABI_VERSION}
    CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set(sm4_export_map "${CMAKE_CURRENT_SOURCE_DIR}/cmake/sm4.exports.map")
    target_link_options(cann_crypto_sm4 PRIVATE "-Wl,--version-script=${sm4_export_map}")
    set_property(TARGET cann_crypto_sm4 APPEND PROPERTY LINK_DEPENDS "${sm4_export_map}")
endif()
if(CANN_BUILD_DEVICE)
    target_sources(cann_crypto_sm4 PRIVATE op_host/sm4_runtime.cpp
        op_kernel/sm4_batch.asc)
    target_compile_definitions(cann_crypto_sm4 PRIVATE CANN_CRYPTO_SM4_HAS_NPU=1)
    target_include_directories(cann_crypto_sm4 PRIVATE "${SM4_ACL_INCLUDE}" "${SM4_PLATFORM_INCLUDE}")
    target_compile_options(cann_crypto_sm4 PRIVATE
        $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-2201>
        $<$<COMPILE_LANGUAGE:ASC>:-std=c++17>)
    target_link_libraries(cann_crypto_sm4 PRIVATE
        "${SM4_ASCENDCL}" "${SM4_PLATFORM}" "${SM4_TILING}")
    set_target_properties(cann_crypto_sm4 PROPERTIES LINKER_LANGUAGE ASC)
endif()

set(sm4_package_dir "${CMAKE_INSTALL_LIBDIR}/cmake/CannCryptoSm4")
install(TARGETS cann_crypto_sm4 EXPORT CannCryptoSm4Targets
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
install(FILES "${SM4_ROOT}/include/cann_crypto/sm4.h" DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/cann_crypto")
install(FILES "${SM4_ROOT}/LICENSE" DESTINATION "${CMAKE_INSTALL_DATADIR}/CannCryptoSm4")
install(EXPORT CannCryptoSm4Targets NAMESPACE CannCrypto:: DESTINATION "${sm4_package_dir}")
configure_package_config_file(cmake/CannCryptoSm4Config.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/CannCryptoSm4Config.cmake" INSTALL_DESTINATION "${sm4_package_dir}")
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/CannCryptoSm4ConfigVersion.cmake"
    VERSION ${SM4_VERSION} COMPATIBILITY SameMajorVersion)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/CannCryptoSm4Config.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/CannCryptoSm4ConfigVersion.cmake" DESTINATION "${sm4_package_dir}")

if(CANN_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
