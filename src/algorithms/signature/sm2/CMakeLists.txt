# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
cmake_minimum_required(VERSION 3.16)
if(TARGET cann_crypto_sm2_service)
    return()
endif()
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(cann_crypto_sm2 VERSION 0.3.2 LANGUAGES C CXX)
    include(CTest)
endif()
# Component entry used by the repository build.sh and standalone consumers.
option(CANN_BUILD_TESTS "Build SM2 host/device correctness tests" ${BUILD_TESTING})
option(CANN_BUILD_DEVICE "Build SM2 on Ascend 910B (CANN required)" OFF)
option(CRYPTO_SM2_BATCH_OPENSSL_TESTS "Build independent SM2 sign/cipher differential tests" ${CANN_BUILD_DEVICE})
option(CANN_BUILD_CPU_DEBUG_TESTS "Reserved compatibility option" OFF)
option(CRYPTO_SM2_EXAMPLES "Build the pure-C unified SM2 example" ON)
set(BUILD_TESTING ${CANN_BUILD_TESTS})
get_filename_component(SM2_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)
if(CANN_BUILD_DEVICE)
    include("${SM2_REPO_ROOT}/cmake/CannCryptoAscend.cmake")
    cann_crypto_enable_ascend_910b()
endif()
if(NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
    message(FATAL_ERROR "SM2 public ABI v2 currently supports 64-bit hosts only")
endif()
include(TestBigEndian)
test_big_endian(SM2_BIG_ENDIAN)
if(SM2_BIG_ENDIAN)
    message(FATAL_ERROR "SM2 ABI v2 metadata requires a little-endian host")
endif()
if(NOT TARGET cann_crypto_ec256)
    add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../../../math/ec256" "${CMAKE_CURRENT_BINARY_DIR}/ec256")
endif()
if(NOT TARGET cann_crypto_sm3_cpu)
    add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../../../primitives/sm3" "${CMAKE_CURRENT_BINARY_DIR}/sm3_cpu")
endif()
add_library(cann_crypto_sm2 STATIC op_host/sm2_verify_cpu.cpp op_host/sm2_message_cpu.cpp op_host/sm2_hybrid_cpu.cpp)
target_compile_features(cann_crypto_sm2 PUBLIC cxx_std_17)
target_include_directories(cann_crypto_sm2 PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(cann_crypto_sm2 PUBLIC cann_crypto_ec256 cann_crypto_sm3_cpu)
set_target_properties(cann_crypto_sm2 PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
if(CANN_BUILD_DEVICE)
    add_subdirectory(op_kernel)
endif()
if(NOT TARGET cann_crypto_sm2_private_engine)
    add_subdirectory("${SM2_REPO_ROOT}/src/primitives/sm2" "${CMAKE_CURRENT_BINARY_DIR}/private_engine")
endif()
add_library(cann_crypto_sm2_service SHARED "${SM2_REPO_ROOT}/src/api/sm2.cpp")
add_library(CannCrypto::sm2 ALIAS cann_crypto_sm2_service)
target_compile_features(cann_crypto_sm2_service PRIVATE cxx_std_17)
target_include_directories(cann_crypto_sm2_service PUBLIC
    $<BUILD_INTERFACE:${SM2_REPO_ROOT}/include>
    $<INSTALL_INTERFACE:include>)
target_link_libraries(cann_crypto_sm2_service PRIVATE cann_crypto_sm2 cann_crypto_sm2_private_engine)
target_compile_definitions(cann_crypto_sm2_service PRIVATE CANN_CRYPTO_SM2_BUILDING=1)
set_target_properties(cann_crypto_sm2_service PROPERTIES
    OUTPUT_NAME cann_crypto_sm2 EXPORT_NAME sm2 VERSION 0.3.2 SOVERSION 3
    CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
if(CANN_BUILD_DEVICE)
    target_link_libraries(cann_crypto_sm2_service PRIVATE cann_crypto_sm2_npu)
    target_compile_definitions(cann_crypto_sm2_service PRIVATE CANN_CRYPTO_SM2_HAS_NPU=1)
    set_target_properties(cann_crypto_sm2_service PROPERTIES LINKER_LANGUAGE ASC)
endif()
# Exactly five public C entry points. Device-generated registration helpers
# remain local; symbol/version loading is part of deferred device validation.
if(UNIX AND NOT APPLE)
    target_link_options(cann_crypto_sm2_service PRIVATE
        "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/cmake/sm2.exports.map")
    set_property(TARGET cann_crypto_sm2_service APPEND PROPERTY LINK_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/sm2.exports.map")
elseif(APPLE)
    target_link_options(cann_crypto_sm2_service PRIVATE
        "-Wl,-exported_symbols_list,${CMAKE_CURRENT_SOURCE_DIR}/cmake/sm2.exports.apple")
endif()
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
install(TARGETS cann_crypto_sm2_service EXPORT CannCryptoSm2Targets
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES "${SM2_REPO_ROOT}/include/cann_crypto/sm2.h" DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/cann_crypto)
install(FILES "${SM2_REPO_ROOT}/LICENSE" DESTINATION ${CMAKE_INSTALL_DATADIR}/CannCryptoSm2)
install(EXPORT CannCryptoSm2Targets NAMESPACE CannCrypto:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/CannCryptoSm2)
configure_package_config_file(cmake/CannCryptoSm2Config.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/CannCryptoSm2Config.cmake"
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/CannCryptoSm2)
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/CannCryptoSm2ConfigVersion.cmake"
    VERSION 0.3.2 COMPATIBILITY SameMinorVersion)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/CannCryptoSm2Config.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/CannCryptoSm2ConfigVersion.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/CannCryptoSm2)
if(CANN_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
    add_subdirectory(tests/batch)
    if(CANN_BUILD_DEVICE)
        add_subdirectory("${SM2_REPO_ROOT}/tests/npu" "${CMAKE_CURRENT_BINARY_DIR}/npu_tests")
    endif()
endif()
if(CRYPTO_SM2_EXAMPLES)
    add_executable(sm2_example "${SM2_REPO_ROOT}/examples/sm2/sm2.c")
    set_target_properties(sm2_example PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON)
    target_link_libraries(sm2_example PRIVATE CannCrypto::sm2)
    if(CANN_BUILD_TESTS)
        add_test(NAME sm2_c_example COMMAND sm2_example)
        set_tests_properties(sm2_c_example PROPERTIES LABELS "host;sm2;api")
    endif()
endif()
foreach(target cann_crypto_sm2 cann_crypto_sm2_service sm2_api_test sm2_example sm2_verify_cpu_test sm2_verify_openssl_test
               sm2_message_cpu_test sm2_message_openssl_test)
    if(TARGET ${target})
        if(MSVC)
            target_compile_options(${target} PRIVATE /W4)
        else()
            target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Werror)
        endif()
    endif()
endforeach()
