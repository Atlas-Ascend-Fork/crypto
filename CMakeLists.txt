# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under CANN Open Software License Agreement Version 2.0; see LICENSE.
cmake_minimum_required(VERSION 3.16)

option(CANN_BUILD_DEVICE "Build Ascend device targets" OFF)
option(BUILD_TESTING "Enable tests" ON)
if(NOT DEFINED CANN_BUILD_TESTS)
    set(CANN_BUILD_TESTS "${BUILD_TESTING}")
endif()
set(CANN_CRYPTO_COMPONENTS "" CACHE STRING "Components relative to src, separated by semicolons (empty builds all)")

# Stop at each component boundary: its examples, tests and local build trees
# belong to that component and must not become separate top-level builds.
function(crypto_find_components directory result)
    file(GLOB entries CONFIGURE_DEPENDS LIST_DIRECTORIES true "${directory}/*")
    set(found)
    foreach(entry IN LISTS entries)
        if(NOT IS_DIRECTORY "${entry}" OR EXISTS "${entry}/setup.py")
            continue()
        elseif(EXISTS "${entry}/CMakeLists.txt")
            file(RELATIVE_PATH component "${CMAKE_CURRENT_SOURCE_DIR}/src" "${entry}")
            list(APPEND found "${component}")
        else()
            crypto_find_components("${entry}" children)
            list(APPEND found ${children})
        endif()
    endforeach()
    set(${result} "${found}" PARENT_SCOPE)
endfunction()

crypto_find_components("${CMAKE_CURRENT_SOURCE_DIR}/src" available)
set(selected "${CANN_CRYPTO_COMPONENTS}")
if("${selected}" STREQUAL "")
    set(selected "${available}")
endif()
foreach(component IN LISTS selected)
    if(NOT component IN_LIST available)
        message(FATAL_ERROR "Unknown native component '${component}'. Available: ${available}")
    endif()
endforeach()

include(cmake/CryptoAscend.cmake)
if(CANN_BUILD_DEVICE)
    crypto_prepare_asc()
endif()
project(cann_crypto LANGUAGES C CXX)
set(CANN_CRYPTO_ROOT_BUILD ON)
if(CANN_BUILD_DEVICE)
    crypto_enable_asc()
endif()
set(BUILD_TESTING "${CANN_BUILD_TESTS}")
# Regenerate the CTest inventory even when tests are switched off in an existing build.
enable_testing()

# Set up explicitly selected providers before their consumers. When a provider
# is omitted, the consuming component adds it through its usual target guard.
set(providers math/uint256 math/ec256 primitives/sm3 primitives/sm2
    primitives/keccak algorithms/signature/sm2)
set(ordered ${providers} ${selected})
list(REMOVE_DUPLICATES ordered)
foreach(component IN LISTS ordered)
    if(component IN_LIST selected)
        add_subdirectory("src/${component}")
    endif()
endforeach()
