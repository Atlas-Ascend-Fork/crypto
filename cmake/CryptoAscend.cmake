# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
include_guard(GLOBAL)

set(ASCEND_COMPUTE_UNIT ascend910b CACHE STRING "Target Ascend product")
if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    foreach(variable ASCEND_CANN_PACKAGE_PATH ASCEND_HOME_PATH ASCEND_TOOLKIT_HOME ASCEND_INSTALL_PATH)
        if(NOT "$ENV{${variable}}" STREQUAL "")
            set(ASCEND_CANN_PACKAGE_PATH "$ENV{${variable}}" CACHE PATH "CANN SDK root")
            break()
        endif()
    endforeach()
endif()

function(crypto_check_soc component)
    if(NOT ASCEND_COMPUTE_UNIT IN_LIST ARGN)
        list(JOIN ARGN ", " supported)
        message(FATAL_ERROR "${component} supports ${supported}; requested ${ASCEND_COMPUTE_UNIT}")
    endif()
endfunction()

# Some standalone projects discover ASC before project() so the SDK can set up
# its toolchain. Discovering the package and enabling its language are separate.
macro(crypto_prepare_asc)
    if(NOT CRYPTO_ASC_PREPARED)
        crypto_check_soc("CANN crypto" ascend910b ascend910_93 ascend950)
        if(ASCEND_COMPUTE_UNIT STREQUAL "ascend950")
            set(CRYPTO_NPU_ARCH dav-3510)
        else()
            set(CRYPTO_NPU_ARCH dav-2201)
        endif()
        set(CMAKE_ASC_RUN_MODE npu CACHE STRING "ASC execution mode")
        set(CMAKE_ASC_ARCHITECTURES "${CRYPTO_NPU_ARCH}" CACHE STRING "ASC architecture")
        if(NOT CMAKE_ASC_ARCHITECTURES STREQUAL CRYPTO_NPU_ARCH)
            message(FATAL_ERROR "${ASCEND_COMPUTE_UNIT} requires CMAKE_ASC_ARCHITECTURES=${CRYPTO_NPU_ARCH}")
        endif()

        if(ASCEND_CANN_PACKAGE_PATH)
            # ASC's own CMake modules locate the compiler and language files via
            # ASCEND_HOME_PATH. Keep that lookup aligned with the selected SDK.
            set(ENV{ASCEND_HOME_PATH} "${ASCEND_CANN_PACKAGE_PATH}")
            list(PREPEND CMAKE_PREFIX_PATH "${ASCEND_CANN_PACKAGE_PATH}")
            set(_crypto_asc_search PATHS "${ASCEND_CANN_PACKAGE_PATH}"
                "${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake" NO_DEFAULT_PATH)
            set(CRYPTO_SDK_INCLUDE_HINTS "${ASCEND_CANN_PACKAGE_PATH}/include"
                "${ASCEND_CANN_PACKAGE_PATH}/include/experiment")
            set(CRYPTO_SDK_LIBRARY_HINTS "${ASCEND_CANN_PACKAGE_PATH}/lib64")
        endif()
        if(NOT CMAKE_ASC_COMPILER_LOADED AND NOT ASC_FOUND)
            # The SDK package can reset the host compiler's per-configuration
            # flags. Leave unset values for project() to initialize normally.
            foreach(_config DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
                foreach(_language C CXX)
                    if(DEFINED CMAKE_${_language}_FLAGS_${_config})
                        set(_crypto_saved_${_language}_${_config} "${CMAKE_${_language}_FLAGS_${_config}}")
                    endif()
                endforeach()
            endforeach()
            find_package(ASC REQUIRED ${_crypto_asc_search})
            foreach(_config DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
                foreach(_language C CXX)
                    if(DEFINED _crypto_saved_${_language}_${_config})
                        set(CMAKE_${_language}_FLAGS_${_config} "${_crypto_saved_${_language}_${_config}}")
                    else()
                        unset(CMAKE_${_language}_FLAGS_${_config})
                    endif()
                endforeach()
            endforeach()
        endif()
        set(CRYPTO_ASC_PREPARED TRUE)
    endif()
endmacro()

macro(crypto_enable_asc)
    crypto_prepare_asc()
    if(NOT CMAKE_ASC_COMPILER_LOADED)
        enable_language(ASC)
        if(NOT CMAKE_SHARED_LIBRARY_RUNTIME_ASC_FLAG)
            set(CMAKE_SHARED_LIBRARY_RUNTIME_ASC_FLAG "-Wl,-rpath,")
            set(CMAKE_SHARED_LIBRARY_RUNTIME_ASC_FLAG_SEP ":")
        endif()
    endif()
endmacro()
