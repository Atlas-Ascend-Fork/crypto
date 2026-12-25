# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

find_package(Python3 3.9 REQUIRED COMPONENTS Interpreter)
add_subdirectory(ut)
if(CANN_BUILD_DEVICE)
    if(RUN_MODE STREQUAL "npu")
        if(NTT_USE_ASC)
            add_executable(ntt_launch_test st/test_ntt_launch.cpp)
            target_link_libraries(ntt_launch_test PRIVATE cann_crypto_ntt_device ascendcl)
            add_test(NAME ntt_device_launch COMMAND ntt_launch_test)
            set_tests_properties(ntt_device_launch PROPERTIES LABELS "st;device")
        endif()

        add_executable(ntt_fhe_device_st st/test_ntt_fhe_device.cpp)
        target_compile_features(ntt_fhe_device_st PRIVATE cxx_std_17)
        target_compile_options(ntt_fhe_device_st PRIVATE -Wall -Wextra -Werror)
        target_link_libraries(ntt_fhe_device_st PRIVATE cann_crypto_ntt_device cann_crypto_ntt ascendcl)
        target_link_options(ntt_fhe_device_st PRIVATE
            "-Wl,-rpath,${CMAKE_BINARY_DIR}/lib"
            "-Wl,-rpath,${ASCEND_CANN_PACKAGE_PATH}/lib64"
        )
        add_test(NAME ntt_fhe_device_default COMMAND ntt_fhe_device_st)
        add_test(NAME ntt_fhe_device_ring_handoff COMMAND ntt_fhe_device_st)
        add_test(NAME ntt_fhe_device_limb_grid COMMAND ntt_fhe_device_st)
        set_tests_properties(ntt_fhe_device_default PROPERTIES LABELS "st;device")
        set_tests_properties(ntt_fhe_device_ring_handoff PROPERTIES
            LABELS "st;device"
            ENVIRONMENT "TURBOFHE_NPU_MIDDLE_HANDOFF=3;TURBOFHE_NPU_FULL_PLANE_OWNER=3"
        )
        set_tests_properties(ntt_fhe_device_limb_grid PROPERTIES
            LABELS "st;device"
            ENVIRONMENT "TURBOFHE_NPU_MATRIX_LIMB_CORES=8"
        )
    endif()
    if(NTT_USE_ASC)
        foreach(profile ml-kem ml-dsa rns)
            add_test(NAME ntt_device_${profile} COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/../scripts/run_example.sh"
                "$<TARGET_FILE:ntt_kernellaunch_example>" "${ASCEND_CANN_PACKAGE_PATH}" "${RUN_MODE}" "${ASCEND_COMPUTE_UNIT}")
            set_tests_properties(ntt_device_${profile} PROPERTIES LABELS "st;device"
                ENVIRONMENT "NTT_PROFILE=${profile};NTT_PYTHON=${Python3_EXECUTABLE}")
        endforeach()
    endif()
endif()
