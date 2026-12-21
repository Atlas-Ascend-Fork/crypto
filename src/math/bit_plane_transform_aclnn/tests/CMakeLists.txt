# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

add_executable(bit_plane_transform_aclnn_host_test ut/op_host/test_bit_plane_transform.cpp)
target_compile_features(bit_plane_transform_aclnn_host_test PRIVATE cxx_std_17)
target_include_directories(bit_plane_transform_aclnn_host_test PRIVATE ../op_kernel assets)
add_test(NAME bit_plane_transform_aclnn_host COMMAND bit_plane_transform_aclnn_host_test)

if(CANN_BUILD_DEVICE)
    add_executable(bit_plane_transform_aclnn_device_test st/test_bit_plane_transform.cpp)
    add_dependencies(bit_plane_transform_aclnn_device_test bit_plane_transform_aclnn_package)
    target_compile_features(bit_plane_transform_aclnn_device_test PRIVATE cxx_std_17)
    target_include_directories(bit_plane_transform_aclnn_device_test PRIVATE assets
        "${vendor_dir}/op_api/include" "${ASCEND_CANN_PACKAGE_PATH}/include")
    target_link_directories(bit_plane_transform_aclnn_device_test PRIVATE
        "${vendor_dir}/op_api/lib" "${ASCEND_CANN_PACKAGE_PATH}/lib64")
    target_link_libraries(bit_plane_transform_aclnn_device_test PRIVATE cust_opapi ascendcl nnopbase)
    add_test(NAME bit_plane_transform_aclnn_device COMMAND bit_plane_transform_aclnn_device_test)
    set_tests_properties(bit_plane_transform_aclnn_device PROPERTIES LABELS device
        ENVIRONMENT "ASCEND_CUSTOM_OPP_PATH=${vendor_dir};LD_LIBRARY_PATH=${vendor_dir}/op_api/lib:$ENV{LD_LIBRARY_PATH}")
endif()
