# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# Join ACVP fragments into one vector file. Invoked at build time:
#   cmake -DOUT=... -DPARTS=a;b -P join_acvp.cmake
if(NOT DEFINED OUT OR NOT DEFINED PARTS)
    message(FATAL_ERROR "join_acvp.cmake requires OUT and PARTS")
endif()

string(REPLACE "|" ";" PARTS "${PARTS}")
set(joined "")
foreach(part IN LISTS PARTS)
    file(READ "${part}" chunk)
    string(APPEND joined "${chunk}")
endforeach()
file(WRITE "${OUT}" "${joined}")
