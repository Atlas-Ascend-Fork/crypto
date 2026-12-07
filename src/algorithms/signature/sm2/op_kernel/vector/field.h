/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once
#include "../../../../../math/uint256/op_kernel/vector/sparse16_vector.h"
#include "../sm2_device_internal.h"
#include "../../../../../math/uint256/op_kernel/vector/sm2_field.h"
namespace cann_crypto::sm2::v2 {
using namespace math::sm2_vector;
namespace e = math::ec256::device;
namespace d = sm2::device;
} // namespace cann_crypto::sm2::v2
