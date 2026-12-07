/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef CANN_CRYPTO_SM2_CURVE_H
#define CANN_CRYPTO_SM2_CURVE_H
#include "sm2_parameters.h"
#include "ec256_internal.h"

namespace cann_crypto::sm2 {
inline constexpr math::ec256::Curve CURVE{FIELD_PRIME, CURVE_A, CURVE_B};
inline constexpr math::ec256::AffinePoint GENERATOR{GENERATOR_X, GENERATOR_Y, false};
} // namespace cann_crypto::sm2
#endif
