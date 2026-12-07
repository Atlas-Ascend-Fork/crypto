/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef CANN_CRYPTO_SM2_PARAMETERS_H
#define CANN_CRYPTO_SM2_PARAMETERS_H
#include "uint256_internal.h"
#include "../../../math/ec256/sm2_curve_words.h"
namespace cann_crypto::sm2 {
inline constexpr math::uint256::Uint256 FIELD_PRIME{CANN_SM2_P_WORDS};
inline constexpr math::uint256::Uint256 GROUP_ORDER{CANN_SM2_N_WORDS};
inline constexpr math::uint256::Uint256 CURVE_A{CANN_SM2_A_WORDS};
inline constexpr math::uint256::Uint256 CURVE_B{CANN_SM2_B_WORDS};
inline constexpr math::uint256::Uint256 GENERATOR_X{CANN_SM2_GX_WORDS};
inline constexpr math::uint256::Uint256 GENERATOR_Y{CANN_SM2_GY_WORDS};
} // namespace cann_crypto::sm2
#endif
