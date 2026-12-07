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
#include "abi_layout.h"
#ifndef SM2_ABI_INLINE
#define SM2_ABI_INLINE inline
#define SM2_ABI_UNDEF_INLINE
#endif
namespace cann_crypto::sm2::abi {
// Input codes are internal VerifyStatus, never supplied by API callers.
SM2_ABI_INLINE uint32_t PublicVerifyStatus(uint32_t status)
{
    switch (status) {
        case 0:
            return CANN_CRYPTO_SM2_STATUS_OK;
        case 1:
            return CANN_CRYPTO_SM2_STATUS_INVALID_SIGNATURE;
        case 2:
            return CANN_CRYPTO_SM2_STATUS_INVALID_PUBLIC_KEY;
        case 3:
            return CANN_CRYPTO_SM2_STATUS_CRYPTO_FAILURE;
        case 4:
            return CANN_CRYPTO_SM2_STATUS_INVALID_INPUT;
        case 5:
            return CANN_CRYPTO_SM2_STATUS_ID_TOO_LONG;
        case 6:
            return CANN_CRYPTO_SM2_STATUS_INPUT_TOO_LONG;
        default:
            return CANN_CRYPTO_SM2_STATUS_CRYPTO_FAILURE;
    }
}
} // namespace cann_crypto::sm2::abi
#ifdef SM2_ABI_UNDEF_INLINE
#undef SM2_ABI_INLINE
#undef SM2_ABI_UNDEF_INLINE
#endif
