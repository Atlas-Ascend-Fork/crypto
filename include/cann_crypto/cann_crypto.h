/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_CANN_CRYPTO_H
#define CANN_CRYPTO_CANN_CRYPTO_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ACL-style status codes used by the public C ABI. */
#define CANN_CRYPTO_SUCCESS 0
#define CANN_CRYPTO_ERROR_INVALID_PARAM 100000
#define CANN_CRYPTO_ERROR_INVALID_SIZE 100001
#define CANN_CRYPTO_ERROR_BUFFER_OVERLAP 100002
#define CANN_CRYPTO_ERROR_RUNTIME 100003
#define CANN_CRYPTO_ERROR_VERIFY 100004

#ifdef __cplusplus
}
#endif

#endif /* CANN_CRYPTO_CANN_CRYPTO_H */
