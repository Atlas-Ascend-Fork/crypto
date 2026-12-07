/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Checked scalar addition; included in the backend namespace.

CANN_CRYPTO_EC256_BASELINE_FN Status
Add(const Curve& curve, const JacobianPoint& a, const JacobianPoint& b, JacobianPoint& output) noexcept
{
    const Status status = Validate(curve, a);
    if (status != Status::Success) {
        return status;
    }
    if (!ValidPoint(curve, b)) {
        return Status::InvalidPoint;
    }
    output = AddUnchecked(curve, a, b);
    return Status::Success;
}
CANN_CRYPTO_EC256_BASELINE_FN Status
Add(const Curve& curve, const AffinePoint& a, const AffinePoint& b, AffinePoint& output) noexcept
{
    const Status status = Validate(curve, a);
    if (status != Status::Success) {
        return status;
    }
    if (!ValidPoint(curve, b)) {
        return Status::InvalidPoint;
    }
    return Normalize(curve, AddUnchecked(curve, Lift(a), Lift(b)), output);
}
