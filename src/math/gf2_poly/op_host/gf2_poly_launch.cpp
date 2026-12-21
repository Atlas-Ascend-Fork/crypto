/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gf2_poly_internal.h"

#include <algorithm>
#include <array>
#include <limits>

namespace cann_crypto::gf2_poly {
namespace {

inline Gf2PolyStatus FailWith(const char** error, Gf2PolyStatus code, const char* msg)
{
    if (error != nullptr) {
        *error = msg;
    }
    return code;
}

bool ValidateRange(const void* ptr, size_t required, size_t available, Gf2PolyStatus& errCode, const char*& errMsg)
{
    if (required == 0) {
        return true;
    }
    if (ptr == nullptr) {
        errCode = Gf2PolyStatus::InvalidArgument;
        errMsg = "required device buffer is null";
        return false;
    }
    if (available < required) {
        errCode = Gf2PolyStatus::BufferTooSmall;
        errMsg = "device buffer capacity is smaller than required byte footprint";
        return false;
    }
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    if (addr > std::numeric_limits<uintptr_t>::max() - required) {
        errCode = Gf2PolyStatus::InvalidArgument;
        errMsg = "device buffer address range overflows";
        return false;
    }
    return true;
}

bool RangesOverlap(const void* aPtr, size_t aLen, const void* bPtr, size_t bLen)
{
    if (aLen == 0 || bLen == 0 || aPtr == nullptr || bPtr == nullptr) {
        return false;
    }
    const uintptr_t aBegin = reinterpret_cast<uintptr_t>(aPtr);
    const uintptr_t bBegin = reinterpret_cast<uintptr_t>(bPtr);
    return (aBegin < bBegin + bLen) && (bBegin < aBegin + aLen);
}

void CarrylessMulRow(const uint8_t* u, const uint8_t* v, size_t wBytes, uint8_t* prod)
{
    std::fill_n(prod, 2 * wBytes, uint8_t{0});
    for (size_t i = 0; i < wBytes; ++i) {
        const uint8_t ai = u[i];
        if (ai == 0U) {
            continue;
        }
        for (unsigned bit = 0; bit < 8U; ++bit) {
            if (((ai >> bit) & 1U) == 0U) {
                continue;
            }
            uint8_t carry = 0U;
            for (size_t j = 0; j < wBytes; ++j) {
                const uint16_t shifted = static_cast<uint16_t>(static_cast<uint16_t>(v[j]) << bit);
                prod[i + j] ^= static_cast<uint8_t>((shifted & 0xFFU) ^ carry);
                carry = static_cast<uint8_t>(shifted >> 8U);
            }
            prod[i + wBytes] ^= carry;
        }
    }
}

void ReducePolyRow(uint8_t* z, const uint8_t* modPoly, size_t wBytes)
{
    const int topBit = static_cast<int>(16 * wBytes) - 1;
    const int degM = static_cast<int>(8 * wBytes);
    for (int bitPos = topBit; bitPos >= degM; --bitPos) {
        const size_t byteIdx = static_cast<size_t>(bitPos >> 3);
        const unsigned bitOff = static_cast<unsigned>(bitPos & 7);
        if (((z[byteIdx] >> bitOff) & 1U) == 0U) {
            continue;
        }
        const int shift = bitPos - degM;
        const size_t byteShift = static_cast<size_t>(shift >> 3);
        const unsigned bitShift = static_cast<unsigned>(shift & 7);
        uint8_t carry = 0U;
        for (size_t j = 0; j <= wBytes; ++j) {
            const uint16_t shifted = static_cast<uint16_t>(static_cast<uint16_t>(modPoly[j]) << bitShift);
            const uint8_t lo = static_cast<uint8_t>((shifted & 0xFFU) ^ carry);
            carry = static_cast<uint8_t>(shifted >> 8U);
            if (byteShift + j < 2 * wBytes) {
                z[byteShift + j] ^= lo;
            }
        }
        if (carry != 0U && byteShift + wBytes + 1 < 2 * wBytes) {
            z[byteShift + wBytes + 1] ^= carry;
        }
    }
}

} // namespace

Gf2PolyStatus PrepareGf2PolyLaunch(const Gf2PolyParams& params, Gf2PolyPlan& plan, const char** error)
{
    plan = {};
    Gf2PolyPlan result{};
    const auto status = BuildGf2PolyTiling(params, result.tiling, result.routeKey, error);
    if (status != Gf2PolyStatus::Success) {
        return status;
    }

    const size_t n = static_cast<size_t>(params.n);
    const size_t w = static_cast<size_t>(params.mBits >> 3);
    result.launchBlockDim = static_cast<uint32_t>(result.tiling.usedCores);
    if (params.mode == Gf2PolyMode::Mul) {
        result.aBytes = n * w;
        result.bBytes = n * w;
        result.yBytes = n * 2 * w;
    } else if (params.mode == Gf2PolyMode::Reduce) {
        result.tBytes = n * 2 * w;
        result.modPolyBytes = w + 1;
        result.yBytes = n * w;
    } else {
        result.aBytes = n * w;
        result.bBytes = n * w;
        result.modPolyBytes = w + 1;
        result.yBytes = n * w;
    }

    plan = result;
    return Gf2PolyStatus::Success;
}

Gf2PolyStatus LaunchGf2Poly(
    const Gf2PolyParams& params, const Gf2PolyBuffers& buffers, Gf2PolyEnqueue enqueue, void* backendContext,
    void* stream, const char** error)
{
    Gf2PolyPlan plan{};
    const auto status = PrepareGf2PolyLaunch(params, plan, error);
    if (status != Gf2PolyStatus::Success) {
        return status;
    }

    Gf2PolyStatus errCode = Gf2PolyStatus::Success;
    const char* errMsg = nullptr;
    if (!ValidateRange(buffers.a.readData, plan.aBytes, buffers.a.bytes, errCode, errMsg) ||
        !ValidateRange(buffers.b.readData, plan.bBytes, buffers.b.bytes, errCode, errMsg) ||
        !ValidateRange(buffers.t.readData, plan.tBytes, buffers.t.bytes, errCode, errMsg) ||
        !ValidateRange(buffers.modPoly.readData, plan.modPolyBytes, buffers.modPoly.bytes, errCode, errMsg) ||
        !ValidateRange(buffers.y.writeData, plan.yBytes, buffers.y.bytes, errCode, errMsg)) {
        return FailWith(error, errCode, errMsg);
    }

    if (RangesOverlap(buffers.y.writeData, plan.yBytes, buffers.a.readData, plan.aBytes) ||
        RangesOverlap(buffers.y.writeData, plan.yBytes, buffers.b.readData, plan.bBytes) ||
        RangesOverlap(buffers.y.writeData, plan.yBytes, buffers.t.readData, plan.tBytes) ||
        RangesOverlap(buffers.y.writeData, plan.yBytes, buffers.modPoly.readData, plan.modPolyBytes)) {
        return FailWith(
            error, Gf2PolyStatus::InvalidArgument, "writable output buffer y overlaps a required input buffer");
    }

    if (enqueue == nullptr) {
        return FailWith(error, Gf2PolyStatus::BackendUnavailable, "a runtime enqueue backend is required");
    }

    const auto launchStatus = enqueue(backendContext, plan, buffers, stream);
    if (launchStatus != Gf2PolyStatus::Success) {
        return FailWith(error, launchStatus, "runtime backend failed to enqueue Gf2Poly kernel");
    }
    return Gf2PolyStatus::Success;
}

Gf2PolyStatus ComputeGf2PolyReference(
    const Gf2PolyParams& params, const uint8_t* a, const uint8_t* b, const uint8_t* t, const uint8_t* modPoly,
    uint8_t* y, const char** error)
{
    Gf2PolyParams validated = params;
    if (validated.hwCores <= 0) {
        validated.hwCores = 40;
    }
    if (params.mode != Gf2PolyMode::Mul) {
        validated.hostModPoly = modPoly;
        validated.hostModPolyBytes = (modPoly != nullptr) ? static_cast<size_t>((params.mBits >> 3) + 1) : 0;
    }

    Gf2PolyPlan plan{};
    const auto status = PrepareGf2PolyLaunch(validated, plan, error);
    if (status != Gf2PolyStatus::Success) {
        return status;
    }

    if (y == nullptr || (plan.aBytes > 0 && a == nullptr) || (plan.bBytes > 0 && b == nullptr) ||
        (plan.tBytes > 0 && t == nullptr) || (plan.modPolyBytes > 0 && modPoly == nullptr)) {
        return FailWith(error, Gf2PolyStatus::InvalidArgument, "required host reference buffer is null");
    }

    const size_t wBytes = static_cast<size_t>(params.mBits >> 3);
    const size_t n = static_cast<size_t>(params.n);
    std::array<uint8_t, 64> prod{};

    for (size_t row = 0; row < n; ++row) {
        if (params.mode == Gf2PolyMode::Reduce) {
            std::copy_n(t + row * 2 * wBytes, 2 * wBytes, prod.data());
            ReducePolyRow(prod.data(), modPoly, wBytes);
            std::copy_n(prod.data(), wBytes, y + row * wBytes);
        } else if (params.mode == Gf2PolyMode::Mul) {
            CarrylessMulRow(a + row * wBytes, b + row * wBytes, wBytes, prod.data());
            std::copy_n(prod.data(), 2 * wBytes, y + row * 2 * wBytes);
        } else {
            CarrylessMulRow(a + row * wBytes, b + row * wBytes, wBytes, prod.data());
            ReducePolyRow(prod.data(), modPoly, wBytes);
            std::copy_n(prod.data(), wBytes, y + row * wBytes);
        }
    }
    return Gf2PolyStatus::Success;
}

} // namespace cann_crypto::gf2_poly
