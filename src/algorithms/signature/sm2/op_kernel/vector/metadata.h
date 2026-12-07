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
#include "field.h"
namespace cann_crypto::sm2::v2 {
#ifndef SM2_V2_METADATA_LANES
#define SM2_V2_METADATA_LANES MAX_Q
#endif
constexpr uint32_t METADATA_LANES = SM2_V2_METADATA_LANES;
struct alignas(32) Lane {
    alignas(32) uint32_t row = 0;
    alignas(32) uint32_t idOffset = 0;
    alignas(32) uint32_t idLength = 0;
    alignas(32) uint32_t messageOffset = 0;
    alignas(32) uint32_t messageLength = 0;
    alignas(32) VerifyStatus status = VerifyStatus::InvalidArgument;
    // Each private limb array needs its own 32-byte aligned base on device.
    // Aligning only the enclosing Lane leaves digest at byte 24.
    alignas(32) u::Uint256 digest{}, za{}, x{}, y{}, r{}, s{}, t{};
};

static_assert(sizeof(Lane) == 416, "fixed private metadata footprint");
static_assert(
    __builtin_offsetof(Lane, digest) % 32 == 0 && __builtin_offsetof(Lane, t) % 32 == 0,
    "private limb arrays must have 32-byte aligned bases");

// SoA words in explicit UB, disjoint from all field slots/scratch/masks.
// 6 scalar planes + 7*8 integer planes, rounded to 64 planes.
constexpr uint32_t METADATA_PLANES = 64;
constexpr uint32_t VERIFY_LOCAL_PLANES = LOCAL_PLANES + METADATA_PLANES;
enum class ScalarSlot : uint32_t { Row, IdOffset, IdLength, MessageOffset, MessageLength, Status };
enum class IntegerSlot : uint32_t { Digest, Za, KeyX, KeyY, R, S, T };
class alignas(32) Metadata {
public:
    alignas(32) UVec mem;
    alignas(32) uint32_t q;
    V2_INLINE Metadata(UVec storage, uint32_t width) : mem(storage), q(width) {}
    V2_INLINE uint32_t Scalar(ScalarSlot slot, uint32_t lane) const { return mem.GetValue(uint32_t(slot) * q + lane); }
    V2_INLINE void Scalar(ScalarSlot slot, uint32_t lane, uint32_t value)
    {
        mem.SetValue(uint32_t(slot) * q + lane, value);
    }
    V2_INLINE VerifyStatus Status(uint32_t lane) const
    {
        return static_cast<VerifyStatus>(Scalar(ScalarSlot::Status, lane));
    }
    V2_INLINE void Status(uint32_t lane, VerifyStatus value) { Scalar(ScalarSlot::Status, lane, uint32_t(value)); }
    V2_INLINE uint32_t Word(IntegerSlot slot, uint32_t word, uint32_t lane) const
    {
        return mem.GetValue((6 + 8 * uint32_t(slot) + word) * q + lane);
    }
    V2_INLINE void Word(IntegerSlot slot, uint32_t word, uint32_t lane, uint32_t value)
    {
        mem.SetValue((6 + 8 * uint32_t(slot) + word) * q + lane, value);
    }
    V2_INLINE u::Uint256 Integer(IntegerSlot slot, uint32_t lane) const
    {
        alignas(32) u::Uint256 out{};
        for (uint32_t j = 0; j < 8; ++j)
            out[j] = Word(slot, j, lane);
        return out;
    }
    V2_INLINE void Reset(uint32_t lane)
    {
        for (uint32_t j = 0; j < METADATA_PLANES; ++j)
            mem.SetValue(j * q + lane, 0);
        Status(lane, VerifyStatus::InvalidArgument);
    }
    V2_INLINE void ReadLane(uint32_t lane, Lane& out) const
    {
        out.row = Scalar(ScalarSlot::Row, lane);
        out.idOffset = Scalar(ScalarSlot::IdOffset, lane);
        out.idLength = Scalar(ScalarSlot::IdLength, lane);
        out.messageOffset = Scalar(ScalarSlot::MessageOffset, lane);
        out.messageLength = Scalar(ScalarSlot::MessageLength, lane);
        out.status = Status(lane);
        for (uint32_t j = 0; j < 8; ++j) {
            out.digest[j] = Word(IntegerSlot::Digest, j, lane);
            out.za[j] = Word(IntegerSlot::Za, j, lane);
            out.x[j] = Word(IntegerSlot::KeyX, j, lane);
            out.y[j] = Word(IntegerSlot::KeyY, j, lane);
            out.r[j] = Word(IntegerSlot::R, j, lane);
            out.s[j] = Word(IntegerSlot::S, j, lane);
            out.t[j] = Word(IntegerSlot::T, j, lane);
        }
    }
    // ZA/e are observable even on invalid signatures; always save them after
    // hashing/signature-range checks, including every error branch.
    V2_INLINE void SaveMutable(uint32_t lane, const Lane& in)
    {
        Status(lane, in.status);
        for (uint32_t j = 0; j < 8; ++j) {
            Word(IntegerSlot::Digest, j, lane, in.digest[j]);
            Word(IntegerSlot::Za, j, lane, in.za[j]);
            Word(IntegerSlot::T, j, lane, in.t[j]);
        }
    }
};
static_assert(6 + 7 * 8 <= METADATA_PLANES, "metadata capacity");
} // namespace cann_crypto::sm2::v2
