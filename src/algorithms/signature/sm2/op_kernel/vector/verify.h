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
#include "points.h"
#include "metadata.h"
#include "../sm2_g8_layout.h"
#define SM2_ABI_INLINE V2_INLINE
#include "../../../../../primitives/sm2/verify_status_map.h"
#undef SM2_ABI_INLINE
namespace cann_crypto::sm2::v2 {
constexpr uint32_t WORKSPACE_FIELDS = 63; // 15 XYZ points + 15 prefixes + one saved XYZ.
// The legacy limb packet remains PRIVATE for projective CPU completion.
constexpr uint32_t INPUT_WORDS = 48, OUTPUT_WORDS = 24;
template <typename Reader>
V2_INLINE uint32_t ReadPublicInteger(const Reader& in, uint32_t at, uint32_t byteOffset, uint32_t limb)
{
    const uint32_t v = in.GetValue(at + byteOffset / 4 + 7 - limb);
    return ((v & 0xffU) << 24) | ((v & 0xff00U) << 8) | ((v >> 8) & 0xff00U) | (v >> 24);
}
// Private helper: callers must have completed the explicit subgroup check.
// Retains the mature ZA/SM3 byte order and outputs before signature checks.
template <typename Reader>
V2_HEAVY void HashAfterKeyValidation(Lane& lane, const Reader& bytes)
{
    d::HashMessageAfterKeyValidation(
        lane.x, lane.y, bytes, lane.idOffset, lane.idLength, lane.messageOffset, lane.messageLength, lane.za,
        lane.digest);
}

class alignas(32) VerifyTile {
public:
    Field f;
    Points points;
    Global work;
    Metadata metadata;
    V2_INLINE VerifyTile(UVec storage, uint32_t q, Sync sync, Global workspace)
        : f(storage, q, sync), points(f), work(workspace), metadata(storage[LOCAL_PLANES * q], q)
    {
        f.Constant(f.At(29), u::Uint256{{1}});
        f.Constant(f.At(30), d::CURVE_A());
        f.Constant(f.At(31), d::CURVE_B());
    }
    V2_INLINE bool Active() const
    {
        for (uint32_t i = 0; i < f.q; ++i)
            if (metadata.Status(i) == VerifyStatus::Verified)
                return true;
        return false;
    }
    V2_INLINE __attribute__((always_inline)) void LoadKeys()
    {
        f.sync.VS();
        for (uint32_t i = 0; i < f.q; ++i) {
            const bool valid = metadata.Status(i) == VerifyStatus::Verified;
            f.Put(points.At(3).x, i, valid ? metadata.Integer(IntegerSlot::KeyX, i) : d::GENERATOR_X());
            f.Put(points.At(3).y, i, valid ? metadata.Integer(IntegerSlot::KeyY, i) : d::GENERATOR_Y());
            f.Put(points.At(3).z, i, u::Uint256{{1}});
        }
        f.sync.SV();
    }
    V2_INLINE __attribute__((always_inline)) void CheckOnCurve()
    {
        const auto b = points.At(3);
        f.Square(f.At(9), b.x);
        f.Multiply(f.At(9), f.At(9), b.x);
        f.Multiply(f.At(10), f.At(30), b.x);
        f.Add(f.At(9), f.At(9), f.At(10));
        f.Add(f.At(9), f.At(9), f.At(31));
        f.Square(f.At(10), b.y);
        f.Subtract(f.At(9), f.At(10), f.At(9));
        f.ZeroMask(f.Mask(0), f.At(9));
        f.sync.VS();
        for (uint32_t i = 0; i < f.q; ++i)
            if (metadata.Status(i) == VerifyStatus::Verified && !f.Mask(0).GetValue(i)) {
                metadata.Status(i, VerifyStatus::InvalidPublicKey);
            }
    }
    V2_INLINE __attribute__((always_inline)) bool PreparePublicTable()
    {
        points.Copy(points.At(0), points.At(3));
        points.Store(work, 0, points.At(0));
        for (uint32_t i = 2; i < 16; ++i) {
            points.Load(points.At(3), work, 0);
            points.AddAccumulator(true);
            points.Store(work, (i - 1) * 3, points.At(0));
        }
        f.Copy(f.At(27), f.At(29));
        for (uint32_t i = 1; i < 16; ++i) {
            points.Load(points.At(3), work, (i - 1) * 3);
            f.Store(work, (45 + i - 1) * DIGITS * f.q, f.At(27));
            f.ZeroMask(f.Mask(8), points.At(3).z);
            f.Select(f.At(26), f.At(29), points.At(3).z, f.Mask(8));
            f.Multiply(f.At(27), f.At(27), f.At(26));
        }
        if (!f.InverseBatch(f.At(28), f.At(27), f.At(17), f.At(18), f.At(19)))
            return false;
        for (uint32_t i = 16; --i > 0;) {
            const auto b = points.At(3);
            points.Load(b, work, (i - 1) * 3);
            f.Load(f.At(27), work, (45 + i - 1) * DIGITS * f.q);
            f.ZeroMask(f.Mask(8), b.z);
            f.Select(f.At(26), f.At(29), b.z, f.Mask(8));
            f.Multiply(f.At(9), f.At(28), f.At(27));
            f.Multiply(f.At(28), f.At(28), f.At(26));
            f.Square(f.At(10), f.At(9));
            f.Multiply(b.x, b.x, f.At(10));
            f.Multiply(f.At(10), f.At(10), f.At(9));
            f.Multiply(b.y, b.y, f.At(10));
            f.Constant(b.z, u::Uint256{{1}});
            AscendC::Sub(b.z, f.One(), f.Mask(8), f.q);
            Field::Barrier();
            points.CanonicalInfinity(b);
            points.Store(work, (i - 1) * 3, b);
        }
#ifndef SM2_VECTOR_HOST_MODEL
        // The workspace is rewritten by DMA for each tile, but the table is
        // gathered with scalar GM loads. Invalidate cached previous-tile data.
        AscendC::DataCacheCleanAndInvalid<uint32_t, AscendC::CacheLine::ENTIRE_DATA_CACHE>(work);
#endif
        return true;
    }
    // The subgroup scalar n is identical for all lanes. The existing table is
    // digit-major SoA, with canonical 16-bit digits from PreparePublicTable.
    // Load X/Y for all lanes by DMA; restore inactive lanes to the same infinity.
    V2_INLINE __attribute__((always_inline)) bool GatherUniformOrder(uint32_t digit)
    {
        f.sync.VS();
        const auto b = points.At(3);
        if (digit == 0) {
            points.Infinity(b);
            return false;
        }
        const uint32_t offset = (digit - 1) * 3 * DIGITS * f.q;
        f.Load(b.x, work, offset);
        f.Load(b.y, work, offset + DIGITS * f.q);
        f.Constant(b.z, u::Uint256{{1}});
        f.sync.VS();
        bool any = false;
        for (uint32_t lane = 0; lane < f.q; ++lane) {
            if (metadata.Status(lane) == VerifyStatus::Verified)
                any = true;
            else {
                f.Put(b.x, lane, u::Uint256{{1}});
                f.Put(b.y, lane, u::Uint256{{1}});
                f.Put(b.z, lane, u::Uint256{});
            }
        }
        f.sync.SV();
        return any;
    }
    // Gather variable P coordinates without changing the 15-point GM layout.
    // At17 stages 15 Q-word rows; At18[0:Q] holds byte offsets. Both slots
    // are dead before Points::AddAccumulator. Mask15 is not live here.
    V2_INLINE __attribute__((always_inline)) bool GatherVariable(uint32_t window, bool order)
    {
        if (order)
            return GatherUniformOrder((d::GROUP_ORDER()[window / 8] >> (4 * (window % 8))) & 15);
        f.sync.VS();
        bool any = false;
        auto offsets = f.At(18).template ReinterpretCast<uint32_t>();
        auto valid = f.Mask(15);
        const uint32_t word = window / 8, shift = 4 * (window % 8);
        for (uint32_t lane = 0; lane < f.q; ++lane) {
            const uint32_t scalarWord = metadata.Word(IntegerSlot::T, word, lane);
            const uint32_t digit = metadata.Status(lane) == VerifyStatus::Verified ? ((scalarWord >> shift) & 15) : 0;
            const bool active = digit != 0;
            any = any || active;
            offsets.SetValue(lane, ((active ? digit - 1 : 0) * f.q + lane) * sizeof(uint32_t));
            valid.SetValue(lane, int32_t(active));
        }
        f.sync.SV();
        const auto b = points.At(3);
        if (!any) {
            points.Infinity(b);
            return false;
        }
        auto staging = f.At(17).template ReinterpretCast<uint32_t>();
        // DataCopy (not DataCopyPad): lengths/gaps are in 32-byte blocks.
        const AscendC::DataCopyParams copy{15, uint16_t(f.q / 8), uint16_t(47 * f.q / 8), 0};
        for (uint32_t coord = 0; coord < 2; ++coord) {
            auto target = coord == 0 ? b.x : b.y;
            for (uint32_t digit = 0; digit < DIGITS; ++digit) {
                f.sync.BeforeLoad();
                AscendC::DataCopy(staging, work[(coord * DIGITS + digit) * f.q], copy);
                f.sync.Load();
                AscendC::Gather(
                    target[digit * f.q].template ReinterpretCast<uint32_t>(), staging, offsets, uint32_t(0), f.q);
                Field::Barrier();
            }
        }
        f.Select(b.x, b.x, f.At(29), valid);
        f.Select(b.y, b.y, f.At(29), valid);
        f.Constant(b.z, u::Uint256{});
        AscendC::Add(b.z, valid, f.Zero(), f.q);
        Field::Barrier();
        return any;
    }
    V2_INLINE __attribute__((always_inline)) void VariableMultiply(bool order)
    {
        points.Infinity(points.At(0));
        for (uint32_t window = 64; window-- > 0;) {
            for (uint32_t i = 0; i < 4; ++i)
                points.DoubleAccumulator();
            if (GatherVariable(window, order))
                points.AddAccumulator(true);
        }
    }
    template <typename GReader>
    V2_INLINE __attribute__((always_inline)) bool GatherFixed(uint32_t window, const GReader& g)
    {
        // Internal contract: window < g8::WINDOWS; no full-window UB staging.
        f.sync.VS();
        bool any = false;
        for (uint32_t lane = 0; lane < f.q; ++lane) {
            const uint32_t digit = metadata.Status(lane) == VerifyStatus::Verified ?
                                       ((metadata.Word(IntegerSlot::S, window / 4, lane) >> (8 * (window % 4))) & 255) :
                                       0;
            u::Uint256 x{{1}}, y{{1}}, z{};
            if (digit) {
                any = true;
                z = {{1}};
                const uint32_t offset = (window * g8::NONZERO_DIGITS + digit - 1) * g8::POINT_WORDS;
                for (uint32_t j = 0; j < 8; ++j) {
                    x[j] = g.GetValue(offset + j);
                    y[j] = g.GetValue(offset + 8 + j);
                }
            }
            f.Put(points.At(3).x, lane, x);
            f.Put(points.At(3).y, lane, y);
            f.Put(points.At(3).z, lane, z);
        }
        f.sync.SV();
        return any;
    }
    template <typename GReader>
    V2_INLINE __attribute__((always_inline)) void FixedMultiply(const GReader& g)
    {
        points.Infinity(points.At(0));
        for (uint32_t window = 0; window < g8::WINDOWS; ++window)
            if (GatherFixed(window, g))
                points.AddAccumulator(true);
    }
    template <bool FinishOnCpu = false, typename Reader, typename GReader>
    V2_INLINE __attribute__((always_inline)) void Verify(bool messageMode, const Reader& blob, const GReader& g)
    {
        LoadKeys();
        CheckOnCurve();
        if (!Active())
            return;
        LoadKeys(); // Invalid raw inputs never enter the arithmetic as normalized keys.
        if (!PreparePublicTable()) {
            for (uint32_t i = 0; i < f.q; ++i)
                if (metadata.Status(i) == VerifyStatus::Verified)
                    metadata.Status(i, VerifyStatus::ArithmeticError);
            return;
        }
        VariableMultiply(true);
        PrepareAfterSubgroupCheck(messageMode, blob);
        if (!Active())
            return;
        FixedMultiply(g);
        points.Store(work, 60, points.At(0));
        VariableMultiply(false);
        points.Load(points.At(3), work, 60);
        points.AddAccumulator(false);
        f.ZeroMask(f.Mask(0), points.At(0).z);
        f.sync.VS();
        for (uint32_t i = 0; i < f.q; ++i)
            if (metadata.Status(i) == VerifyStatus::Verified && f.Mask(0).GetValue(i))
                metadata.Status(i, VerifyStatus::InvalidSignature);
        if (!Active())
            return;
        if constexpr (FinishOnCpu)
            PublishProjectiveResult();
        else
            FinishAffineVerification();
    }
    template <
        bool FinishOnCpu = false, bool CheckedPackets = false, typename Reader, typename Blob, typename GReader,
        typename Writer>
    V2_INLINE __attribute__((always_inline)) void Run(
        const Reader& in, const Blob& blob, const GReader& g, Writer& out, uint32_t count, uint32_t block,
        uint32_t blocks, bool messageMode, uint32_t blobBytes = 0)
    {
        // Partition records over all launched cores before padding lanes.
        const uint32_t perCore = count / blocks, extra = count % blocks;
        const uint32_t begin = perCore * block + (block < extra ? block : extra);
        const uint32_t end = begin + perCore + (block < extra ? 1U : 0U);
        for (uint32_t first = begin; first < end; first += f.q) {
            const uint32_t valid = (end - first < f.q) ? end - first : f.q;
            f.sync.VS();
            for (uint32_t lane = 0; lane < f.q; ++lane) {
                metadata.Reset(lane);
                if (lane >= valid)
                    continue;
                constexpr uint32_t inputWords = CheckedPackets ? abi::Verify::RECORD_WORDS : INPUT_WORDS;
                const uint32_t row = first + lane, at = row * inputWords;
                metadata.Scalar(ScalarSlot::Row, lane, row);
                LoadPacket<CheckedPackets>(in, at, lane);
                if constexpr (CheckedPackets)
                    ValidatePublicPacket(in, at, lane, messageMode, blobBytes);
                ValidateLane(lane, messageMode);
            }
            if (Active())
                Verify<FinishOnCpu>(messageMode, blob, g);
            for (uint32_t lane = 0; lane < valid; ++lane)
                WriteResult<CheckedPackets>(out, first + lane, lane);
        }
    }

private:
    template <typename Reader>
    V2_HEAVY void PrepareAfterSubgroupCheck(bool messageMode, const Reader& blob)
    {
        f.ZeroMask(f.Mask(0), points.At(0).z);
        f.sync.VS();
        for (uint32_t i = 0; i < f.q; ++i) {
            if (metadata.Status(i) != VerifyStatus::Verified)
                continue;
            if (!f.Mask(0).GetValue(i)) {
                metadata.Status(i, VerifyStatus::InvalidPublicKey);
                continue;
            }
            alignas(32) Lane lane{};
            metadata.ReadLane(i, lane);
            if (messageMode)
                HashAfterKeyValidation(lane, blob);
            if (u::IsZero(lane.r) || u::IsZero(lane.s) || u::Compare(lane.r, d::GROUP_ORDER()) >= 0 ||
                u::Compare(lane.s, d::GROUP_ORDER()) >= 0)
                lane.status = VerifyStatus::InvalidSignature;
            else if (u::AddMod(lane.r, lane.s, d::GROUP_ORDER(), lane.t) != u::Status::Success)
                lane.status = VerifyStatus::ArithmeticError;
            else if (u::IsZero(lane.t))
                lane.status = VerifyStatus::InvalidSignature;
            metadata.SaveMutable(i, lane);
        }
    }

    V2_HEAVY void PublishProjectiveResult()
    {
        f.Square(f.At(9), points.At(0).z);
        f.sync.VS();
        for (uint32_t i = 0; i < f.q; ++i) {
            if (metadata.Status(i) != VerifyStatus::Verified)
                continue;
            const auto x = f.Get(points.At(0).x, i);
            const auto z2 = f.Get(f.At(9), i);
            for (uint32_t j = 0; j < 8; ++j) {
                metadata.Word(IntegerSlot::Digest, j, i, x[j]);
                metadata.Word(IntegerSlot::Za, j, i, z2[j]);
            }
        }
    }

    V2_HEAVY void FinishAffineVerification()
    {
        if (!f.InverseBatch(f.At(28), points.At(0).z, f.At(17), f.At(18), f.At(19))) {
            for (uint32_t i = 0; i < f.q; ++i)
                if (metadata.Status(i) == VerifyStatus::Verified)
                    metadata.Status(i, VerifyStatus::ArithmeticError);
            return;
        }
        f.Square(f.At(9), f.At(28));
        f.Multiply(f.At(10), points.At(0).x, f.At(9));
        f.sync.VS();
        for (uint32_t i = 0; i < f.q; ++i) {
            if (metadata.Status(i) != VerifyStatus::Verified)
                continue;
            alignas(32) u::Uint256 r{};
            if (u::AddMod(metadata.Integer(IntegerSlot::Digest, i), f.Get(f.At(10), i), d::GROUP_ORDER(), r) !=
                u::Status::Success)
                metadata.Status(i, VerifyStatus::ArithmeticError);
            else if (!(r == metadata.Integer(IntegerSlot::R, i)))
                metadata.Status(i, VerifyStatus::InvalidSignature);
        }
    }

    template <bool CheckedPackets, typename Reader>
    V2_HEAVY void LoadPacket(const Reader& in, uint32_t at, uint32_t lane)
    {
        if constexpr (CheckedPackets) {
            for (uint32_t j = 0; j < 8; ++j) {
                metadata.Word(IntegerSlot::Digest, j, lane, ReadPublicInteger(in, at, abi::Verify::DIGEST, j));
                metadata.Word(IntegerSlot::KeyX, j, lane, ReadPublicInteger(in, at, abi::Verify::PUBLIC_KEY, j));
                metadata.Word(IntegerSlot::KeyY, j, lane, ReadPublicInteger(in, at, abi::Verify::PUBLIC_KEY + 32, j));
                metadata.Word(IntegerSlot::R, j, lane, ReadPublicInteger(in, at, abi::Verify::SIGNATURE, j));
                metadata.Word(IntegerSlot::S, j, lane, ReadPublicInteger(in, at, abi::Verify::SIGNATURE + 32, j));
            }
        } else {
            for (uint32_t j = 0; j < 8; ++j) {
                metadata.Word(IntegerSlot::Digest, j, lane, in.GetValue(at + j));
                metadata.Word(IntegerSlot::KeyX, j, lane, in.GetValue(at + 8 + j));
                metadata.Word(IntegerSlot::KeyY, j, lane, in.GetValue(at + 16 + j));
                metadata.Word(IntegerSlot::R, j, lane, in.GetValue(at + 24 + j));
                metadata.Word(IntegerSlot::S, j, lane, in.GetValue(at + 32 + j));
            }
            metadata.Status(lane, static_cast<VerifyStatus>(in.GetValue(at + 44)));
        }
        constexpr uint32_t slices = CheckedPackets ? abi::Verify::ID_OFFSET / 4 : 40;
        metadata.Scalar(ScalarSlot::IdOffset, lane, in.GetValue(at + slices));
        metadata.Scalar(ScalarSlot::IdLength, lane, in.GetValue(at + slices + 1));
        metadata.Scalar(ScalarSlot::MessageOffset, lane, in.GetValue(at + slices + 2));
        metadata.Scalar(ScalarSlot::MessageLength, lane, in.GetValue(at + slices + 3));
    }

    template <typename Reader>
    V2_HEAVY void ValidatePublicPacket(
        const Reader& in, uint32_t at, uint32_t lane, bool messageMode, uint32_t blobBytes)
    {
        // Device input is untrusted. Never accept a host-supplied status.
        metadata.Status(lane, VerifyStatus::Verified);
        if (messageMode)
            for (uint32_t j = 0; j < 8; ++j)
                metadata.Word(IntegerSlot::Digest, j, lane, 0);
        if (messageMode &&
            (in.GetValue(at + abi::Verify::RESERVED / 4) || in.GetValue(at + abi::Verify::RESERVED / 4 + 1) ||
             in.GetValue(at + abi::Verify::RESERVED / 4 + 2) || in.GetValue(at + abi::Verify::RESERVED / 4 + 3)))
            metadata.Status(lane, VerifyStatus::InvalidArgument);
        else if (messageMode) {
            const auto idAt = metadata.Scalar(ScalarSlot::IdOffset, lane);
            const auto idLength = metadata.Scalar(ScalarSlot::IdLength, lane);
            const auto msgAt = metadata.Scalar(ScalarSlot::MessageOffset, lane);
            const auto msgLength = metadata.Scalar(ScalarSlot::MessageLength, lane);
            if (idLength > 8191)
                metadata.Status(lane, VerifyStatus::IdTooLong);
            else if (
                idAt > blobBytes || idLength > blobBytes - idAt || msgAt > blobBytes || msgLength > blobBytes - msgAt)
                metadata.Status(lane, VerifyStatus::InvalidArgument);
        }
    }

    V2_HEAVY void ValidateLane(uint32_t lane, bool messageMode)
    {
        if (metadata.Status(lane) != VerifyStatus::Verified)
            return;
        if (messageMode && metadata.Scalar(ScalarSlot::IdLength, lane) > 8191) {
            metadata.Status(lane, VerifyStatus::IdTooLong);
            return;
        }
        if (u::Compare(metadata.Integer(IntegerSlot::KeyX, lane), d::FIELD_PRIME()) >= 0 ||
            u::Compare(metadata.Integer(IntegerSlot::KeyY, lane), d::FIELD_PRIME()) >= 0)
            metadata.Status(lane, VerifyStatus::InvalidPublicKey);
    }

    template <bool CheckedPackets, typename Writer>
    V2_HEAVY void WriteResult(Writer& out, uint32_t row, uint32_t lane)
    {
        constexpr uint32_t outputWords = CheckedPackets ? abi::RESULT_WORDS : OUTPUT_WORDS;
        const uint32_t at = row * outputWords;
        // DMA output avoids scalar GM cache-line ownership between cores.
        f.sync.VS();
        for (uint32_t j = 0; j < outputWords; ++j)
            f.mem.SetValue(j, 0);
        if constexpr (CheckedPackets) {
            f.mem.SetValue(0, abi::PublicVerifyStatus(uint32_t(metadata.Status(lane))));
        } else {
            f.mem.SetValue(0, uint32_t(metadata.Status(lane)));
            for (uint32_t j = 0; j < 8; ++j) {
                f.mem.SetValue(8 + j, metadata.Word(IntegerSlot::Digest, j, lane));
                f.mem.SetValue(16 + j, metadata.Word(IntegerSlot::Za, j, lane));
            }
        }
        f.sync.ScalarStore();
        AscendC::DataCopy(out[at], f.mem, outputWords);
        f.sync.Stored();
    }
};
} // namespace cann_crypto::sm2::v2
