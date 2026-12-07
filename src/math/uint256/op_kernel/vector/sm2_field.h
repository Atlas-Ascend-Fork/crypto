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
#include "sparse16_vector.h"
#include "../uint256_device_internal.h"
#include "../../sm2_modulus_words.h"

// Ordinary radix-2^16 field; only public verification values are processed.
// Slots are disjoint from multiplication scratch and mask planes. Every field
// operation returns a canonical [0,p) value and supports output/input aliasing.
namespace cann_crypto::math::sm2_vector {
namespace sparse16 = math::sparse16;
using Vec = AscendC::LocalTensor<int32_t>;
using UVec = AscendC::LocalTensor<uint32_t>;
using Global = AscendC::GlobalTensor<uint32_t>;
namespace u = math::uint256::device;
constexpr uint32_t DIGITS = 16, FIELD_SLOTS = 32, MASK_PLANES = 16;
constexpr uint32_t LOCAL_PLANES = FIELD_SLOTS * DIGITS + sparse16::BUFFERS + MASK_PLANES;
constexpr uint32_t MAX_Q = 64;
#define V2_INLINE __aicore__ inline
#define V2_HEAVY __aicore__ inline __attribute__((always_inline))

V2_INLINE u::Uint256 FieldPrime() { return {{CANN_SM2_P_WORDS}}; }

struct Sync {
#ifndef SM2_VECTOR_HOST_MODEL
    AscendC::TPipe* pipe;
    template <AscendC::HardEvent event>
    V2_INLINE void Event()
    {
        auto id = pipe->FetchEventID(event);
        AscendC::SetFlag<event>(id);
        AscendC::WaitFlag<event>(id);
    }
    V2_INLINE void SV() { Event<AscendC::HardEvent::S_V>(); }
    V2_INLINE void VS() { Event<AscendC::HardEvent::V_S>(); }
    V2_INLINE void BeforeLoad() { Event<AscendC::HardEvent::V_MTE2>(); }
    V2_INLINE void Load() { Event<AscendC::HardEvent::MTE2_V>(); }
    V2_INLINE void BeforeStore() { Event<AscendC::HardEvent::V_MTE3>(); }
    V2_INLINE void ScalarStore() { Event<AscendC::HardEvent::S_MTE3>(); }
    V2_INLINE void Stored()
    {
        // Complete both UB read ownership and GM write visibility before
        // any subsequent vector reuse, GM DMA read, or scalar gather.
        Event<AscendC::HardEvent::MTE3_V>();
        Event<AscendC::HardEvent::MTE3_MTE2>();
        Event<AscendC::HardEvent::MTE3_S>();
    }
#else
    V2_INLINE void SV() {}
    V2_INLINE void VS() {}
    V2_INLINE void Load() {}
    V2_INLINE void BeforeLoad() {}
    V2_INLINE void BeforeStore() {}
    V2_INLINE void Stored() {}
    V2_INLINE void ScalarStore() {}
#endif
};

class Field {
public:
    UVec mem;
    uint32_t q;
    Sync sync;
    V2_INLINE Field(UVec storage, uint32_t width, Sync barriers) : mem(storage), q(width), sync(barriers)
    {
        AscendC::Duplicate(Zero(), int32_t(0), q);
        AscendC::Duplicate(One(), int32_t(1), q);
        Barrier();
    }
    V2_INLINE static void Barrier() { AscendC::PipeBarrier<PIPE_V>(); }
    V2_INLINE Vec At(uint32_t slot) const { return mem[slot * DIGITS * q].template ReinterpretCast<int32_t>(); }
    V2_INLINE Vec Mask(uint32_t slot) const
    {
        return mem[(FIELD_SLOTS * DIGITS + sparse16::BUFFERS + slot) * q].template ReinterpretCast<int32_t>();
    }
    V2_INLINE Vec Work(uint32_t plane) const
    {
        return mem[(FIELD_SLOTS * DIGITS + plane) * q].template ReinterpretCast<int32_t>();
    }
    V2_INLINE Vec Zero() const { return Work(80); }
    V2_INLINE Vec One() const { return Work(81); }
    V2_INLINE static int32_t PrimeDigit(uint32_t j) { return (j == 4 || j == 5) ? 0 : j == 14 ? 65534 : 65535; }
    V2_INLINE void Copy(Vec out, Vec a)
    {
        for (uint32_t j = 0; j < DIGITS; ++j) {
            AscendC::Add(out[j * q], a[j * q], Zero(), q);
            Barrier();
        }
    }
    V2_INLINE void Constant(Vec out, const u::Uint256& a)
    {
        for (uint32_t j = 0; j < DIGITS; ++j)
            AscendC::Duplicate(out[j * q], int32_t((a[j / 2] >> (16 * (j % 2))) & 65535), q);
        Barrier();
    }
    V2_INLINE void Put(Vec out, uint32_t lane, const u::Uint256& a)
    {
        for (uint32_t j = 0; j < DIGITS; ++j)
            out.SetValue(j * q + lane, int32_t((a[j / 2] >> (16 * (j % 2))) & 65535));
    }
    V2_INLINE u::Uint256 Get(Vec a, uint32_t lane) const
    {
        u::Uint256 value{};
        for (uint32_t j = 0; j < DIGITS; ++j)
            value[j / 2] |= uint32_t(a.GetValue(j * q + lane)) << (16 * (j % 2));
        return value;
    }
    V2_INLINE void Select(Vec out, Vec yes, Vec no, Vec flag)
    {
        auto t = Work(31);
        for (uint32_t j = 0; j < DIGITS; ++j) {
            AscendC::Sub(t, yes[j * q], no[j * q], q);
            Barrier();
            AscendC::Mul(t, t, flag, q);
            Barrier();
            AscendC::Add(out[j * q], no[j * q], t, q);
            Barrier();
        }
    }
    V2_INLINE void ZeroMask(Vec flag, Vec a)
    {
        auto sum = Work(83), t = Work(84);
        AscendC::Duplicate(sum, int32_t(0), q);
        Barrier();
        for (uint32_t j = 0; j < DIGITS; ++j) {
            AscendC::Add(sum, sum, a[j * q], q);
            Barrier();
        }
        // 0<=sum<=16*65535, so only zero has a negative (sum-1).
        AscendC::Adds(t, sum, int32_t(-1), q);
        Barrier();
        AscendC::ShiftRight(t, t, int32_t(31), q);
        Barrier();
        AscendC::Sub(flag, Zero(), t, q);
        Barrier();
    }
    V2_INLINE bool Any(Vec flag)
    {
        sync.VS();
        bool any = false;
        for (uint32_t i = 0; i < q; ++i)
            any = any || flag.GetValue(i);
        sync.SV();
        return any;
    }
    V2_HEAVY void Multiply(Vec out, Vec a, Vec b)
    {
        sparse16::MultiplyTo(
            out.template ReinterpretCast<uint32_t>(), a.template ReinterpretCast<uint32_t>(),
            b.template ReinterpretCast<uint32_t>(), mem[FIELD_SLOTS * DIGITS * q], q);
    }
    V2_HEAVY void Square(Vec out, Vec a)
    {
        sparse16::SquareTo(
            out.template ReinterpretCast<uint32_t>(), a.template ReinterpretCast<uint32_t>(),
            mem[FIELD_SLOTS * DIGITS * q], q);
    }
    // Mask both halfwords of each int32 digit; the 0x0000ffff mask also
    // handles negative borrow intermediates without changing carry/sign logic.
    V2_HEAVY void Add(Vec out, Vec a, Vec b)
    {
        // Raw sum is <2p, in 17 radix-2^16 digits. Subtract p once,
        // selecting the subtraction iff top carry >= final borrow.
        auto t = Work(32), diff = Work(64), carry = Work(82), z = Work(83), lowMask = Work(84), borrow = Work(85),
             sign = Work(86), flag = Work(87);
        AscendC::Duplicate(carry, int32_t(0), q);
        AscendC::Duplicate(lowMask, int32_t(65535), q);
        Barrier();
        for (uint32_t j = 0; j < DIGITS; ++j) {
            AscendC::Add(z, a[j * q], b[j * q], q);
            Barrier();
            AscendC::Add(z, z, carry, q);
            Barrier();
            AscendC::ShiftRight(carry, z, int32_t(16), q);
            Barrier();
            AscendC::And(
                t[j * q].template ReinterpretCast<uint16_t>(), z.template ReinterpretCast<uint16_t>(),
                lowMask.template ReinterpretCast<uint16_t>(), int32_t(2 * q));
            Barrier();
        }
        AscendC::Duplicate(borrow, int32_t(0), q);
        Barrier();
        for (uint32_t j = 0; j < DIGITS; ++j) {
            AscendC::Adds(z, t[j * q], -PrimeDigit(j), q);
            Barrier();
            AscendC::Sub(z, z, borrow, q);
            Barrier();
            AscendC::ShiftRight(sign, z, int32_t(31), q);
            Barrier();
            AscendC::And(
                diff[j * q].template ReinterpretCast<uint16_t>(), z.template ReinterpretCast<uint16_t>(),
                lowMask.template ReinterpretCast<uint16_t>(), int32_t(2 * q));
            Barrier();
            AscendC::Sub(borrow, Zero(), sign, q);
            Barrier();
        }
        AscendC::Sub(flag, carry, borrow, q);
        Barrier();
        AscendC::ShiftRight(flag, flag, int32_t(31), q);
        Barrier();
        AscendC::Add(flag, flag, One(), q);
        Barrier();
        Select(out, diff, t, flag);
    }
    V2_HEAVY void Subtract(Vec out, Vec a, Vec b)
    {
        auto t = Work(32), borrow = Work(82), z = Work(83), h = Work(84), sign = Work(85), negative = Work(86),
             lowMask = Work(87);
        AscendC::Duplicate(borrow, int32_t(0), q);
        AscendC::Duplicate(lowMask, int32_t(65535), q);
        Barrier();
        for (uint32_t j = 0; j < DIGITS; ++j) {
            AscendC::Sub(z, a[j * q], b[j * q], q);
            Barrier();
            AscendC::Sub(z, z, borrow, q);
            Barrier();
            AscendC::ShiftRight(sign, z, int32_t(31), q);
            Barrier();
            AscendC::And(
                t[j * q].template ReinterpretCast<uint16_t>(), z.template ReinterpretCast<uint16_t>(),
                lowMask.template ReinterpretCast<uint16_t>(), int32_t(2 * q));
            Barrier();
            AscendC::Sub(borrow, Zero(), sign, q);
            Barrier();
        }
        AscendC::Add(negative, borrow, Zero(), q);
        Barrier();
        AscendC::Duplicate(borrow, int32_t(0), q);
        Barrier();
        for (uint32_t j = 0; j < DIGITS; ++j) {
            AscendC::Muls(h, negative, PrimeDigit(j), q);
            Barrier();
            AscendC::Add(z, t[j * q], h, q);
            Barrier();
            AscendC::Add(z, z, borrow, q);
            Barrier();
            AscendC::ShiftRight(borrow, z, int32_t(16), q);
            Barrier();
            AscendC::And(
                out[j * q].template ReinterpretCast<uint16_t>(), z.template ReinterpretCast<uint16_t>(),
                lowMask.template ReinterpretCast<uint16_t>(), int32_t(2 * q));
            Barrier();
        }
    }
    // Deliberately retain the mature scalar inverse. Includes extraction and
    // insertion in the timed device path; zero is mapped to zero for masks.
    V2_HEAVY bool Inverse(Vec out, Vec a)
    {
        sync.VS();
        bool success = true;
        for (uint32_t lane = 0; lane < q; ++lane) {
            auto x = Get(a, lane);
            u::Uint256 inverse{};
            if (!u::IsZero(x) && u::InverseMod(x, FieldPrime(), inverse) != u::Status::Success)
                success = false;
            Put(out, lane, inverse);
        }
        sync.SV();
        return success;
    }
    // Scalar UB lane movement, with explicit ownership handoff. src/dst
    // must be disjoint; out-of-range positions represent the empty product 1.
    V2_HEAVY void ShiftProductLanes(Vec dst, Vec src, uint32_t distance, bool reverse)
    {
        sync.VS();
        for (uint32_t digit = 0; digit < DIGITS; ++digit)
            for (uint32_t lane = 0; lane < q; ++lane) {
                const bool valid = reverse ? (lane + distance < q) : (lane >= distance);
                const uint32_t from = valid ? (reverse ? lane + distance : lane - distance) : 0;
                dst.SetValue(digit * q + lane, valid ? src.GetValue(digit * q + from) : (digit == 0 ? 1 : 0));
            }
        sync.SV();
    }
    // Explicit scratch contract: prefix/suffix/shifted are three disjoint
    // field slots, disjoint from a/out. Mask15 is reserved. out may alias a.
    // Each zero maps to zero, as in Inverse; no public-key semantics change.
    V2_HEAVY bool InverseBatch(Vec out, Vec a, Vec prefix, Vec suffix, Vec shifted)
    {
        if (q == 0)
            return true;
        auto zeros = Mask(15);
        ZeroMask(zeros, a);
        Constant(shifted, u::Uint256{{1}});
        Select(prefix, shifted, a, zeros);
        Copy(suffix, prefix);
        for (uint32_t distance = 1; distance < q; distance <<= 1) {
            ShiftProductLanes(shifted, prefix, distance, false);
            Multiply(prefix, prefix, shifted);
        }
        for (uint32_t distance = 1; distance < q; distance <<= 1) {
            ShiftProductLanes(shifted, suffix, distance, true);
            Multiply(suffix, suffix, shifted);
        }
        sync.VS();
        auto total = Get(prefix, q - 1);
        u::Uint256 inverse{};
        const bool success = !u::IsZero(total) && u::InverseMod(total, FieldPrime(), inverse) == u::Status::Success;
        sync.SV();
        if (!success)
            return false;
        Constant(out, inverse);
        ShiftProductLanes(shifted, prefix, 1, false);
        Multiply(out, out, shifted);
        ShiftProductLanes(shifted, suffix, 1, true);
        Multiply(out, out, shifted);
        Constant(shifted, u::Uint256{});
        Select(out, shifted, out, zeros);
        return true;
    }
    V2_INLINE void Load(Vec out, Global source, uint32_t offset)
    {
        sync.BeforeLoad();
        AscendC::DataCopy(out.template ReinterpretCast<uint32_t>(), source[offset], DIGITS * q);
        sync.Load();
    }
    V2_INLINE void Store(Global dest, uint32_t offset, Vec a)
    {
        sync.BeforeStore();
        AscendC::DataCopy(dest[offset], a.template ReinterpretCast<uint32_t>(), DIGITS * q);
        sync.Stored();
    }
};
} // namespace cann_crypto::math::sm2_vector
