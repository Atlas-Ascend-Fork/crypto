/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_GF2_POLY_M8_OPS_HPP
#define CANN_CRYPTO_GF2_POLY_M8_OPS_HPP

#include "gf2_poly_common.hpp"

namespace NsGf2Poly {

// Low-level UB pointer alias, pipe synchronization primitives, DMA wrappers, and 8/16-bit vector intrinsics for m=8.

using M8Ptr = UbPtr;

template <event_t EV>
static __aicore__ __attribute__((always_inline)) inline void M8SetMte2S()
{
#if defined(__CCE_AICORE__)
    set_flag(PIPE_MTE2, PIPE_S, EV);
#else
    SetFlag<HardEvent::MTE2_S>(EV);
#endif
}

template <event_t EV>
static __aicore__ __attribute__((always_inline)) inline void M8WaitMte2S()
{
#if defined(__CCE_AICORE__)
    wait_flag(PIPE_MTE2, PIPE_S, EV);
#else
    WaitFlag<HardEvent::MTE2_S>(EV);
#endif
}

template <event_t EV>
static __aicore__ __attribute__((always_inline)) inline void M8SyncMte2S()
{
    M8SetMte2S<EV>();
    M8WaitMte2S<EV>();
}

template <event_t EV>
static __aicore__ __attribute__((always_inline)) inline void M8SetSV()
{
#if defined(__CCE_AICORE__)
    set_flag(PIPE_S, PIPE_V, EV);
#else
    SetFlag<HardEvent::S_V>(EV);
#endif
}

template <event_t EV>
static __aicore__ __attribute__((always_inline)) inline void M8WaitSV()
{
#if defined(__CCE_AICORE__)
    wait_flag(PIPE_S, PIPE_V, EV);
#else
    WaitFlag<HardEvent::S_V>(EV);
#endif
}

template <event_t EV>
static __aicore__ __attribute__((always_inline)) inline void M8SyncSMte3()
{
#if defined(__CCE_AICORE__)
    set_flag(PIPE_S, PIPE_MTE3, EV);
    wait_flag(PIPE_S, PIPE_MTE3, EV);
#else
    SetFlag<HardEvent::S_MTE3>(EV);
    WaitFlag<HardEvent::S_MTE3>(EV);
#endif
}

template <event_t EV>
static __aicore__ __attribute__((always_inline)) inline void M8SetMte2V()
{
#if defined(__CCE_AICORE__)
    set_flag(PIPE_MTE2, PIPE_V, EV);
#else
    SetFlag<HardEvent::MTE2_V>(EV);
#endif
}

template <event_t EV>
static __aicore__ __attribute__((always_inline)) inline void M8WaitMte2V()
{
#if defined(__CCE_AICORE__)
    wait_flag(PIPE_MTE2, PIPE_V, EV);
#else
    WaitFlag<HardEvent::MTE2_V>(EV);
#endif
}

template <event_t EV>
static __aicore__ __attribute__((always_inline)) inline void M8SetVMte2()
{
#if defined(__CCE_AICORE__)
    set_flag(PIPE_V, PIPE_MTE2, EV);
#else
    SetFlag<HardEvent::V_MTE2>(EV);
#endif
}

template <event_t EV>
static __aicore__ __attribute__((always_inline)) inline void M8WaitVMte2()
{
#if defined(__CCE_AICORE__)
    wait_flag(PIPE_V, PIPE_MTE2, EV);
#else
    WaitFlag<HardEvent::V_MTE2>(EV);
#endif
}

template <event_t EV>
static __aicore__ __attribute__((always_inline)) inline void M8SyncVMte2()
{
    M8SetVMte2<EV>();
    M8WaitVMte2<EV>();
}

template <event_t EV>
static __aicore__ __attribute__((always_inline)) inline void M8SetVMte3()
{
#if defined(__CCE_AICORE__)
    set_flag(PIPE_V, PIPE_MTE3, EV);
#else
    SetFlag<HardEvent::V_MTE3>(EV);
#endif
}

template <event_t EV>
static __aicore__ __attribute__((always_inline)) inline void M8WaitVMte3()
{
#if defined(__CCE_AICORE__)
    wait_flag(PIPE_V, PIPE_MTE3, EV);
#else
    WaitFlag<HardEvent::V_MTE3>(EV);
#endif
}

template <event_t EV>
static __aicore__ __attribute__((always_inline)) inline void M8SyncVMte3()
{
    M8SetVMte3<EV>();
    M8WaitVMte3<EV>();
}

template <event_t EV>
static __aicore__ __attribute__((always_inline)) inline void M8SetMte3V()
{
#if defined(__CCE_AICORE__)
    set_flag(PIPE_MTE3, PIPE_V, EV);
#else
    SetFlag<HardEvent::MTE3_V>(EV);
#endif
}

template <event_t EV>
static __aicore__ __attribute__((always_inline)) inline void M8WaitMte3V()
{
#if defined(__CCE_AICORE__)
    wait_flag(PIPE_MTE3, PIPE_V, EV);
#else
    WaitFlag<HardEvent::MTE3_V>(EV);
#endif
}

// 32-byte and byte-aligned DMA wrappers delegating to shared UB operations.
static __aicore__ __attribute__((always_inline)) inline void M8FastGmToUb32(
    M8Ptr dst, __gm__ uint8_t* src, uint32_t byteLen)
{
    UbGmToUb32B(dst, src, byteLen);
}

static __aicore__ __attribute__((always_inline)) inline void M8FastUbToGm32(
    __gm__ uint8_t* dst, M8Ptr src, uint32_t byteLen)
{
    UbToGm32B(dst, src, byteLen);
}

static __aicore__ __attribute__((always_inline)) inline void M8RawGmToUbAlign8(
    M8Ptr dst, __gm__ uint8_t* src, uint32_t byteLen)
{
    UbGmToUbAlign8(dst, src, byteLen);
}

static __aicore__ __attribute__((always_inline)) inline void M8RawUbToGmAlign8(
    __gm__ uint8_t* dst, M8Ptr src, uint32_t byteLen)
{
    UbToGmAlign8(dst, src, byteLen);
}

static __aicore__ __attribute__((always_inline)) inline uint8_t M8LoadU8(M8Ptr base, uint32_t idx)
{
#if defined(__CCE_AICORE__)
    return reinterpret_cast<__ubuf__ volatile uint8_t*>(base.p)[idx];
#else
    return LocalTensor<uint8_t>(base.p).GetValue(idx);
#endif
}

static __aicore__ __attribute__((always_inline)) inline void M8StoreU8(M8Ptr base, uint32_t idx, uint8_t val)
{
#if defined(__CCE_AICORE__)
    reinterpret_cast<__ubuf__ volatile uint8_t*>(base.p)[idx] = val;
#else
    LocalTensor<uint8_t>(base.p).SetValue(idx, val);
#endif
}

static __aicore__ __attribute__((always_inline)) inline void M8StoreU64(M8Ptr base, uint32_t idx64, uint64_t val)
{
    UbStoreU64(base, idx64, val);
}

static __aicore__ __attribute__((always_inline)) inline void M8PDup16(M8Ptr dst, int16_t val, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vector_dup((__ubuf__ int16_t*)dst.p, val, reps, 1, 1, 8, 8);
#else
    Duplicate<int16_t>(LocalTensor<int16_t>(dst.p), val, static_cast<int32_t>(reps) * 128);
#endif
}

static __aicore__ __attribute__((always_inline)) inline void M8PBrcb16(M8Ptr dst, M8Ptr src, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vbrcb((__ubuf__ uint16_t*)dst.p, (__ubuf__ uint16_t*)src.p, 1, 8, reps);
#else
    Brcb<uint16_t>(LocalTensor<uint16_t>(dst.p), LocalTensor<uint16_t>(src.p), reps, BrcbRepeatParams(1, 8));
#endif
}

static __aicore__ __attribute__((always_inline)) inline void M8PGatherU16(M8Ptr dst, M8Ptr src, M8Ptr off, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    const uint32_t baseAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(src.p));
    vgather((__ubuf__ uint16_t*)dst.p, (__ubuf__ uint32_t*)off.p, baseAddr, 8U, reps);
#else
    Gather<uint16_t>(
        LocalTensor<uint16_t>(dst.p), LocalTensor<uint16_t>(src.p), LocalTensor<uint32_t>(off.p), 0U, 128ULL, reps, 8U);
#endif
}

static __aicore__ __attribute__((always_inline)) inline void M8PCastU8ToF16(M8Ptr dst, M8Ptr src, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vconv_u82f16((__ubuf__ half*)dst.p, (__ubuf__ uint8_t*)src.p, reps, 1, 1, 8, 4);
#else
    Cast<half, uint8_t>(
        LocalTensor<half>(dst.p), LocalTensor<uint8_t>(src.p), RoundMode::CAST_NONE, static_cast<int32_t>(reps) * 128);
#endif
}

static __aicore__ __attribute__((always_inline)) inline void M8PCastF16ToS16R(M8Ptr dst, M8Ptr src, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vconv_f162s16r((__ubuf__ int16_t*)dst.p, (__ubuf__ half*)src.p, reps, 1, 1, 8, 8);
#else
    Cast<int16_t, half>(
        LocalTensor<int16_t>(dst.p), LocalTensor<half>(src.p), RoundMode::CAST_RINT, static_cast<int32_t>(reps) * 128);
#endif
}

static __aicore__ __attribute__((always_inline)) inline void M8PCastS16ToF16(M8Ptr dst, M8Ptr src, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vconv_s162f16((__ubuf__ half*)dst.p, (__ubuf__ int16_t*)src.p, reps, 1, 1, 8, 8);
#else
    Cast<half, int16_t>(
        LocalTensor<half>(dst.p), LocalTensor<int16_t>(src.p), RoundMode::CAST_NONE, static_cast<int32_t>(reps) * 128);
#endif
}

static __aicore__ __attribute__((always_inline)) inline void M8PCastF16ToU8Z(M8Ptr dst, M8Ptr src, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vconv_f162u8z((__ubuf__ uint8_t*)dst.p, (__ubuf__ half*)src.p, reps, 1, 1, 4, 8);
#else
    Cast<uint8_t, half>(
        LocalTensor<uint8_t>(dst.p), LocalTensor<half>(src.p), RoundMode::CAST_TRUNC, static_cast<int32_t>(reps) * 128);
#endif
}

static __aicore__ __attribute__((always_inline)) inline void M8PCastF16ToS32R(M8Ptr dst, M8Ptr src, uint8_t reps128)
{
#if defined(__CCE_AICORE__)
    vconv_f162s32r((__ubuf__ int32_t*)dst.p, (__ubuf__ half*)src.p, static_cast<uint8_t>(reps128 * 2U), 1, 1, 8, 4);
#else
    Cast<int32_t, half>(
        LocalTensor<int32_t>(dst.p), LocalTensor<half>(src.p), RoundMode::CAST_RINT,
        static_cast<int32_t>(reps128) * 128);
#endif
}

static __aicore__ __attribute__((always_inline)) inline void M8PVor(
    M8Ptr dst, M8Ptr s0, M8Ptr s1, uint8_t reps, const BinaryRepeatParams& rp)
{
    UbVor(dst, s0, s1, reps, rp);
}

static __aicore__ __attribute__((always_inline)) inline void M8PVand(
    M8Ptr dst, M8Ptr s0, M8Ptr s1, uint8_t reps, const BinaryRepeatParams& rp)
{
    UbVand(dst, s0, s1, reps, rp);
}

// Even/odd mask broadcast across paired vectors to avoid UB sub-bank read-port conflicts.
template <bool S0_ODD>
static __aicore__ __attribute__((always_inline)) inline void M8PAndRp16Split(
    M8Ptr dst, M8Ptr s0, M8Ptr maskPairEven, uint8_t hr0, uint8_t hr1)
{
    const M8Ptr m0 = S0_ODD ? maskPairEven : maskPairEven.B(256);
    const M8Ptr m1 = S0_ODD ? maskPairEven.B(256) : maskPairEven;
    const BinaryRepeatParams rp16{1, 1, 1, 16, 16, 0};
    M8PVand(dst, s0, m0, hr0, rp16);
    M8PVand(dst.B(256), s0.B(256), m1, hr1, rp16);
}

template <bool S0_ODD>
static __aicore__ __attribute__((always_inline)) inline void M8PAndRp16(
    M8Ptr dst, M8Ptr s0, M8Ptr maskPairEven, uint8_t halfReps)
{
    M8PAndRp16Split<S0_ODD>(dst, s0, maskPairEven, halfReps, halfReps);
}

// Generalized odd/even-repeat mask broadcast (requires reps >= 2).
template <bool S0_ODD>
static __aicore__ __attribute__((always_inline)) inline void M8PAndRp16Gen(
    M8Ptr dst, M8Ptr s0, M8Ptr maskPairEven, uint8_t reps)
{
    M8PAndRp16Split<S0_ODD>(
        dst, s0, maskPairEven, static_cast<uint8_t>((reps + 1U) >> 1), static_cast<uint8_t>(reps >> 1));
}

static __aicore__ __attribute__((always_inline)) inline uint8_t M8CalcRepsMin2(uint32_t curRows)
{
    const uint32_t r = (curRows + 127U) >> 7;
    return static_cast<uint8_t>((r < 2U) ? 2U : r);
}

static __aicore__ __attribute__((always_inline)) inline void M8PVadd16(M8Ptr dst, M8Ptr s0, M8Ptr s1, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vadd((__ubuf__ int16_t*)dst.p, (__ubuf__ int16_t*)s0.p, (__ubuf__ int16_t*)s1.p, reps, 1, 1, 1, 8, 8, 8);
#else
    Add<int16_t, false>(
        LocalTensor<int16_t>(dst.p), LocalTensor<int16_t>(s0.p), LocalTensor<int16_t>(s1.p), MASK_PLACEHOLDER, reps,
        BinaryRepeatParams{1, 1, 1, 8, 8, 8});
#endif
}

static __aicore__ __attribute__((always_inline)) inline void M8PVsub16(M8Ptr dst, M8Ptr s0, M8Ptr s1, uint8_t reps)
{
    UbVsub16(dst, s0, s1, reps, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
}

static __aicore__ __attribute__((always_inline)) inline void M8PVmul16(M8Ptr dst, M8Ptr s0, M8Ptr s1, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vmul((__ubuf__ int16_t*)dst.p, (__ubuf__ int16_t*)s0.p, (__ubuf__ int16_t*)s1.p, reps, 1, 1, 1, 8, 8, 8);
#else
    Mul<int16_t, false>(
        LocalTensor<int16_t>(dst.p), LocalTensor<int16_t>(s0.p), LocalTensor<int16_t>(s1.p), MASK_PLACEHOLDER, reps,
        BinaryRepeatParams{1, 1, 1, 8, 8, 8});
#endif
}

static __aicore__ __attribute__((always_inline)) inline void M8PVshl16(M8Ptr dst, M8Ptr src, uint32_t sh, uint8_t reps)
{
    UbVshl16Strided(dst, src, sh, reps, 1, 1, 8, 8);
}

static __aicore__ __attribute__((always_inline)) inline void M8PVshr16(M8Ptr dst, M8Ptr src, uint32_t sh, uint8_t reps)
{
    UbVshr16(dst, src, sh, reps);
}

// Per-core row partitioning and UB base pointer setup shared by single-tile and streaming m=8 kernels.
struct M8CoreSession {
    int64_t startRow = 0;
    int64_t coreRows = 0;
    M8Ptr u0;
#if !defined(__CCE_AICORE__)
    TPipe cpuPipe;
    TBuf<TPosition::VECCALC> cpuBuf;
#endif

    __aicore__ __attribute__((always_inline)) inline bool Init(const Gf2PolyTilingData* td)
    {
        ComputeCoreRange(td, GetBlockIdx(), startRow, coreRows);
        if (coreRows <= 0) {
            return false;
        }
#if defined(__CCE_AICORE__)
        u0 = M8Ptr(reinterpret_cast<__ubuf__ uint8_t*>(0));
#else
        cpuPipe.InitBuffer(cpuBuf, 736U * 256U);
        u0 = M8Ptr(cpuBuf.Get<uint8_t>().GetPhyAddr());
#endif
        SetMaskNorm();
        SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
        return true;
    }
};

} // namespace NsGf2Poly

#endif
