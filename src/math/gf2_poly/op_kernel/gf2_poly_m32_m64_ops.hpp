/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_GF2_POLY_M32_M64_OPS_HPP
#define CANN_CRYPTO_GF2_POLY_M32_M64_OPS_HPP

#include "gf2_poly_common.hpp"

namespace NsGf2Poly {
namespace DetailM32M64 {

// Direct UB pointer wrapper, DMA primitives, scalar UB accessors, and raw vector ALU helpers for m=32 and m=64.

struct SwBuf {
    __ubuf__ int32_t* p;
    __aicore__ inline explicit SwBuf(__ubuf__ int32_t* rawPtr = nullptr) : p(rawPtr) {}
    __aicore__ inline explicit SwBuf(const LocalTensor<int32_t>& x) : p((__ubuf__ int32_t*)x.GetPhyAddr()) {}
    __aicore__ inline SwBuf At(int32_t off) const { return SwBuf(p + off); }
};

static __aicore__ inline void M32RawGmToUb(SwBuf dst, int32_t dOff, __gm__ uint8_t* src, uint32_t byteLen)
{
#if defined(__CCE_AICORE__)
    copy_gm_to_ubuf_align_b8((__ubuf__ void*)(dst.p + dOff), (__gm__ void*)src, 0, 1, byteLen, 0, 0, 0, 0);
#else
    GlobalTensor<uint8_t> gm;
    gm.SetGlobalBuffer(src, byteLen);
    DataCopyPad(
        LocalTensor<uint8_t>((uint8_t*)(dst.p + dOff)), gm, DataCopyExtParams{1, byteLen, 0, 0, 0},
        DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
#endif
}

static __aicore__ inline void M32RawUbToGm(__gm__ uint8_t* dst, SwBuf src, int32_t sOff, uint32_t byteLen)
{
#if defined(__CCE_AICORE__)
    copy_ubuf_to_gm_align_b8((__gm__ void*)dst, (__ubuf__ void*)(src.p + sOff), 0, 1, byteLen, 0, 0, 0, 0);
#else
    GlobalTensor<uint8_t> gm;
    gm.SetGlobalBuffer(dst, byteLen);
    DataCopyPad(gm, LocalTensor<uint8_t>((uint8_t*)(src.p + sOff)), DataCopyExtParams{1, byteLen, 0, 0, 0});
#endif
}

static __aicore__ inline void M32RawGmToUb32(SwBuf dst, int32_t dOff, __gm__ uint8_t* src, uint32_t byteLen)
{
#if defined(__CCE_AICORE__)
    copy_gm_to_ubuf((__ubuf__ void*)(dst.p + dOff), (__gm__ void*)src, 0, 1, static_cast<uint16_t>(byteLen >> 5), 0, 0);
#else
    GlobalTensor<uint8_t> gm;
    gm.SetGlobalBuffer(src, byteLen);
    DataCopy(LocalTensor<uint8_t>((uint8_t*)(dst.p + dOff)), gm, byteLen);
#endif
}

static __aicore__ inline void M32RawUbToGm32(__gm__ uint8_t* dst, SwBuf src, int32_t sOff, uint32_t byteLen)
{
#if defined(__CCE_AICORE__)
    copy_ubuf_to_gm((__gm__ void*)dst, (__ubuf__ void*)(src.p + sOff), 0, 1, static_cast<uint16_t>(byteLen >> 5), 0, 0);
#else
    GlobalTensor<uint8_t> gm;
    gm.SetGlobalBuffer(dst, byteLen);
    DataCopy(gm, LocalTensor<uint8_t>((uint8_t*)(src.p + sOff)), byteLen);
#endif
}

static __aicore__ inline void M32FastGmToUb(
    SwBuf dst, int32_t dOff, __gm__ uint8_t* src, uint32_t byteLen, bool ptrOk32)
{
    if (__builtin_expect(ptrOk32 && ((byteLen & 31U) == 0U), 1)) {
        M32RawGmToUb32(dst, dOff, src, byteLen);
    } else {
        M32RawGmToUb(dst, dOff, src, byteLen);
    }
}

static __aicore__ inline void M32FastUbToGm(
    __gm__ uint8_t* dst, SwBuf src, int32_t sOff, uint32_t byteLen, bool ptrOk32)
{
    if (__builtin_expect(ptrOk32 && ((byteLen & 31U) == 0U), 1)) {
        M32RawUbToGm32(dst, src, sOff, byteLen);
    } else {
        M32RawUbToGm(dst, src, sOff, byteLen);
    }
}

static __aicore__ inline bool M32IsPtr32Aligned(__gm__ const uint8_t* p)
{
    return (reinterpret_cast<uintptr_t>(p) & 31U) == 0U;
}

static __aicore__ inline uint32_t SwLoadU32(SwBuf base, int32_t i32Off, uint32_t idx32 = 0U)
{
#if defined(__CCE_AICORE__)
    return reinterpret_cast<__ubuf__ volatile uint32_t*>(base.p + i32Off)[idx32];
#else
    return LocalTensor<uint32_t>((uint8_t*)(base.p + i32Off)).GetValue(idx32);
#endif
}

static __aicore__ inline uint64_t SwLoadU64(SwBuf base, int32_t i32Off, uint32_t idx64 = 0U)
{
#if defined(__CCE_AICORE__)
    return reinterpret_cast<__ubuf__ volatile uint64_t*>(base.p + i32Off)[idx64];
#else
    return LocalTensor<uint64_t>((uint8_t*)(base.p + i32Off)).GetValue(idx64);
#endif
}

static __aicore__ inline void SwStoreU64(SwBuf base, int32_t i32Off, uint32_t idx64, uint64_t val)
{
#if defined(__CCE_AICORE__)
    reinterpret_cast<__ubuf__ volatile uint64_t*>(base.p + i32Off)[idx64] = val;
#else
    LocalTensor<uint64_t>((uint8_t*)(base.p + i32Off)).SetValue(idx64, val);
#endif
}

static __aicore__ inline void SwStoreU32(SwBuf base, int32_t i32Off, uint32_t idx32, uint32_t val)
{
#if defined(__CCE_AICORE__)
    reinterpret_cast<__ubuf__ volatile uint32_t*>(base.p + i32Off)[idx32] = val;
#else
    LocalTensor<uint32_t>((uint8_t*)(base.p + i32Off)).SetValue(idx32, val);
#endif
}

static __aicore__ inline void SwDup32(SwBuf d, int32_t dOff, int32_t val, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vector_dup(d.p + dOff, val, reps, 1, 1, 8, 0);
#else
    Duplicate<int32_t>(LocalTensor<int32_t>((uint8_t*)(d.p + dOff)), val, static_cast<int32_t>(reps) * 64);
#endif
}

static __aicore__ inline void SwDup16(SwBuf d, int32_t dOff16, int16_t val, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vector_dup((__ubuf__ int16_t*)d.p + dOff16, val, reps, 1, 1, 8, 0);
#else
    Duplicate<int16_t>(LocalTensor<int16_t>((uint8_t*)((int16_t*)d.p + dOff16)), val, static_cast<int32_t>(reps) * 128);
#endif
}

static __aicore__ inline void SwOr(
    SwBuf d, int32_t dOff, SwBuf s0, int32_t s0Off, SwBuf s1, int32_t s1Off, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vor((__ubuf__ int16_t*)(d.p + dOff), (__ubuf__ int16_t*)(s0.p + s0Off), (__ubuf__ int16_t*)(s1.p + s1Off), reps, 1,
        1, 1, 8, 8, 8);
#else
    RawVor(
        LocalTensor<int32_t>((uint8_t*)(d.p + dOff)), LocalTensor<int32_t>((uint8_t*)(s0.p + s0Off)),
        LocalTensor<int32_t>((uint8_t*)(s1.p + s1Off)), reps, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
#endif
}

static __aicore__ inline void SwOr16(
    SwBuf d, int32_t dOff16, SwBuf s0, int32_t s0Off16, SwBuf s1, int32_t s1Off16, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vor((__ubuf__ int16_t*)d.p + dOff16, (__ubuf__ int16_t*)s0.p + s0Off16, (__ubuf__ int16_t*)s1.p + s1Off16, reps, 1,
        1, 1, 8, 8, 8);
#else
    RawVor(
        LocalTensor<int16_t>((uint8_t*)((int16_t*)d.p + dOff16)),
        LocalTensor<int16_t>((uint8_t*)((int16_t*)s0.p + s0Off16)),
        LocalTensor<int16_t>((uint8_t*)((int16_t*)s1.p + s1Off16)), reps, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
#endif
}

static __aicore__ inline void SwOrDstRs(
    SwBuf d, int32_t dOff, SwBuf s0, int32_t s0Off, SwBuf s1, int32_t s1Off, uint8_t reps, uint8_t dstRs)
{
#if defined(__CCE_AICORE__)
    vor((__ubuf__ int16_t*)(d.p + dOff), (__ubuf__ int16_t*)(s0.p + s0Off), (__ubuf__ int16_t*)(s1.p + s1Off), reps, 1,
        1, 1, dstRs, 8, 8);
#else
    RawVor(
        LocalTensor<int32_t>((uint8_t*)(d.p + dOff)), LocalTensor<int32_t>((uint8_t*)(s0.p + s0Off)),
        LocalTensor<int32_t>((uint8_t*)(s1.p + s1Off)), reps, BinaryRepeatParams{1, 1, 1, dstRs, 8, 8});
#endif
}

static __aicore__ inline void SwOrBlkStride(
    SwBuf d, int32_t dOff, SwBuf s0, int32_t s0Off, uint8_t reps, uint8_t dBS, uint8_t sBS, uint8_t dRS, uint8_t sRS)
{
#if defined(__CCE_AICORE__)
    __ubuf__ int16_t* ps = (__ubuf__ int16_t*)(s0.p + s0Off);
    vor((__ubuf__ int16_t*)(d.p + dOff), ps, ps, reps, dBS, sBS, sBS, dRS, sRS, sRS);
#else
    LocalTensor<int32_t> ts((uint8_t*)(s0.p + s0Off));
    RawVor(
        LocalTensor<int32_t>((uint8_t*)(d.p + dOff)), ts, ts, reps, BinaryRepeatParams{dBS, sBS, sBS, dRS, sRS, sRS});
#endif
}

static __aicore__ inline void SwAnd(
    SwBuf d, int32_t dOff, SwBuf s0, int32_t s0Off, SwBuf s1, int32_t s1Off, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vand(
        (__ubuf__ int16_t*)(d.p + dOff), (__ubuf__ int16_t*)(s0.p + s0Off), (__ubuf__ int16_t*)(s1.p + s1Off), reps, 1,
        1, 1, 8, 8, 8);
#else
    RawVand(
        LocalTensor<int32_t>((uint8_t*)(d.p + dOff)), LocalTensor<int32_t>((uint8_t*)(s0.p + s0Off)),
        LocalTensor<int32_t>((uint8_t*)(s1.p + s1Off)), reps, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
#endif
}

static __aicore__ inline void SwAndRep0(
    SwBuf d, int32_t dOff, SwBuf s0, int32_t s0Off, SwBuf s1, int32_t s1Off, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vand(
        (__ubuf__ int16_t*)(d.p + dOff), (__ubuf__ int16_t*)(s0.p + s0Off), (__ubuf__ int16_t*)(s1.p + s1Off), reps, 1,
        1, 1, 8, 8, 0);
#else
    RawVand(
        LocalTensor<int32_t>((uint8_t*)(d.p + dOff)), LocalTensor<int32_t>((uint8_t*)(s0.p + s0Off)),
        LocalTensor<int32_t>((uint8_t*)(s1.p + s1Off)), reps, BinaryRepeatParams{1, 1, 1, 8, 8, 0});
#endif
}

static __aicore__ inline void SwAnd16(
    SwBuf d, int32_t dOff16, SwBuf s0, int32_t s0Off16, SwBuf s1, int32_t s1Off16, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vand(
        (__ubuf__ int16_t*)d.p + dOff16, (__ubuf__ int16_t*)s0.p + s0Off16, (__ubuf__ int16_t*)s1.p + s1Off16, reps, 1,
        1, 1, 8, 8, 8);
#else
    RawVand(
        LocalTensor<int16_t>((uint8_t*)((int16_t*)d.p + dOff16)),
        LocalTensor<int16_t>((uint8_t*)((int16_t*)s0.p + s0Off16)),
        LocalTensor<int16_t>((uint8_t*)((int16_t*)s1.p + s1Off16)), reps, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
#endif
}

template <bool SRC_ODD>
static __aicore__ inline void SwAndKnownParity(
    SwBuf d, int32_t dOff, SwBuf s0, int32_t s0Off, SwBuf cBase, int32_t mEvenOff, uint8_t reps)
{
    SwAnd(d, dOff, s0, s0Off, cBase, mEvenOff + (SRC_ODD ? 0 : 64), reps);
}

template <bool SRC_ODD>
static __aicore__ inline void SwAnd2Vec(
    SwBuf d, int32_t dOff, SwBuf s0, int32_t s0Off, SwBuf cBase, int32_t mEvenOff, uint8_t reps)
{
    const uint8_t r0 = static_cast<uint8_t>((reps + 1U) >> 1);
    const uint8_t r1 = static_cast<uint8_t>(reps >> 1);
    constexpr int32_t m0Off = SRC_ODD ? 0 : 64;
    constexpr int32_t m1Off = SRC_ODD ? 64 : 0;
#if defined(__CCE_AICORE__)
    vand(
        (__ubuf__ int16_t*)(d.p + dOff), (__ubuf__ int16_t*)(s0.p + s0Off),
        (__ubuf__ int16_t*)(cBase.p + mEvenOff + m0Off), r0, 1, 1, 1, 16, 16, 0);
    vand(
        (__ubuf__ int16_t*)(d.p + dOff + 64), (__ubuf__ int16_t*)(s0.p + s0Off + 64),
        (__ubuf__ int16_t*)(cBase.p + mEvenOff + m1Off), r1, 1, 1, 1, 16, 16, 0);
#else
    const BinaryRepeatParams rp{1, 1, 1, 16, 16, 0};
    RawVand(
        LocalTensor<int32_t>((uint8_t*)(d.p + dOff)), LocalTensor<int32_t>((uint8_t*)(s0.p + s0Off)),
        LocalTensor<int32_t>((uint8_t*)(cBase.p + mEvenOff + m0Off)), r0, rp);
    RawVand(
        LocalTensor<int32_t>((uint8_t*)(d.p + dOff + 64)), LocalTensor<int32_t>((uint8_t*)(s0.p + s0Off + 64)),
        LocalTensor<int32_t>((uint8_t*)(cBase.p + mEvenOff + m1Off)), r1, rp);
#endif
}

static __aicore__ inline void SwSub16(
    SwBuf d, int32_t dOff, SwBuf s0, int32_t s0Off, SwBuf s1, int32_t s1Off, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vsub(
        (__ubuf__ int16_t*)(d.p + dOff), (__ubuf__ int16_t*)(s0.p + s0Off), (__ubuf__ int16_t*)(s1.p + s1Off), reps, 1,
        1, 1, 8, 8, 8);
#else
    RawVsub<int16_t>(
        LocalTensor<int16_t>((uint8_t*)(d.p + dOff)), LocalTensor<int16_t>((uint8_t*)(s0.p + s0Off)),
        LocalTensor<int16_t>((uint8_t*)(s1.p + s1Off)), reps, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
#endif
}

static __aicore__ inline void SwSub16Off(
    SwBuf d, int32_t dOff16, SwBuf s0, int32_t s0Off16, SwBuf s1, int32_t s1Off16, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vsub(
        (__ubuf__ int16_t*)d.p + dOff16, (__ubuf__ int16_t*)s0.p + s0Off16, (__ubuf__ int16_t*)s1.p + s1Off16, reps, 1,
        1, 1, 8, 8, 8);
#else
    RawVsub<int16_t>(
        LocalTensor<int16_t>((uint8_t*)((int16_t*)d.p + dOff16)),
        LocalTensor<int16_t>((uint8_t*)((int16_t*)s0.p + s0Off16)),
        LocalTensor<int16_t>((uint8_t*)((int16_t*)s1.p + s1Off16)), reps, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
#endif
}

static __aicore__ inline void SwSub16DstRs(
    SwBuf d, int32_t dOff, SwBuf s0, int32_t s0Off, SwBuf s1, int32_t s1Off, uint8_t reps, uint8_t dstRs)
{
#if defined(__CCE_AICORE__)
    vsub(
        (__ubuf__ int16_t*)(d.p + dOff), (__ubuf__ int16_t*)(s0.p + s0Off), (__ubuf__ int16_t*)(s1.p + s1Off), reps, 1,
        1, 1, dstRs, 8, 8);
#else
    RawVsub<int16_t>(
        LocalTensor<int16_t>((uint8_t*)(d.p + dOff)), LocalTensor<int16_t>((uint8_t*)(s0.p + s0Off)),
        LocalTensor<int16_t>((uint8_t*)(s1.p + s1Off)), reps, BinaryRepeatParams{1, 1, 1, dstRs, 8, 8});
#endif
}

static __aicore__ inline void SwAdd32(
    SwBuf d, int32_t dOff, SwBuf s0, int32_t s0Off, SwBuf s1, int32_t s1Off, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vadd(d.p + dOff, s0.p + s0Off, s1.p + s1Off, reps, 1, 1, 1, 8, 8, 8);
#else
    RawVadd<int32_t>(
        LocalTensor<int32_t>((uint8_t*)(d.p + dOff)), LocalTensor<int32_t>((uint8_t*)(s0.p + s0Off)),
        LocalTensor<int32_t>((uint8_t*)(s1.p + s1Off)), reps, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
#endif
}

static __aicore__ inline void SwMul32(
    SwBuf d, int32_t dOff, SwBuf s0, int32_t s0Off, SwBuf s1, int32_t s1Off, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vmul(d.p + dOff, s0.p + s0Off, s1.p + s1Off, reps, 1, 1, 1, 8, 8, 8);
#else
    RawVmul<int32_t>(
        LocalTensor<int32_t>((uint8_t*)(d.p + dOff)), LocalTensor<int32_t>((uint8_t*)(s0.p + s0Off)),
        LocalTensor<int32_t>((uint8_t*)(s1.p + s1Off)), reps, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
#endif
}

static __aicore__ inline void SwMuls32(SwBuf d, int32_t dOff, SwBuf s0, int32_t s0Off, int32_t val, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vmuls(d.p + dOff, s0.p + s0Off, val, reps, 1, 1, 8, 8);
#else
    RawVmuls<int32_t>(
        LocalTensor<int32_t>((uint8_t*)(d.p + dOff)), LocalTensor<int32_t>((uint8_t*)(s0.p + s0Off)), val, reps,
        UnaryRepeatParams{1, 1, 8, 8});
#endif
}

static __aicore__ inline void SwMuls16(SwBuf d, int32_t dOff16, SwBuf s0, int32_t s0Off16, int16_t val, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vmuls((__ubuf__ int16_t*)d.p + dOff16, (__ubuf__ int16_t*)s0.p + s0Off16, val, reps, 1, 1, 8, 8);
#else
    RawVmuls<int16_t>(
        LocalTensor<int16_t>((uint8_t*)((int16_t*)d.p + dOff16)),
        LocalTensor<int16_t>((uint8_t*)((int16_t*)s0.p + s0Off16)), val, reps, UnaryRepeatParams{1, 1, 8, 8});
#endif
}

static __aicore__ inline void SwShl32(SwBuf d, int32_t dOff, SwBuf s0, int32_t s0Off, uint32_t sh, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vshl((__ubuf__ uint32_t*)(d.p + dOff), (__ubuf__ uint32_t*)(s0.p + s0Off), sh, reps, 1, 1, 8, 8);
#else
    RawVshl<uint32_t>(
        LocalTensor<uint32_t>((uint8_t*)(d.p + dOff)), LocalTensor<uint32_t>((uint8_t*)(s0.p + s0Off)), sh, reps,
        UnaryRepeatParams{1, 1, 8, 8});
#endif
}

static __aicore__ inline void SwShr32(SwBuf d, int32_t dOff, SwBuf s0, int32_t s0Off, uint32_t sh, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vshr((__ubuf__ uint32_t*)(d.p + dOff), (__ubuf__ uint32_t*)(s0.p + s0Off), sh, reps, 1, 1, 8, 8, false);
#else
    RawVshr<uint32_t>(
        LocalTensor<uint32_t>((uint8_t*)(d.p + dOff)), LocalTensor<uint32_t>((uint8_t*)(s0.p + s0Off)), sh, reps,
        UnaryRepeatParams{1, 1, 8, 8});
#endif
}

static __aicore__ inline void SwShl16(SwBuf d, int32_t dOff16, SwBuf s0, int32_t s0Off16, uint32_t sh, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vshl((__ubuf__ uint16_t*)d.p + dOff16, (__ubuf__ uint16_t*)s0.p + s0Off16, sh, reps, 1, 1, 8, 8);
#else
    RawVshl<uint16_t>(
        LocalTensor<uint16_t>((uint8_t*)((int16_t*)d.p + dOff16)),
        LocalTensor<uint16_t>((uint8_t*)((int16_t*)s0.p + s0Off16)), static_cast<uint16_t>(sh), reps,
        UnaryRepeatParams{1, 1, 8, 8});
#endif
}

static __aicore__ inline void SwShr16(SwBuf d, int32_t dOff16, SwBuf s0, int32_t s0Off16, uint32_t sh, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vshr((__ubuf__ uint16_t*)d.p + dOff16, (__ubuf__ uint16_t*)s0.p + s0Off16, sh, reps, 1, 1, 8, 8, false);
#else
    RawVshr<uint16_t>(
        LocalTensor<uint16_t>((uint8_t*)((int16_t*)d.p + dOff16)),
        LocalTensor<uint16_t>((uint8_t*)((int16_t*)s0.p + s0Off16)), static_cast<uint16_t>(sh), reps,
        UnaryRepeatParams{1, 1, 8, 8});
#endif
}

} // namespace DetailM32M64
} // namespace NsGf2Poly

#endif
