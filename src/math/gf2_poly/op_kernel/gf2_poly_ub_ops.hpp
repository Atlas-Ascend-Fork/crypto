/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_GF2_POLY_UB_OPS_HPP
#define CANN_CRYPTO_GF2_POLY_UB_OPS_HPP

#include "kernel_operator.h"

namespace NsGf2Poly {

using namespace AscendC;

struct UbPtr {
    __ubuf__ uint8_t* p;
    __aicore__ inline explicit UbPtr(__ubuf__ uint8_t* ptr = nullptr) : p(ptr) {}
    __aicore__ inline UbPtr B(int32_t byteOff) const { return UbPtr(p + byteOff); }
    __aicore__ inline UbPtr V(int32_t vecIdx) const { return UbPtr(p + (vecIdx << 8)); }
    __aicore__ inline UbPtr I16(int32_t elemOff) const { return UbPtr(p + (elemOff << 1)); }
    __aicore__ inline UbPtr I32(int32_t elemOff) const { return UbPtr(p + (elemOff << 2)); }
};

static __aicore__ inline void UbGmToUbAlign8(UbPtr dst, __gm__ uint8_t* src, uint32_t byteLen)
{
#if defined(__CCE_AICORE__)
    copy_gm_to_ubuf_align_b8((__ubuf__ void*)dst.p, (__gm__ void*)src, 0, 1, byteLen, 0, 0, 0, 0);
#else
    GlobalTensor<uint8_t> gm;
    gm.SetGlobalBuffer(src, byteLen);
    DataCopyPad(
        LocalTensor<uint8_t>(dst.p), gm, DataCopyExtParams{1, byteLen, 0, 0, 0},
        DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
#endif
}

static __aicore__ inline void UbToGmAlign8(__gm__ uint8_t* dst, UbPtr src, uint32_t byteLen)
{
#if defined(__CCE_AICORE__)
    copy_ubuf_to_gm_align_b8((__gm__ void*)dst, (__ubuf__ void*)src.p, 0, 1, byteLen, 0, 0, 0, 0);
#else
    GlobalTensor<uint8_t> gm;
    gm.SetGlobalBuffer(dst, byteLen);
    DataCopyPad(gm, LocalTensor<uint8_t>(src.p), DataCopyExtParams{1, byteLen, 0, 0, 0});
#endif
}

static __aicore__ inline void UbGmToUb32B(UbPtr dst, __gm__ uint8_t* src, uint32_t byteLen)
{
#if defined(__CCE_AICORE__)
    copy_gm_to_ubuf((__ubuf__ void*)dst.p, (__gm__ void*)src, 0, 1, static_cast<uint16_t>(byteLen >> 5), 0, 0);
#else
    GlobalTensor<uint8_t> gm;
    gm.SetGlobalBuffer(src, byteLen);
    DataCopy(LocalTensor<uint8_t>(dst.p), gm, byteLen);
#endif
}

static __aicore__ inline void UbToGm32B(__gm__ uint8_t* dst, UbPtr src, uint32_t byteLen)
{
#if defined(__CCE_AICORE__)
    copy_ubuf_to_gm((__gm__ void*)dst, (__ubuf__ void*)src.p, 0, 1, static_cast<uint16_t>(byteLen >> 5), 0, 0);
#else
    GlobalTensor<uint8_t> gm;
    gm.SetGlobalBuffer(dst, byteLen);
    DataCopy(gm, LocalTensor<uint8_t>(src.p), byteLen);
#endif
}

static __aicore__ inline void UbGmToUbFast(UbPtr dst, __gm__ uint8_t* src, uint32_t byteLen, bool aligned32)
{
    if (__builtin_expect(aligned32, 1)) {
        UbGmToUb32B(dst, src, byteLen);
    } else {
        UbGmToUbAlign8(dst, src, byteLen);
    }
}

static __aicore__ inline void UbToGmFast(__gm__ uint8_t* dst, UbPtr src, uint32_t byteLen, bool aligned32)
{
    if (__builtin_expect(aligned32 && ((byteLen & 31U) == 0U), 1)) {
        UbToGm32B(dst, src, byteLen);
    } else {
        UbToGmAlign8(dst, src, byteLen);
    }
}

static __aicore__ inline uint64_t UbLoadU64(UbPtr base, uint32_t idx64)
{
#if defined(__CCE_AICORE__)
    return reinterpret_cast<__ubuf__ volatile uint64_t*>(base.p)[idx64];
#else
    return LocalTensor<uint64_t>(base.p).GetValue(idx64);
#endif
}

static __aicore__ inline void UbStoreU64(UbPtr base, uint32_t idx64, uint64_t val)
{
#if defined(__CCE_AICORE__)
    reinterpret_cast<__ubuf__ volatile uint64_t*>(base.p)[idx64] = val;
#else
    LocalTensor<uint64_t>(base.p).SetValue(idx64, val);
#endif
}

static __aicore__ inline void UbStoreU32(UbPtr base, uint32_t idx32, uint32_t val)
{
#if defined(__CCE_AICORE__)
    reinterpret_cast<__ubuf__ volatile uint32_t*>(base.p)[idx32] = val;
#else
    LocalTensor<uint32_t>(base.p).SetValue(idx32, val);
#endif
}

static __aicore__ inline void UbStoreVaEntry(UbPtr vaTbl, int32_t pairBase64, int32_t lane16, uint64_t byteAddr)
{
#if defined(__CCE_AICORE__)
    reinterpret_cast<__ubuf__ volatile uint16_t*>(vaTbl.p)[pairBase64 * 4 + lane16] =
        static_cast<uint16_t>(byteAddr >> 5);
#else
    LocalTensor<uint64_t>(vaTbl.p).SetValue(pairBase64 + lane16, byteAddr);
#endif
}

static __aicore__ inline void UbLoadVa32FromUb(UbPtr tbl)
{
    __ubuf__ uint64_t* p = (__ubuf__ uint64_t*)tbl.p;
    vld_va_reg(VA0, p, L128);
    vld_va_reg(VA1, p, H128);
    vld_va_reg(VA2, p + 16, L128);
    vld_va_reg(VA3, p + 16, H128);
}

static __aicore__ inline void UbVor(UbPtr dst, UbPtr s0, UbPtr s1, uint8_t reps, const BinaryRepeatParams& rp)
{
#if defined(__CCE_AICORE__)
    vor((__ubuf__ int16_t*)dst.p, (__ubuf__ int16_t*)s0.p, (__ubuf__ int16_t*)s1.p, reps, rp.dstBlkStride,
        rp.src0BlkStride, rp.src1BlkStride, rp.dstRepStride, rp.src0RepStride, rp.src1RepStride);
#else
    Or<int16_t, false>(
        LocalTensor<int16_t>(dst.p), LocalTensor<int16_t>(s0.p), LocalTensor<int16_t>(s1.p), MASK_PLACEHOLDER, reps,
        rp);
#endif
}

static __aicore__ inline void UbVand(UbPtr dst, UbPtr s0, UbPtr s1, uint8_t reps, const BinaryRepeatParams& rp)
{
#if defined(__CCE_AICORE__)
    vand(
        (__ubuf__ int16_t*)dst.p, (__ubuf__ int16_t*)s0.p, (__ubuf__ int16_t*)s1.p, reps, rp.dstBlkStride,
        rp.src0BlkStride, rp.src1BlkStride, rp.dstRepStride, rp.src0RepStride, rp.src1RepStride);
#else
    And<int16_t, false>(
        LocalTensor<int16_t>(dst.p), LocalTensor<int16_t>(s0.p), LocalTensor<int16_t>(s1.p), MASK_PLACEHOLDER, reps,
        rp);
#endif
}

static __aicore__ inline void UbVsub16(UbPtr dst, UbPtr s0, UbPtr s1, uint8_t reps, const BinaryRepeatParams& rp)
{
#if defined(__CCE_AICORE__)
    vsub(
        (__ubuf__ int16_t*)dst.p, (__ubuf__ int16_t*)s0.p, (__ubuf__ int16_t*)s1.p, reps, rp.dstBlkStride,
        rp.src0BlkStride, rp.src1BlkStride, rp.dstRepStride, rp.src0RepStride, rp.src1RepStride);
#else
    Sub<int16_t, false>(
        LocalTensor<int16_t>(dst.p), LocalTensor<int16_t>(s0.p), LocalTensor<int16_t>(s1.p), MASK_PLACEHOLDER, reps,
        rp);
#endif
}

static __aicore__ inline void UbVsub32(UbPtr dst, UbPtr s0, UbPtr s1, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vsub((__ubuf__ int32_t*)dst.p, (__ubuf__ int32_t*)s0.p, (__ubuf__ int32_t*)s1.p, reps, 1, 1, 1, 8, 8, 8);
#else
    SetVectorMask<int32_t>(0ULL, FULL_MASK);
    Sub<int32_t, false>(
        LocalTensor<int32_t>(dst.p), LocalTensor<int32_t>(s0.p), LocalTensor<int32_t>(s1.p), MASK_PLACEHOLDER, reps,
        BinaryRepeatParams{1, 1, 1, 8, 8, 8});
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
#endif
}

static __aicore__ inline void UbVadd32(UbPtr dst, UbPtr s0, UbPtr s1, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vadd((__ubuf__ int32_t*)dst.p, (__ubuf__ int32_t*)s0.p, (__ubuf__ int32_t*)s1.p, reps, 1, 1, 1, 8, 8, 8);
#else
    SetVectorMask<int32_t>(0ULL, FULL_MASK);
    Add<int32_t, false>(
        LocalTensor<int32_t>(dst.p), LocalTensor<int32_t>(s0.p), LocalTensor<int32_t>(s1.p), MASK_PLACEHOLDER, reps,
        BinaryRepeatParams{1, 1, 1, 8, 8, 8});
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
#endif
}

static __aicore__ inline void UbVmul32(UbPtr dst, UbPtr s0, UbPtr s1, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vmul((__ubuf__ int32_t*)dst.p, (__ubuf__ int32_t*)s0.p, (__ubuf__ int32_t*)s1.p, reps, 1, 1, 1, 8, 8, 8);
#else
    SetVectorMask<int32_t>(0ULL, FULL_MASK);
    Mul<int32_t, false>(
        LocalTensor<int32_t>(dst.p), LocalTensor<int32_t>(s0.p), LocalTensor<int32_t>(s1.p), MASK_PLACEHOLDER, reps,
        BinaryRepeatParams{1, 1, 1, 8, 8, 8});
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
#endif
}

static __aicore__ inline void UbVaddsI32(UbPtr dst, UbPtr src, int32_t scalarValue, uint8_t repeatTime)
{
#if defined(__CCE_AICORE__)
    vadds((__ubuf__ int32_t*)dst.p, (__ubuf__ int32_t*)src.p, scalarValue, repeatTime, 1, 1, 8, 8);
#else
    SetVectorMask<int32_t>(0ULL, FULL_MASK);
    Adds<int32_t, false>(
        LocalTensor<int32_t>(dst.p), LocalTensor<int32_t>(src.p), scalarValue, MASK_PLACEHOLDER, repeatTime,
        UnaryRepeatParams{1, 1, 8, 8});
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
#endif
}

static __aicore__ inline void UbVshl16Strided(
    UbPtr dst, UbPtr src, uint32_t sh, uint8_t reps, uint16_t dBS, uint16_t sBS, uint8_t dRS, uint8_t sRS)
{
#if defined(__CCE_AICORE__)
    vshl((__ubuf__ uint16_t*)dst.p, (__ubuf__ uint16_t*)src.p, sh, reps, dBS, sBS, dRS, sRS);
#else
    ShiftLeft<uint16_t, false>(
        LocalTensor<uint16_t>(dst.p), LocalTensor<uint16_t>(src.p), sh, MASK_PLACEHOLDER, reps,
        UnaryRepeatParams{dBS, sBS, dRS, sRS});
#endif
}

static __aicore__ inline void UbVshl32(UbPtr dst, UbPtr src, uint32_t sh, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vshl((__ubuf__ uint32_t*)dst.p, (__ubuf__ uint32_t*)src.p, sh, reps, 1, 1, 8, 8);
#else
    SetVectorMask<int32_t>(0ULL, FULL_MASK);
    ShiftLeft<uint32_t, false>(
        LocalTensor<uint32_t>(dst.p), LocalTensor<uint32_t>(src.p), sh, MASK_PLACEHOLDER, reps,
        UnaryRepeatParams{1, 1, 8, 8});
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
#endif
}

static __aicore__ inline void UbVshr32(UbPtr dst, UbPtr src, uint32_t sh, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vshr((__ubuf__ uint32_t*)dst.p, (__ubuf__ uint32_t*)src.p, sh, reps, 1, 1, 8, 8, false);
#else
    SetVectorMask<int32_t>(0ULL, FULL_MASK);
    ShiftRight<uint32_t, false>(
        LocalTensor<uint32_t>(dst.p), LocalTensor<uint32_t>(src.p), sh, MASK_PLACEHOLDER, reps,
        UnaryRepeatParams{1, 1, 8, 8}, false);
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
#endif
}

static __aicore__ inline void UbVshr16(UbPtr dst, UbPtr src, uint32_t sh, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vshr((__ubuf__ uint16_t*)dst.p, (__ubuf__ uint16_t*)src.p, sh, reps, 1, 1, 8, 8, false);
#else
    ShiftRight<uint16_t, false>(
        LocalTensor<uint16_t>(dst.p), LocalTensor<uint16_t>(src.p), sh, MASK_PLACEHOLDER, reps,
        UnaryRepeatParams{1, 1, 8, 8}, false);
#endif
}

static __aicore__ inline void UbGatherU32(UbPtr dst, UbPtr src, UbPtr off, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    SetMaskNorm();
    SetVectorMask<uint32_t>(0ULL, FULL_MASK);
    const uint32_t baseAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(src.p));
    vgather((__ubuf__ uint32_t*)dst.p, (__ubuf__ uint32_t*)off.p, baseAddr, 8U, reps);
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
#else
    Gather<uint32_t>(
        LocalTensor<uint32_t>(dst.p), LocalTensor<uint32_t>(src.p), LocalTensor<uint32_t>(off.p), 0U, 64ULL, reps, 8U);
#endif
}

static __aicore__ inline void UbBrcb32(UbPtr dst, UbPtr src, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vbrcb((__ubuf__ uint32_t*)dst.p, (__ubuf__ uint32_t*)src.p, 1U, 8U, reps);
#else
    Brcb<uint32_t>(LocalTensor<uint32_t>(dst.p), LocalTensor<uint32_t>(src.p), reps, BrcbRepeatParams(1, 8));
#endif
}

static __aicore__ inline void UbDup32(UbPtr dst, int32_t val, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vector_dup((__ubuf__ int32_t*)dst.p, val, reps, 1, 1, 8, 8);
#else
    Duplicate<int32_t>(LocalTensor<int32_t>(dst.p), val, static_cast<int32_t>(reps) * 64);
#endif
}

static __aicore__ inline void UbGatherMask32(
    UbPtr dst, UbPtr src0, uint8_t patternMode, uint8_t repeatTimes, uint8_t src0BlockStride, uint16_t src0RepeatStride)
{
#if defined(__CCE_AICORE__)
    __ubuf__ uint32_t* pSrc = (__ubuf__ uint32_t*)src0.p;
    vreducev2((__ubuf__ uint32_t*)dst.p, pSrc, pSrc, repeatTimes, src0BlockStride, patternMode, src0RepeatStride, 0);
#else
    uint64_t rsvdCnt = 0;
    GatherMask<uint32_t>(
        LocalTensor<uint32_t>(dst.p), LocalTensor<uint32_t>(src0.p), patternMode, true, 64U,
        GatherMaskParams(src0BlockStride, repeatTimes, src0RepeatStride, 0), rsvdCnt);
#endif
}

static __aicore__ inline void UbGatherMask16(
    UbPtr dst, UbPtr src0, uint8_t patternMode, uint8_t repeatTimes, uint8_t src0BlockStride, uint16_t src0RepeatStride)
{
#if defined(__CCE_AICORE__)
    __ubuf__ uint16_t* pSrc = (__ubuf__ uint16_t*)src0.p;
    vreducev2((__ubuf__ uint16_t*)dst.p, pSrc, pSrc, repeatTimes, src0BlockStride, patternMode, src0RepeatStride, 0);
#else
    uint64_t rsvdCnt = 0;
    GatherMask<uint16_t>(
        LocalTensor<uint16_t>(dst.p), LocalTensor<uint16_t>(src0.p), patternMode, true, 128U,
        GatherMaskParams(src0BlockStride, repeatTimes, src0RepeatStride, 0), rsvdCnt);
#endif
}

template <int32_t NW>
static __aicore__ inline void StepPolyMod32(uint32_t (&cur)[NW], const uint32_t (&p32)[NW], int32_t steps)
{
    for (int32_t bit = 0; bit < steps; ++bit) {
        const uint32_t msb = cur[NW - 1] >> 31;
#pragma unroll 1
        for (int32_t w = NW - 1; w > 0; --w) {
            cur[w] = (cur[w] << 1) | (cur[w - 1] >> 31);
        }
        cur[0] <<= 1;
        if (msb != 0U) {
#pragma unroll 1
            for (int32_t w = 0; w < NW; ++w) {
                cur[w] ^= p32[w];
            }
        }
    }
}

} // namespace NsGf2Poly

#endif
