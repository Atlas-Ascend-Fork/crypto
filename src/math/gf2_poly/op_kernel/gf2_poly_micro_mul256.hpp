/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_GF2_POLY_MICRO_MUL256_HPP
#define CANN_CRYPTO_GF2_POLY_MICRO_MUL256_HPP

#include "gf2_poly_micro_ops.hpp"

namespace NsGf2Poly {

// Small-batch GF(2)[x] m=256 carry-less polynomial multiplication using 3-SubBank SoA Karatsuba + 3-way Clmul16.
class Gf2PolyM256TinyMul {
public:
    __aicore__ inline Gf2PolyM256TinyMul() {}

    __aicore__ inline void Init(GM_ADDR a, GM_ADDR b, GM_ADDR y, const Gf2PolyTilingData* td)
    {
        const int64_t blk = GetBlockIdx();
        const int64_t startRow = blk * td->coreAlign;
        const int64_t rem = td->totalRows - startRow;
        const int64_t coreRows = (blk < td->usedCores && rem > 0) ? ((rem < td->coreAlign) ? rem : td->coreAlign) : 0;
        if (coreRows <= 0) {
            return;
        }
        const uint32_t curRows = static_cast<uint32_t>(coreRows);

        MicroUbArena<> arena;
        const MicroPtr u0 = arena.AllocBase();
        const MicroPtr aBase = u0.B(16 * 256);
        const MicroPtr bBase = u0.B(17 * 256);
        const MicroPtr yBase = u0.B(18 * 256);
        __gm__ uint8_t* const aGm = (__gm__ uint8_t*)a + startRow * 32;
        __gm__ uint8_t* const bGm = (__gm__ uint8_t*)b + startRow * 32;
        __gm__ uint8_t* const yGm = (__gm__ uint8_t*)y + startRow * 64;
        const bool aligned32 =
            ((reinterpret_cast<uint64_t>(aGm) | reinterpret_cast<uint64_t>(bGm) | reinterpret_cast<uint64_t>(yGm)) &
             31ULL) == 0ULL;

        UbGmToUbFast(aBase, aGm, curRows * 32U, aligned32);
        UbGmToUbFast(bBase, bGm, curRows * 32U, aligned32);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        InitMasksAndZeroPad256(u0);
        SetZeroExtDeinterleaveVa256(u0.B(408 * 256), u0.B(41 * 256), aBase, u0.B(162 * 256));
        PipeBarrier<PIPE_V>();
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        RunChunk8SoA(u0, bBase, yBase);

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        if (__builtin_expect(aligned32, 1)) {
            UbToGm32B(yGm, yBase, curRows * 64U);
        } else {
            UbToGmAlign8(yGm, yBase, curRows * 64U);
        }
    }

    __aicore__ inline void Process() {}

private:
    static __aicore__ __attribute__((always_inline)) inline void InitMasksAndZeroPad256(MicroPtr u0)
    {
        SetMaskNorm();
        SetVectorMask<int32_t>(0ULL, FULL_MASK);
        UbDup32(u0.B(0 * 256), static_cast<int32_t>(0x00009249U), 2U);
        UbDup32(u0.B(2 * 256), static_cast<int32_t>(0x00002492U), 2U);
        UbDup32(u0.B(4 * 256), static_cast<int32_t>(0x00004924U), 2U);
        UbDup32(u0.B(6 * 256), static_cast<int32_t>(0x49249249U), 2U);
        UbDup32(u0.B(8 * 256), static_cast<int32_t>(0x12492492U), 2U);
        UbDup32(u0.B(10 * 256), static_cast<int32_t>(0x24924924U), 2U);
        UbDup32(u0.B(460 * 256), static_cast<int32_t>(0x49249249U), 2U);
        UbDup32(u0.B(462 * 256), static_cast<int32_t>(0x12492492U), 2U);
        UbDup32(u0.B(464 * 256), static_cast<int32_t>(0x24924924U), 2U);
        UbDup32(u0.B(162 * 256), 0, 6U);
        UbDup32(u0.B(451 * 256), 0, 8U);
        SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
    }

    static __aicore__ __attribute__((always_inline)) inline void SetZeroExtDeinterleaveVa256(
        MicroPtr loDst, MicroPtr hiDst, MicroPtr srcAos, MicroPtr zeroVec)
    {
        const uint64_t srcAddr = reinterpret_cast<uint64_t>(srcAos.p);
        const uint64_t zAddr = reinterpret_cast<uint64_t>(zeroVec.p);
        const uint64_t loAddr = reinterpret_cast<uint64_t>(loDst.p);
        const uint64_t hiAddr = reinterpret_cast<uint64_t>(hiDst.p);
        uint64_t va0[8];
        uint64_t va1[8];
        uint64_t va2[8];
        uint64_t va3[8];
#pragma unroll
        for (int32_t w = 0; w < 4; ++w) {
            va0[2 * w] = loAddr + static_cast<uint64_t>(w) * 32ULL;
            va0[2 * w + 1] = hiAddr + static_cast<uint64_t>(w) * 32ULL;
            va1[2 * w] = loAddr + static_cast<uint64_t>(4 + w) * 32ULL;
            va1[2 * w + 1] = hiAddr + static_cast<uint64_t>(4 + w) * 32ULL;
            va2[2 * w] = srcAddr + static_cast<uint64_t>(w) * 32ULL;
            va2[2 * w + 1] = zAddr;
            va3[2 * w] = srcAddr + static_cast<uint64_t>(4 + w) * 32ULL;
            va3[2 * w + 1] = zAddr;
        }
        set_va_reg_sb(VA0, va0);
        set_va_reg_sb(VA1, va1);
        set_va_reg_sb(VA2, va2);
        set_va_reg_sb(VA3, va3);
    }

    static __aicore__ __attribute__((always_inline)) inline void SetOutInterleaveVa256(MicroPtr yOut, MicroPtr ySoA)
    {
        const uint64_t yOutAddr = reinterpret_cast<uint64_t>(yOut.p);
        const uint64_t ySoAAddr = reinterpret_cast<uint64_t>(ySoA.p);
        uint64_t va0[8];
        uint64_t va1[8];
        uint64_t va2[8];
        uint64_t va3[8];
#pragma unroll
        for (int32_t r = 0; r < 4; ++r) {
            va0[2 * r] = yOutAddr + static_cast<uint64_t>(r) * 64ULL;
            va0[2 * r + 1] = yOutAddr + static_cast<uint64_t>(r) * 64ULL + 32ULL;
            va1[2 * r] = yOutAddr + static_cast<uint64_t>(4 + r) * 64ULL;
            va1[2 * r + 1] = yOutAddr + static_cast<uint64_t>(4 + r) * 64ULL + 32ULL;
        }
#pragma unroll
        for (int32_t w = 0; w < 8; ++w) {
            va2[w] = ySoAAddr + static_cast<uint64_t>(w) * 32ULL;
            va3[w] = ySoAAddr + static_cast<uint64_t>(8 + w) * 32ULL;
        }
        set_va_reg_sb(VA0, va0);
        set_va_reg_sb(VA1, va1);
        set_va_reg_sb(VA2, va2);
        set_va_reg_sb(VA3, va3);
    }

    static __aicore__ __attribute__((always_inline)) inline void DeinterleaveAndMaskLoHi(MicroPtr u0, MicroPtr bBase)
    {
        const BinaryRepeatParams binCont{1, 1, 1, 8, 8, 8};
        const MicroPtr m9249 = u0.B(0 * 256);
        const MicroPtr m2492 = u0.B(2 * 256);
        const MicroPtr m4924 = u0.B(4 * 256);
        const MicroPtr aLo = u0.B(408 * 256);
        const MicroPtr bLo = u0.B(409 * 256);
        const MicroPtr aHi = u0.B(41 * 256);
        const MicroPtr bHi = u0.B(40 * 256);

        scatter_vnchwconv_b16(VA0, VA2, 1U, 0U, 0U);
        SetZeroExtDeinterleaveVa256(bLo, bHi, bBase, u0.B(162 * 256));
        scatter_vnchwconv_b16(VA0, VA2, 1U, 0U, 0U);
        PipeBarrier<PIPE_V>();

        UbVand(u0.B(666 * 256), aLo, m9249.B(256), 1U, binCont);
        UbVand(u0.B(668 * 256), aLo, m2492.B(256), 1U, binCont);
        UbVand(u0.B(670 * 256), aLo, m4924.B(256), 1U, binCont);
        UbVand(u0.B(667 * 256), bLo, m9249, 1U, binCont);
        UbVand(u0.B(669 * 256), bLo, m2492, 1U, binCont);
        UbVand(u0.B(671 * 256), bLo, m4924, 1U, binCont);
        UbVand(u0.B(676 * 256), aHi, m9249, 1U, binCont);
        UbVand(u0.B(678 * 256), aHi, m2492, 1U, binCont);
        UbVand(u0.B(680 * 256), aHi, m4924, 1U, binCont);
        UbVand(u0.B(677 * 256), bHi, m9249.B(256), 1U, binCont);
        UbVand(u0.B(679 * 256), bHi, m2492.B(256), 1U, binCont);
        UbVand(u0.B(681 * 256), bHi, m4924.B(256), 1U, binCont);
        UbVor(u0.B(672 * 256), aLo, aHi, 1U, binCont);
        UbVand(u0.B(673 * 256), aLo, aHi, 1U, binCont);
        UbVor(u0.B(674 * 256), bLo, bHi, 1U, binCont);
        UbVand(u0.B(675 * 256), bLo, bHi, 1U, binCont);
        PipeBarrier<PIPE_V>();
    }

    static __aicore__ __attribute__((always_inline)) inline void ExpandLoHiSlices256(MicroPtr u0)
    {
        const BinaryRepeatParams binCont{1, 1, 1, 8, 8, 8};
        const MicroPtr A0 = u0.B(64 * 256);
        const MicroPtr A1 = u0.B(88 * 256);
        const MicroPtr A2 = u0.B(112 * 256);
        const MicroPtr B0 = u0.B(257 * 256);
        const MicroPtr B1 = u0.B(281 * 256);
        const MicroPtr B2 = u0.B(305 * 256);

        UbVsub16(u0.B(410 * 256), u0.B(672 * 256), u0.B(673 * 256), 1U, binCont);
        UbVsub16(u0.B(411 * 256), u0.B(674 * 256), u0.B(675 * 256), 1U, binCont);
        UbVshl16Strided(A0, u0.B(666 * 256), 0U, 8U, 1U, 1U, 8U, 0U);
        UbVshl16Strided(A1, u0.B(668 * 256), 0U, 8U, 1U, 1U, 8U, 0U);
        UbVshl16Strided(A2, u0.B(670 * 256), 0U, 8U, 1U, 1U, 8U, 0U);
        UbVshl16Strided(B0, u0.B(667 * 256), 0U, 8U, 1U, 0U, 8U, 1U);
        UbVshl16Strided(B1, u0.B(669 * 256), 0U, 8U, 1U, 0U, 8U, 1U);
        UbVshl16Strided(B2, u0.B(671 * 256), 0U, 8U, 1U, 0U, 8U, 1U);
        UbVshl16Strided(A0.B(8 * 256), u0.B(676 * 256), 0U, 8U, 1U, 1U, 8U, 0U);
        UbVshl16Strided(A1.B(8 * 256), u0.B(678 * 256), 0U, 8U, 1U, 1U, 8U, 0U);
        UbVshl16Strided(A2.B(8 * 256), u0.B(680 * 256), 0U, 8U, 1U, 1U, 8U, 0U);
        UbVshl16Strided(B0.B(8 * 256), u0.B(677 * 256), 0U, 8U, 1U, 0U, 8U, 1U);
        UbVshl16Strided(B1.B(8 * 256), u0.B(679 * 256), 0U, 8U, 1U, 0U, 8U, 1U);
        UbVshl16Strided(B2.B(8 * 256), u0.B(681 * 256), 0U, 8U, 1U, 0U, 8U, 1U);
        PipeBarrier<PIPE_V>();
    }

    static __aicore__ __attribute__((always_inline)) inline void MaskAndExpandMidSlices256(MicroPtr u0)
    {
        const BinaryRepeatParams binCont{1, 1, 1, 8, 8, 8};
        const MicroPtr aMid = u0.B(410 * 256);
        const MicroPtr bMid = u0.B(411 * 256);

        UbVand(u0.B(682 * 256), aMid, u0.B(1 * 256), 1U, binCont);
        UbVand(u0.B(684 * 256), aMid, u0.B(3 * 256), 1U, binCont);
        UbVand(u0.B(686 * 256), aMid, u0.B(5 * 256), 1U, binCont);
        UbVand(u0.B(683 * 256), bMid, u0.B(0 * 256), 1U, binCont);
        UbVand(u0.B(685 * 256), bMid, u0.B(2 * 256), 1U, binCont);
        UbVand(u0.B(687 * 256), bMid, u0.B(4 * 256), 1U, binCont);
        PipeBarrier<PIPE_V>();

        UbVshl16Strided(u0.B((64 + 16) * 256), u0.B(682 * 256), 0U, 8U, 1U, 1U, 8U, 0U);
        UbVshl16Strided(u0.B((88 + 16) * 256), u0.B(684 * 256), 0U, 8U, 1U, 1U, 8U, 0U);
        UbVshl16Strided(u0.B((112 + 16) * 256), u0.B(686 * 256), 0U, 8U, 1U, 1U, 8U, 0U);
        UbVshl16Strided(u0.B((257 + 16) * 256), u0.B(683 * 256), 0U, 8U, 1U, 0U, 8U, 1U);
        UbVshl16Strided(u0.B((281 + 16) * 256), u0.B(685 * 256), 0U, 8U, 1U, 0U, 8U, 1U);
        UbVshl16Strided(u0.B((305 + 16) * 256), u0.B(687 * 256), 0U, 8U, 1U, 0U, 8U, 1U);
        PipeBarrier<PIPE_V>();
    }

    static __aicore__ __attribute__((always_inline)) inline void MulAndMaskClmul256(MicroPtr u0, MicroPtr yOut)
    {
        const MicroPtr A0 = u0.B(64 * 256);
        const MicroPtr A1 = u0.B(88 * 256);
        const MicroPtr A2 = u0.B(112 * 256);
        const MicroPtr B0 = u0.B(257 * 256);
        const MicroPtr B1 = u0.B(281 * 256);
        const MicroPtr B2 = u0.B(305 * 256);
        const MicroPtr C0 = u0.B(512 * 256);
        const MicroPtr C1 = u0.B(536 * 256);
        const MicroPtr C3 = u0.B(586 * 256);
        const MicroPtr C4 = u0.B(610 * 256);
        const MicroPtr C6 = u0.B(660 * 256);
        const MicroPtr C7 = u0.B(684 * 256);

        UbVmul32(C0, A0, B0, 24U);
        UbVmul32(C1, A1, B2, 24U);
        UbVmul32(u0.B(561 * 256), A2, B1, 24U);
        UbVmul32(C3, A0, B1, 24U);
        UbVmul32(C4, A2, B2, 24U);
        UbVmul32(u0.B(635 * 256), A1, B0, 24U);
        UbVmul32(C6, A0, B2, 24U);
        UbVmul32(C7, A2, B0, 24U);
        UbVmul32(u0.B(709 * 256), A1, B1, 24U);
        SetOutInterleaveVa256(yOut, A0);
        PipeBarrier<PIPE_V>();

        MPAndRp16<false>(B0, C0, u0.B(6 * 256));
        MPAndRp16<false>(B1, C3, u0.B(8 * 256));
        MPAndRp16<false>(B2, C6, u0.B(10 * 256));
        MPAndRp16<false>(A0, C1, u0.B(460 * 256));
        MPAndRp16<false>(A1, C4, u0.B(462 * 256));
        MPAndRp16<false>(A2, C7, u0.B(464 * 256));
        PipeBarrier<PIPE_V>();

        UbVadd32(C0, A0, B0, 24U);
        UbVadd32(C3, A1, B1, 24U);
        UbVadd32(C6, A2, B2, 24U);
        PipeBarrier<PIPE_V>();
    }

    static __aicore__ __attribute__((always_inline)) inline void FinishClmul16Triples256(MicroPtr u0)
    {
        const BinaryRepeatParams binCont{1, 1, 1, 8, 8, 8};
        const MicroPtr B0 = u0.B(257 * 256);
        const MicroPtr B1 = u0.B(281 * 256);
        const MicroPtr B2 = u0.B(305 * 256);
        const MicroPtr C0 = u0.B(512 * 256);
        const MicroPtr C1O = u0.B(537 * 256);
        const MicroPtr C3 = u0.B(586 * 256);

        UbVadd32(B0, C0, u0.B(561 * 256), 24U);
        UbVadd32(B1, C3, u0.B(635 * 256), 24U);
        UbVadd32(B2, u0.B(660 * 256), u0.B(709 * 256), 24U);
        PipeBarrier<PIPE_V>();

        MPAndRp16<true>(C0, B0, u0.B(6 * 256));
        MPAndRp16<true>(C1O, B1, u0.B(8 * 256));
        MPAndRp16<true>(C3, B2, u0.B(10 * 256));
        PipeBarrier<PIPE_V>();

        UbVor(B0, C0, C1O, 24U, binCont);
        PipeBarrier<PIPE_V>();

        UbVor(u0.B(64 * 256), B0, C3, 8U, binCont);
        UbVor(u0.B(89 * 256), B0.B(8 * 256), C3.B(8 * 256), 8U, binCont);
        UbVor(u0.B(112 * 256), B0.B(16 * 256), C3.B(16 * 256), 8U, binCont);
        PipeBarrier<PIPE_V>();
    }

    static __aicore__ __attribute__((always_inline)) inline void KaratsubaCombineProducts256(MicroPtr u0)
    {
        const BinaryRepeatParams binCont{1, 1, 1, 8, 8, 8};
        const MicroPtr A0 = u0.B(64 * 256);
        const MicroPtr A1 = u0.B(88 * 256);
        const MicroPtr A1O = u0.B(89 * 256);
        const MicroPtr A2 = u0.B(112 * 256);
        const MicroPtr B0 = u0.B(257 * 256);
        const MicroPtr B1E = u0.B(280 * 256);
        const MicroPtr B2 = u0.B(305 * 256);
        const MicroPtr B3E = u0.B(328 * 256);
        const MicroPtr B3 = u0.B(329 * 256);
        const MicroPtr C0 = u0.B(512 * 256);
        const MicroPtr C0O = u0.B(513 * 256);
        const MicroPtr C1O = u0.B(537 * 256);
        const MicroPtr C3 = u0.B(586 * 256);
        const MicroPtr C4O = u0.B(611 * 256);
        const MicroPtr C6 = u0.B(660 * 256);
        const MicroPtr C7O = u0.B(685 * 256);

        UbVor(C0, A0, A1O, 8U, binCont);
        UbVand(C1O, A0, A1O, 8U, binCont);
        UbVshl32(B0, A2, 16U, 8U);
        UbVshr32(B1E, A2, 16U, 8U);
        PipeBarrier<PIPE_V>();

        UbVsub16(B3, C0, C1O, 8U, binCont);
        UbVor(C3, A0, B0, 8U, binCont);
        UbVand(C4O, A0, B0, 8U, binCont);
        UbVor(C6, A1O, B1E, 8U, binCont);
        UbVand(C7O, A1O, B1E, 8U, binCont);
        PipeBarrier<PIPE_V>();

        UbVsub16(A0, C3, C4O, 8U, binCont);
        UbVsub16(A1, C6, C7O, 8U, binCont);
        UbVshl32(C0O, B3, 16U, 8U);
        UbVshr32(C1O, B3, 16U, 8U);
        PipeBarrier<PIPE_V>();

        UbVor(B0, A0, C0O, 8U, binCont);
        UbVand(B1E, A0, C0O, 8U, binCont);
        UbVor(B2, A1, C1O, 8U, binCont);
        UbVand(B3E, A1, C1O, 8U, binCont);
        PipeBarrier<PIPE_V>();
    }

    static __aicore__ __attribute__((always_inline)) inline void ScatterKaratsubaOverlap256(MicroPtr u0)
    {
        const BinaryRepeatParams binCont{1, 1, 1, 8, 8, 8};
        const MicroPtr zLo = u0.B(513 * 256);
        const MicroPtr zHi = u0.B(89 * 256);
        const MicroPtr B0 = u0.B(257 * 256);
        const MicroPtr B1E = u0.B(280 * 256);
        const MicroPtr B2 = u0.B(305 * 256);
        const MicroPtr B3E = u0.B(328 * 256);
        const MicroPtr TLo = u0.B(160 * 256);
        const MicroPtr THi = u0.B(451 * 256);

        UbVsub16(zLo.B(256), B0.B(256), B1E.B(256), 7U, binCont);
        UbVsub16(TLo, B0, B1E, 1U, binCont);
        UbVsub16(zHi, B2, B3E, 7U, binCont);
        UbVsub16(TLo.B(256), B2.B(7 * 256), B3E.B(7 * 256), 1U, binCont);
        PipeBarrier<PIPE_V>();

        UbVor(B0, zLo.B(256), zHi, 7U, binCont);
        UbVand(B1E, zLo.B(256), zHi, 7U, binCont);
        PipeBarrier<PIPE_V>();

        UbVsub16(TLo.B(2 * 256 + 1 * 32), B0, B1E, 3U, BinaryRepeatParams{1, 1, 1, 17, 8, 8});
        UbVsub16(THi.B(4 * 32), B0.B(3 * 256), B1E.B(3 * 256), 4U, BinaryRepeatParams{1, 1, 1, 17, 8, 8});
        PipeBarrier<PIPE_V>();
    }

    static __aicore__ __attribute__((always_inline)) inline void FoldXorTreeAndInterleave256(MicroPtr u0)
    {
        const BinaryRepeatParams binCont{1, 1, 1, 8, 8, 8};
        const MicroPtr A0 = u0.B(64 * 256);
        const MicroPtr B0 = u0.B(257 * 256);
        const MicroPtr C0 = u0.B(512 * 256);
        const MicroPtr C1O = u0.B(537 * 256);

        UbVor(C0, u0.B(160 * 256), u0.B(451 * 256), 8U, binCont);
        UbVand(C1O, u0.B(160 * 256), u0.B(451 * 256), 8U, binCont);
        PipeBarrier<PIPE_V>();

        UbVsub16(A0, C0, C1O, 4U, binCont);
        UbVsub16(B0, C0.B(4 * 256), C1O.B(4 * 256), 4U, binCont);
        PipeBarrier<PIPE_V>();

        UbVor(C0, A0, B0, 4U, binCont);
        UbVand(C1O, A0, B0, 4U, binCont);
        PipeBarrier<PIPE_V>();

        UbVsub16(A0, C0, C1O, 2U, binCont);
        UbVsub16(B0, C0.B(2 * 256), C1O.B(2 * 256), 2U, binCont);
        PipeBarrier<PIPE_V>();

        UbVor(C0, A0, B0, 2U, binCont);
        UbVand(C1O, A0, B0, 2U, binCont);
        PipeBarrier<PIPE_V>();

        UbVsub16(A0, C0, C1O, 2U, binCont);
        PipeBarrier<PIPE_V>();

        scatter_vnchwconv_b32(VA0, VA2, 1U, 0U, 0U);
        PipeBarrier<PIPE_V>();
    }

    static __aicore__ __attribute__((always_inline)) inline void RunChunk8SoA(
        MicroPtr u0, MicroPtr bBase, MicroPtr yOut)
    {
        DeinterleaveAndMaskLoHi(u0, bBase);
        ExpandLoHiSlices256(u0);
        MaskAndExpandMidSlices256(u0);
        MulAndMaskClmul256(u0, yOut);
        FinishClmul16Triples256(u0);
        KaratsubaCombineProducts256(u0);
        ScatterKaratsubaOverlap256(u0);
        FoldXorTreeAndInterleave256(u0);
    }
};

} // namespace NsGf2Poly

#endif
