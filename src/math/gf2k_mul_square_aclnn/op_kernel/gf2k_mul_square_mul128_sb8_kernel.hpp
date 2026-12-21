/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GF2K_MUL_SQUARE_MUL128_SB8_KERNEL_HPP
#define GF2K_MUL_SQUARE_MUL128_SB8_KERNEL_HPP

#include "gf2k_mul_square_mul128_sb8_xform.hpp"

namespace Gf2kKernel {

#if !defined(__DAV_C220_CUBE__)

__aicore__ inline __attribute__((always_inline)) void SbAnd(uint32_t dst, uint32_t a, uint32_t b)
{
    AndVecU16(dst, a, b, 9U);
}

__aicore__ inline __attribute__((always_inline)) void SbOa(uint32_t tO, uint32_t tN, uint32_t s0, uint32_t s1)
{
    OaVec(tO, tN, s0, s1, 9U);
}

__aicore__ inline __attribute__((always_inline)) void SbSub(uint32_t dst, uint32_t tO, uint32_t tN)
{
    SubVec(dst, tO, tN, 9U);
}

__aicore__ inline __attribute__((always_inline)) void Sb8Waves1To2()
{
    SbAnd(102400U, 5120U, 139008U);
    SbAnd(77056U, 12800U, 131328U);
    SbAnd(79360U, 5120U, 141568U);
    SbAnd(111616U, 7680U, 139008U);
    SbAnd(100096U, 12800U, 133888U);
    SbAnd(118528U, 2560U, 144128U);
    SbAnd(107008U, 5120U, 144128U);
    SbAnd(116224U, 10240U, 139008U);
    SbAnd(81664U, 12800U, 136448U);
    SbAnd(113920U, 7680U, 141568U);
    SbAnd(83968U, 5120U, 146688U);
    SbAnd(70144U, 12800U, 139008U);
    SbAnd(104704U, 10240U, 141568U);
    SbAnd(109312U, 7680U, 144128U);
    SbAnd(93184U, 5120U, 149248U);
    SbAnd(86272U, 15360U, 139008U);
    SbAnd(74752U, 0U, 139008U);
    SbAnd(72448U, 5120U, 133888U);
    SbAnd(88576U, 2560U, 139008U);
    SbAnd(95488U, 5120U, 136448U);
    SbAnd(65536U, 5120U, 131328U);
    SbAnd(97792U, 2560U, 146688U);
    SbAnd(90880U, 17920U, 139008U);
    SbAnd(67840U, 15360U, 141568U);
    PipeBarrier<PIPE_V>();

    SbOa(20480U, 22784U, 102400U, 77056U);
    SbOa(25088U, 27392U, 79360U, 100096U);
    SbOa(29696U, 32000U, 111616U, 118528U);
    SbOa(34304U, 153856U, 97792U, 81664U);
    SbOa(151552U, 158464U, 107008U, 113920U);
    SbOa(156160U, 163072U, 70144U, 104704U);
    SbOa(160768U, 5376U, 83968U, 109312U);
    SbOa(165376U, 139008U, 93184U, 86272U);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void Sb8Waves3To4()
{
    SbSub(107008U, 20480U, 22784U);
    SbSub(79360U, 25088U, 27392U);
    SbSub(109312U, 29696U, 32000U);
    SbSub(111616U, 34304U, 153856U);
    SbSub(81664U, 151552U, 158464U);
    SbSub(83968U, 156160U, 163072U);
    SbSub(113920U, 160768U, 5376U);
    SbSub(102400U, 165376U, 139008U);
    SbAnd(77056U, 2560U, 141568U);
    SbAnd(104704U, 0U, 149248U);
    SbAnd(86272U, 12800U, 141568U);
    SbAnd(70144U, 17920U, 141568U);
    SbAnd(118528U, 12800U, 146688U);
    SbAnd(93184U, 12800U, 144128U);
    SbAnd(97792U, 0U, 141568U);
    SbAnd(100096U, 12800U, 149248U);
    PipeBarrier<PIPE_V>();

    SbOa(20480U, 22784U, 97792U, 95488U);
    SbOa(25088U, 27392U, 107008U, 77056U);
    SbOa(29696U, 32000U, 79360U, 109312U);
    SbOa(34304U, 153856U, 111616U, 81664U);
    SbOa(151552U, 158464U, 116224U, 104704U);
    SbOa(156160U, 163072U, 83968U, 113920U);
    SbOa(160768U, 5376U, 102400U, 86272U);
    SbOa(165376U, 13056U, 93184U, 67840U);
    SbOa(141312U, 139008U, 70144U, 118528U);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void Sb8Waves5To6()
{
    SbSub(109312U, 20480U, 22784U);
    SbSub(107008U, 25088U, 27392U);
    SbSub(79360U, 29696U, 32000U);
    SbSub(111616U, 34304U, 153856U);
    SbSub(81664U, 151552U, 158464U);
    SbSub(83968U, 156160U, 163072U);
    SbSub(116224U, 160768U, 5376U);
    SbSub(102400U, 165376U, 13056U);
    SbSub(93184U, 141312U, 139008U);
    SbAnd(77056U, 0U, 144128U);
    SbAnd(118528U, 0U, 146688U);
    SbAnd(104704U, 2560U, 149248U);
    SbAnd(86272U, 10240U, 144128U);
    SbAnd(113920U, 15360U, 144128U);
    SbAnd(70144U, 17920U, 144128U);
    SbAnd(97792U, 2560U, 136448U);
    SbAnd(67840U, 2560U, 131328U);
    SbAnd(95488U, 2560U, 133888U);
    PipeBarrier<PIPE_V>();

    SbOa(20480U, 22784U, 97792U, 72448U);
    SbOa(25088U, 27392U, 88576U, 109312U);
    SbOa(29696U, 32000U, 107008U, 77056U);
    SbOa(34304U, 153856U, 79360U, 118528U);
    SbOa(151552U, 158464U, 111616U, 81664U);
    SbOa(156160U, 163072U, 83968U, 104704U);
    SbOa(160768U, 2816U, 116224U, 86272U);
    SbOa(165376U, 5376U, 102400U, 90880U);
    SbOa(138752U, 13056U, 93184U, 113920U);
    SbOa(143872U, 141568U, 70144U, 100096U);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void Sb8Waves7To8()
{
    SbSub(72448U, 20480U, 22784U);
    SbSub(116224U, 25088U, 27392U);
    SbSub(102400U, 29696U, 32000U);
    SbSub(79360U, 34304U, 153856U);
    SbSub(107008U, 151552U, 158464U);
    SbSub(83968U, 156160U, 163072U);
    SbSub(111616U, 160768U, 2816U);
    SbSub(88576U, 165376U, 5376U);
    SbSub(93184U, 143872U, 141568U);
    SbSub(97792U, 138752U, 13056U);
    SbAnd(113920U, 7680U, 133888U);
    SbAnd(77056U, 10240U, 133888U);
    SbAnd(118528U, 15360U, 131328U);
    SbAnd(81664U, 15360U, 133888U);
    SbAnd(104704U, 15360U, 136448U);
    SbAnd(86272U, 7680U, 146688U);
    SbAnd(100096U, 10240U, 146688U);
    SbAnd(109312U, 15360U, 146688U);
    SbAnd(70144U, 17920U, 146688U);
    SbAnd(90880U, 15360U, 149248U);
    PipeBarrier<PIPE_V>();

    SbOa(20480U, 22784U, 65536U, 95488U);
    SbOa(25088U, 27392U, 74752U, 72448U);
    SbOa(29696U, 32000U, 116224U, 113920U);
    SbOa(34304U, 153856U, 102400U, 77056U);
    SbOa(151552U, 158464U, 79360U, 118528U);
    SbOa(156160U, 163072U, 107008U, 81664U);
    SbOa(160768U, 2816U, 83968U, 104704U);
    SbOa(165376U, 5376U, 111616U, 86272U);
    SbOa(15360U, 13056U, 88576U, 100096U);
    SbOa(141312U, 139008U, 93184U, 109312U);
    SbOa(146432U, 144128U, 70144U, 90880U);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void Sb8Waves9To10()
{
    SbSub(93184U, 141312U, 139008U);
    SbSub(95488U, 146432U, 144128U);
    SbSub(70144U, 20480U, 22784U);
    SbSub(107008U, 25088U, 27392U);
    SbSub(74752U, 29696U, 32000U);
    SbSub(116224U, 34304U, 153856U);
    SbSub(79360U, 151552U, 158464U);
    SbSub(102400U, 156160U, 163072U);
    SbSub(83968U, 160768U, 2816U);
    SbSub(111616U, 165376U, 5376U);
    SbSub(88576U, 15360U, 13056U);
    SbAnd(118528U, 0U, 136448U);
    SbAnd(72448U, 7680U, 131328U);
    SbAnd(109312U, 10240U, 131328U);
    SbAnd(77056U, 7680U, 136448U);
    SbAnd(113920U, 10240U, 136448U);
    SbAnd(81664U, 17920U, 131328U);
    SbAnd(104704U, 17920U, 133888U);
    SbAnd(86272U, 17920U, 136448U);
    SbAnd(100096U, 7680U, 149248U);
    SbAnd(65536U, 0U, 133888U);
    SbAnd(90880U, 10240U, 149248U);
    PipeBarrier<PIPE_V>();

    SbOa(20480U, 22784U, 65536U, 67840U);
    SbOa(25088U, 27392U, 70144U, 118528U);
    SbOa(29696U, 32000U, 107008U, 72448U);
    SbOa(34304U, 153856U, 74752U, 109312U);
    SbOa(151552U, 158464U, 116224U, 77056U);
    SbOa(156160U, 163072U, 79360U, 113920U);
    SbOa(160768U, 2816U, 102400U, 81664U);
    SbOa(165376U, 5376U, 83968U, 104704U);
    SbOa(10240U, 7936U, 111616U, 86272U);
    SbOa(15360U, 13056U, 88576U, 100096U);
    SbOa(136192U, 133888U, 97792U, 90880U);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void Sb8Wave11()
{
    SubVec(67840U, 20480U, 22784U, 6U);
    SubVec(102400U, 22016U, 24320U, 3U);
    SubVec(70144U, 25088U, 27392U, 6U);
    SubVec(104704U, 26624U, 28928U, 3U);
    SubVec(72448U, 29696U, 32000U, 6U);
    SubVec(107008U, 31232U, 33536U, 3U);
    SubVec(74752U, 34304U, 153856U, 6U);
    SubVec(109312U, 35840U, 155392U, 3U);
    SubVec(77056U, 151552U, 158464U, 6U);
    SubVec(111616U, 153088U, 160000U, 3U);
    SubVec(79360U, 156160U, 163072U, 6U);
    SubVec(113920U, 157696U, 164608U, 3U);
    SubVec(81664U, 160768U, 2816U, 6U);
    SubVec(116224U, 162304U, 4352U, 3U);
    SbSub(83968U, 165376U, 5376U);
    SbSub(86272U, 10240U, 7936U);
    SbSub(88576U, 15360U, 13056U);
    SbSub(90880U, 136192U, 133888U);
    AndVecU16(65536U, 0U, 131328U, 6U);
    AndVecU16(100096U, 1536U, 132864U, 3U);
    SbAnd(97792U, 17920U, 149248U);
    PipeBarrier<PIPE_V>();
}

static __aicore__ __attribute__((noinline, unused)) void Sb8Kernel9r()
{
    SetFullMaskNorm();
    Sb8Waves1To2();
    Sb8Waves3To4();
    Sb8Waves5To6();
    Sb8Waves7To8();
    Sb8Waves9To10();
    Sb8Wave11();
}

#endif // !defined(__DAV_C220_CUBE__)

} // namespace Gf2kKernel

#endif
