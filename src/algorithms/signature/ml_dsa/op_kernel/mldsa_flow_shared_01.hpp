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

__aicore__ inline void SplitPolynomial(
    AscendC::LocalTensor<int32_t> values, AscendC::LocalTensor<int32_t> low, AscendC::LocalTensor<int32_t> high)
{
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    if (ArithmeticFlag(128)) {
        MlDsaRoundVF(
            (__ubuf__ int32_t*)values.GetPhyAddr(), (__ubuf__ int32_t*)low.GetPhyAddr(),
            (__ubuf__ int32_t*)high.GetPhyAddr(), tiling_.gamma2, 0);
        AscendC::PipeBarrier<PIPE_ALL>();
        return;
    }
#endif
    for (int32_t i = 0; i < kPolynomialDegree; ++i) {
        int32_t lo = 0, hi = 0;
        Decompose(values.GetValue(i), tiling_.gamma2, lo, hi);
        low.SetValue(i, lo);
        high.SetValue(i, hi);
    }
}
__aicore__ inline void ButterflyVector(
    AscendC::LocalTensor<int32_t> a, AscendC::LocalTensor<int32_t> b, AscendC::LocalTensor<int32_t> roots,
    uint32_t count)
{
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    if (ArithmeticFlag(32)) {
        MlDsaArithmeticVF(
            (__ubuf__ int32_t*)a.GetPhyAddr(), (__ubuf__ int32_t*)a.GetPhyAddr(), (__ubuf__ int32_t*)b.GetPhyAddr(),
            (__ubuf__ int32_t*)roots.GetPhyAddr(), count, 1, 0);
        return;
    }
#endif
    auto temporary = productBuf_.Get<int32_t>();
    auto term = termBuf_.Get<int32_t>();
    auto scratch = scratchBuf_.Get<int32_t>();
    FlowMul(temporary, b, roots, count);
    SubMod(b, a, temporary, scratch, term, kQ, count);
    AddMod(a, a, temporary, scratch, term, kQ, count);
}
/** 标量正向 NTT 的宽级蝶形。 */
__aicore__ inline void ForwardWideStages(AscendC::LocalTensor<int32_t> values, AscendC::LocalTensor<int32_t> roots)
{
    uint32_t wideStage = 0;
    for (int32_t length = 128; length >= 16; length >>= 1) {
        uint32_t pair = 0;
        for (int32_t start = 0; start < 256; start += 2 * length) {
            ButterflyVector(
                values[start], values[start + length],
                roots[kMldsaForwardWideRootOffset + wideStage * kMldsaSmallStageElements + pair], length);
            pair += static_cast<uint32_t>(length);
        }
        ++wideStage;
    }
}

/** 标量正向 NTT 的窄级 Gather 蝶形。 */
__aicore__ inline void ForwardSmallStages(
    AscendC::LocalTensor<int32_t> values, AscendC::LocalTensor<int32_t> packed, AscendC::LocalTensor<int32_t> roots,
    AscendC::LocalTensor<uint32_t> gather)
{
    for (uint32_t stage = 0; stage < kMldsaSmallStageCount; ++stage) {
        const uint32_t lutOffset = stage * kMldsaStagePackedElements;
        const uint32_t rootOffset = kMldsaForwardSmallRootOffset + stage * kMldsaSmallStageElements;
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Gather(packed, values, gather[lutOffset], 0U, kMldsaStagePackedElements);
        AscendC::PipeBarrier<PIPE_ALL>();
        ButterflyVector(packed, packed[kMldsaSmallStageElements], roots[rootOffset], kMldsaSmallStageElements);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Gather(values, packed, gather[kMldsaRestoreLutLocalOffset + lutOffset], 0U, kMldsaStagePackedElements);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void Forward(AscendC::LocalTensor<int32_t> values)
{
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    if (ArithmeticFlag(16)) {
        AscendC::PipeBarrier<PIPE_ALL>();
        MlDsaMontRegisterNttVF(
            (__ubuf__ int32_t*)values.GetPhyAddr(), (__ubuf__ int32_t*)montRootsBuf_.Get<int32_t>().GetPhyAddr(),
            false);
        AscendC::PipeBarrier<PIPE_ALL>();
        return;
    }
#endif
    auto packed = rhsBuf_.Get<int32_t>();
    auto roots = rootsBuf_.Get<int32_t>();
    auto gather = gatherLutBuf_.Get<uint32_t>();
    auto scratch = scratchBuf_.Get<int32_t>();
    auto term = termBuf_.Get<int32_t>();
    AddModulusIfNegative(values, scratch, term, kQ, kPolynomialDegree);
    ForwardWideStages(values, roots);
    ForwardSmallStages(values, packed, roots, gather);
}
__aicore__ inline void InverseButterflyVector(
    AscendC::LocalTensor<int32_t> a, AscendC::LocalTensor<int32_t> b, AscendC::LocalTensor<int32_t> roots,
    uint32_t count)
{
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    if (ArithmeticFlag(32)) {
        MlDsaArithmeticVF(
            (__ubuf__ int32_t*)a.GetPhyAddr(), (__ubuf__ int32_t*)a.GetPhyAddr(), (__ubuf__ int32_t*)b.GetPhyAddr(),
            (__ubuf__ int32_t*)roots.GetPhyAddr(), count, 2, 0);
        return;
    }
#endif
    auto temporary = productBuf_.Get<int32_t>();
    auto term = termBuf_.Get<int32_t>();
    auto scratch = scratchBuf_.Get<int32_t>();
    AscendC::Muls(temporary, a, 1, count);
    AddMod(a, temporary, b, scratch, term, kQ, count);
    SubMod(b, temporary, b, scratch, term, kQ, count);
    FlowMul(temporary, b, roots, count);
    AscendC::Muls(b, temporary, 1, count);
}
/** 标量逆 NTT 窄级。 */
__aicore__ inline void InverseSmallStages(
    AscendC::LocalTensor<int32_t> values, AscendC::LocalTensor<int32_t> packed, AscendC::LocalTensor<int32_t> roots,
    AscendC::LocalTensor<uint32_t> gather)
{
    for (uint32_t stage = 0; stage < kMldsaSmallStageCount; ++stage) {
        const uint32_t tableStage = kMldsaSmallStageCount - 1 - stage;
        const uint32_t lutOffset = tableStage * kMldsaStagePackedElements;
        const uint32_t rootOffset = kMldsaInverseSmallRootOffset + stage * kMldsaSmallStageElements;
        AscendC::Gather(packed, values, gather[lutOffset], 0U, kMldsaStagePackedElements);
        AscendC::PipeBarrier<PIPE_ALL>();
        InverseButterflyVector(packed, packed[kMldsaSmallStageElements], roots[rootOffset], kMldsaSmallStageElements);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Gather(values, packed, gather[kMldsaRestoreLutLocalOffset + lutOffset], 0U, kMldsaStagePackedElements);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

/** 标量逆 NTT 宽级。 */
__aicore__ inline void InverseWideStages(AscendC::LocalTensor<int32_t> values, AscendC::LocalTensor<int32_t> roots)
{
    uint32_t wideStage = 0;
    for (int32_t length = 16; length <= 128; length <<= 1) {
        uint32_t pair = 0;
        for (int32_t start = 0; start < 256; start += 2 * length) {
            InverseButterflyVector(
                values[start], values[start + length],
                roots[kMldsaInverseWideRootOffset + wideStage * kMldsaSmallStageElements + pair], length);
            pair += static_cast<uint32_t>(length);
        }
        ++wideStage;
    }
}

/** 逆 NTT 末级乘 n^{-1}。 */
__aicore__ inline void InverseScale(
    AscendC::LocalTensor<int32_t> values, AscendC::LocalTensor<int32_t> packed, AscendC::LocalTensor<int32_t> term,
    AscendC::LocalTensor<int32_t> scratch)
{
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    if (ArithmeticFlag(8)) {
        MlDsaArithmeticVF(
            (__ubuf__ int32_t*)values.GetPhyAddr(), (__ubuf__ int32_t*)values.GetPhyAddr(),
            (__ubuf__ int32_t*)values.GetPhyAddr(), (__ubuf__ int32_t*)values.GetPhyAddr(), 256, 3,
            kMlDsaInverseDegree);
        AscendC::PipeBarrier<PIPE_ALL>();
        return;
    }
#endif
    MlDsaMulMod(packed, values, kMlDsaInverseDegree, term, scratch, 128);
    MlDsaMulMod(packed[128], values[128], kMlDsaInverseDegree, term, scratch, 128);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::Muls(values, packed, 1, kPolynomialDegree);
}

__aicore__ inline void Inverse(AscendC::LocalTensor<int32_t> values)
{
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    if (ArithmeticFlag(16)) {
        AscendC::PipeBarrier<PIPE_ALL>();
        MlDsaMontRegisterNttVF(
            (__ubuf__ int32_t*)values.GetPhyAddr(), (__ubuf__ int32_t*)montRootsBuf_.Get<int32_t>().GetPhyAddr(), true);
        AscendC::PipeBarrier<PIPE_ALL>();
        return;
    }
#endif
    auto packed = rhsBuf_.Get<int32_t>();
    auto roots = rootsBuf_.Get<int32_t>();
    auto gather = gatherLutBuf_.Get<uint32_t>();
    auto term = termBuf_.Get<int32_t>();
    auto scratch = scratchBuf_.Get<int32_t>();
    InverseSmallStages(values, packed, roots, gather);
    InverseWideStages(values, roots);
    InverseScale(values, packed, term, scratch);
}
__aicore__ inline void Multiply(
    AscendC::LocalTensor<int32_t> output, AscendC::LocalTensor<int32_t> lhs, AscendC::LocalTensor<int32_t> rhs)
{
    FlowMul(output, lhs, rhs, kPolynomialDegree);
}
/** 稀疏挑战：从 SHAKE 状态取下一字节下标。 */
__aicore__ inline uint32_t NextSparseChallengeIndex(
    AscendC::LocalTensor<uint32_t> single, uint32_t& squeezePosition, uint32_t& cachedIndex, uint32_t& cachedWord)
{
    if (squeezePosition == kShake256Rate) {
        KeccakSinglePermutation(
            (__ubuf__ uint32_t*)single.GetPhyAddr(), (__ubuf__ uint32_t*)singleTableBuf_.Get<uint32_t>().GetPhyAddr());
        AscendC::PipeBarrier<PIPE_ALL>();
        squeezePosition = 0;
        cachedIndex = 0xffffffffU;
    }
    const uint32_t word = squeezePosition >> 2;
    if (word != cachedIndex) {
        cachedIndex = word;
        cachedWord = single.GetValue(word);
    }
    const uint32_t index = (cachedWord >> ((squeezePosition & 3) * 8)) & 255U;
    ++squeezePosition;
    return index;
}

__aicore__ inline void SampleSparseChallenge(
    AscendC::LocalTensor<int32_t> polynomial, AscendC::LocalTensor<uint8_t> challenge, uint32_t challengeOffset)
{
    EnsureSingleTables();
    auto single = singleStateBuf_.Get<uint32_t>();
    if (!(challengeOffset == 256 && ArithmeticFlag(2048) &&
          tiling_.operation == int(MldsaFlowOperation::SignIndependent)))
        DsaChallengeInitVF(
            (__ubuf__ uint32_t*)single.GetPhyAddr(), (__ubuf__ uint32_t*)challenge.GetPhyAddr() + challengeOffset / 4,
            tiling_.ctildeBytes / 4, (__ubuf__ uint32_t*)singleTableBuf_.Get<uint32_t>().GetPhyAddr());
    AscendC::PipeBarrier<PIPE_ALL>();
    uint32_t signLo = single.GetValue(0), signHi = single.GetValue(1);
    uint32_t squeezePosition = 8, cachedIndex = 0xffffffffU, cachedWord = 0;
    auto accepted = hashInputBuf_.Get<uint32_t>();
    AscendC::Duplicate(accepted, 0U, 64);
    AscendC::PipeBarrier<PIPE_ALL>();
    for (uint32_t i = kPolynomialDegree - tiling_.tau; i < uint32_t(kPolynomialDegree); ++i) {
        uint32_t index;
        do {
            index = NextSparseChallengeIndex(single, squeezePosition, cachedIndex, cachedWord);
        } while (index > i);
        accepted.SetValue(i - (kPolynomialDegree - tiling_.tau), index);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    auto cache = polyCacheBuf_.Get<uint32_t>();
    DsaBallVectorVF(
        (__ubuf__ uint32_t*)cache[kMldsaFlowCpPoly * 256].GetPhyAddr(), (__ubuf__ uint32_t*)accepted.GetPhyAddr(),
        tiling_.tau, signLo, signHi);
    AscendC::PipeBarrier<PIPE_ALL>();
}
__aicore__ inline bool UnpackZ(
    int32_t row, AscendC::LocalTensor<int32_t> polynomial, AscendC::LocalTensor<uint8_t> packed)
{
    AscendC::DataCopy(packed, signature_[tiling_.ctildeBytes + row * tiling_.zPackedBytes], tiling_.zPackedBytes);
    AscendC::PipeBarrier<PIPE_ALL>();
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    if (ArithmeticFlag(512)) {
        auto maximum = scratchBuf_.Get<int32_t>();
        MlDsaUnpackVF(
            (__ubuf__ int32_t*)polynomial.GetPhyAddr(), (__ubuf__ uint32_t*)packed.GetPhyAddr(),
            (__ubuf__ int32_t*)maximum.GetPhyAddr(), tiling_.zPackedBytes == 576 ? 18 : 20);
        AscendC::PipeBarrier<PIPE_ALL>();
        return maximum.GetValue(0) >= tiling_.gamma1 - tiling_.beta;
    }
#endif
    bool invalid = false;
    if (tiling_.zPackedBytes == 576)
        invalid = UnpackZ18(polynomial, packed);
    else
        invalid = UnpackZ20(polynomial, packed);
    AscendC::PipeBarrier<PIPE_ALL>();
    return invalid;
}

/** 18-bit z 解包并做范数检查。 */
__aicore__ inline bool UnpackZ18(AscendC::LocalTensor<int32_t> polynomial, AscendC::LocalTensor<uint8_t> packed)
{
    bool invalid = false;
    for (int32_t group = 0; group < 64; ++group) {
        const int32_t base = group * 9;
        uint32_t value[4] = {
            static_cast<uint32_t>(packed.GetValue(base)) | (static_cast<uint32_t>(packed.GetValue(base + 1)) << 8) |
                (static_cast<uint32_t>(packed.GetValue(base + 2)) << 16),
            (static_cast<uint32_t>(packed.GetValue(base + 2)) >> 2) |
                (static_cast<uint32_t>(packed.GetValue(base + 3)) << 6) |
                (static_cast<uint32_t>(packed.GetValue(base + 4)) << 14),
            (static_cast<uint32_t>(packed.GetValue(base + 4)) >> 4) |
                (static_cast<uint32_t>(packed.GetValue(base + 5)) << 4) |
                (static_cast<uint32_t>(packed.GetValue(base + 6)) << 12),
            (static_cast<uint32_t>(packed.GetValue(base + 6)) >> 6) |
                (static_cast<uint32_t>(packed.GetValue(base + 7)) << 2) |
                (static_cast<uint32_t>(packed.GetValue(base + 8)) << 10)};
        for (int32_t i = 0; i < 4; ++i) {
            const int32_t coefficient = tiling_.gamma1 - static_cast<int32_t>(value[i] & 0x3ffffU);
            polynomial.SetValue(group * 4 + i, coefficient);
            if (NormFails(coefficient, tiling_.gamma1 - tiling_.beta))
                invalid = true;
        }
    }
    return invalid;
}

/** 20-bit z 解包并做范数检查。 */
__aicore__ inline bool UnpackZ20(AscendC::LocalTensor<int32_t> polynomial, AscendC::LocalTensor<uint8_t> packed)
{
    bool invalid = false;
    for (int32_t group = 0; group < 128; ++group) {
        const int32_t base = group * 5;
        uint32_t value0 = packed.GetValue(base);
        value0 |= static_cast<uint32_t>(packed.GetValue(base + 1)) << 8;
        value0 |= static_cast<uint32_t>(packed.GetValue(base + 2)) << 16;
        value0 &= 0xfffffU;
        uint32_t value1 = packed.GetValue(base + 2) >> 4;
        value1 |= static_cast<uint32_t>(packed.GetValue(base + 3)) << 4;
        value1 |= static_cast<uint32_t>(packed.GetValue(base + 4)) << 12;
        const int32_t coefficient0 = tiling_.gamma1 - static_cast<int32_t>(value0);
        const int32_t coefficient1 = tiling_.gamma1 - static_cast<int32_t>(value1);
        polynomial.SetValue(group * 2, coefficient0);
        polynomial.SetValue(group * 2 + 1, coefficient1);
        if (NormFails(coefficient0, tiling_.gamma1 - tiling_.beta) ||
            NormFails(coefficient1, tiling_.gamma1 - tiling_.beta))
            invalid = true;
    }
    return invalid;
}
__aicore__ inline void UnpackT1(int32_t row, AscendC::LocalTensor<int32_t> polynomial)
{
    const int32_t offset = 32 + row * 320;
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    if (ArithmeticFlag(512)) {
        auto packed = termBuf_.Get<uint8_t>();
        auto maximum = scratchBuf_.Get<int32_t>();
        AscendC::DataCopy(packed, key_[offset], 320);
        AscendC::PipeBarrier<PIPE_ALL>();
        MlDsaUnpackVF(
            (__ubuf__ int32_t*)polynomial.GetPhyAddr(), (__ubuf__ uint32_t*)packed.GetPhyAddr(),
            (__ubuf__ int32_t*)maximum.GetPhyAddr(), 10);
        AscendC::PipeBarrier<PIPE_ALL>();
        return;
    }
#endif
    for (int32_t group = 0; group < 64; ++group) {
        const int32_t base = offset + group * 5;
        const uint32_t b0 = key_.GetValue(base);
        const uint32_t b1 = key_.GetValue(base + 1);
        const uint32_t b2 = key_.GetValue(base + 2);
        const uint32_t b3 = key_.GetValue(base + 3);
        const uint32_t b4 = key_.GetValue(base + 4);
        polynomial.SetValue(group * 4, static_cast<int32_t>((b0 | (b1 << 8)) & 0x3ffU) << 13);
        polynomial.SetValue(group * 4 + 1, static_cast<int32_t>(((b1 >> 2) | (b2 << 6)) & 0x3ffU) << 13);
        polynomial.SetValue(group * 4 + 2, static_cast<int32_t>(((b2 >> 4) | (b3 << 4)) & 0x3ffU) << 13);
        polynomial.SetValue(group * 4 + 3, static_cast<int32_t>(((b3 >> 6) | (b4 << 2)) & 0x3ffU) << 13);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}
__aicore__ inline bool DecodeHints(int32_t row, AscendC::LocalTensor<int32_t> hints)
{
    AscendC::Duplicate(hints, 0, kPolynomialDegree);
    AscendC::PipeBarrier<PIPE_ALL>();
    const int32_t hintOffset = tiling_.ctildeBytes + tiling_.l * tiling_.zPackedBytes;
    const uint32_t oldCount = row == 0 ? 0U : signature_.GetValue(hintOffset + tiling_.omega + row - 1);
    const uint32_t newCount = signature_.GetValue(hintOffset + tiling_.omega + row);
    if (newCount < oldCount || newCount > static_cast<uint32_t>(tiling_.omega))
        return false;
    uint32_t previous = 0;
    for (uint32_t i = oldCount; i < newCount; ++i) {
        const uint32_t index = signature_.GetValue(hintOffset + i);
        if (i > oldCount && index <= previous)
            return false;
        hints.SetValue(index, 1);
        previous = index;
    }
    if (row == tiling_.k - 1) {
        for (uint32_t i = newCount; i < static_cast<uint32_t>(tiling_.omega); ++i)
            if (signature_.GetValue(hintOffset + i) != 0)
                return false;
    }
    return true;
}
__aicore__ inline void PackW1(
    int32_t row, AscendC::LocalTensor<int32_t> polynomial, AscendC::LocalTensor<uint8_t> packed)
{
    const int32_t output = row * tiling_.w1PackedBytes;
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    if (ArithmeticFlag(512)) {
        AscendC::PipeBarrier<PIPE_ALL>();
        MlDsaPackW1VF(
            (__ubuf__ uint32_t*)packed[output].GetPhyAddr(), (__ubuf__ int32_t*)polynomial.GetPhyAddr(),
            tiling_.w1PackedBytes == 192 ? 6 : 4);
        AscendC::PipeBarrier<PIPE_ALL>();
        return;
    }
#endif
    if (tiling_.w1PackedBytes == 192) {
        for (int32_t group = 0; group < 64; ++group) {
            const uint32_t a0 = polynomial.GetValue(group * 4);
            const uint32_t a1 = polynomial.GetValue(group * 4 + 1);
            const uint32_t a2 = polynomial.GetValue(group * 4 + 2);
            const uint32_t a3 = polynomial.GetValue(group * 4 + 3);
            packed.SetValue(output + group * 3, static_cast<uint8_t>(a0 | (a1 << 6)));
            packed.SetValue(output + group * 3 + 1, static_cast<uint8_t>((a1 >> 2) | (a2 << 4)));
            packed.SetValue(output + group * 3 + 2, static_cast<uint8_t>((a2 >> 4) | (a3 << 2)));
        }
    } else {
        for (int32_t group = 0; group < 128; ++group) {
            packed.SetValue(
                output + group,
                static_cast<uint8_t>(polynomial.GetValue(group * 2) | (polynomial.GetValue(group * 2 + 1) << 4)));
        }
    }
}
__aicore__ inline void PrepareSignHashes(AscendC::LocalTensor<uint8_t> seed)
{
    // Local seed layout follows skDecode: rho || tr || key || mu ||
    // rhoprime || ctilde. Keeping every secret hash input in UB avoids a
    // host-visible cryptographic intermediate.
    for (int32_t i = 0; i < 32; ++i) {
        seed.SetValue(i, key_.GetValue(i));
        seed.SetValue(96 + i, key_.GetValue(32 + i));
    }
    for (int32_t i = 0; i < 64; ++i)
        seed.SetValue(32 + i, key_.GetValue(64 + i));

    KeccakLane state[25];
    ClearState(state);
    uint32_t position = 0;
    AbsorbLocal(state, position, seed, 32, 64, kShake256Rate);
    Absorb(state, position, 0, kShake256Rate);
    Absorb(state, position, static_cast<uint8_t>(tiling_.contextBytes), kShake256Rate);
    for (int32_t i = 0; i < tiling_.contextBytes; ++i)
        Absorb(state, position, context_.GetValue(i), kShake256Rate);
    for (int32_t i = 0; i < tiling_.messageBytes; ++i)
        Absorb(state, position, message_.GetValue(i), kShake256Rate);
    SqueezeLocal(state, position, kShake256Rate, seed, 128, 64);

    ClearState(state);
    position = 0;
    AbsorbLocal(state, position, seed, 96, 32, kShake256Rate);
    for (int32_t i = 0; i < 32; ++i)
        Absorb(state, position, randomness_.GetValue(i), kShake256Rate);
    AbsorbLocal(state, position, seed, 128, 64, kShake256Rate);
    SqueezeLocal(state, position, kShake256Rate, seed, 192, 64);
}
