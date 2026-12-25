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

__aicore__ inline void Process()
{
    if (tiling_.operation == static_cast<int32_t>(MldsaFlowOperation::ExpandMatrix)) {
        ExpandMatrixParallel();
        return;
    }
    // A negative attempt count is reserved for the simulator-only host
    // synchronization probe.  Run it before loading the NTT tables so the
    // probe measures just GM publication and the 12-AIV team barrier.
    if (tiling_.operation == static_cast<int32_t>(MldsaFlowOperation::Sign) && tiling_.maxAttempts < 0) {
        SignSyncProbe();
        return;
    }
    AscendC::DataCopy(rootsBuf_.Get<int32_t>(), roots_, kMldsaGatherLutOffset);
    AscendC::DataCopy(gatherLutBuf_.Get<uint32_t>(), gatherLutGm_, kMldsaStageLutElements);
    AscendC::PipeBarrier<PIPE_ALL>();
    if (tiling_.operation == static_cast<int32_t>(MldsaFlowOperation::VerifyBatch44)) {
        // Throughput path: one independent request owns one AIV.  Its
        // matrix has already been expanded with all AIVs by the host-side
        // batch pre-stage, avoiding sixteen serial SHAKE128 samplers here.
        Verify();
    } else if (tiling_.operation == static_cast<int32_t>(MldsaFlowOperation::Verify)) {
        if (AscendC::GetBlockIdx() != 0)
            return;
        Verify();
    } else if (tiling_.operation == static_cast<int32_t>(MldsaFlowOperation::PrepareSign)) {
        PrepareSignParallel();
    } else {
        ParallelSign();
    }
}
__aicore__ inline void EnsureSingleTables()
{
    if (singleReady_)
        return;
    if (ArithmeticFlag(4096)) {
        AscendC::DataCopy(singleTableBuf_.Get<int32_t>(), roots_[kMldsaKeccakTableOffset], kMldsaKeccakTableElements);
        AscendC::PipeBarrier<PIPE_ALL>();
    } else
        InitKeccakSingleTables(singleTableBuf_.Get<uint32_t>(), kKeccakRoundConstantLo, kKeccakRoundConstantHi);
    singleReady_ = true;
}
__aicore__ inline void KeccakF1600(KeccakLane state[25])
{
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    EnsureSingleTables();
    auto single = singleStateBuf_.Get<uint32_t>();
    AscendC::PipeBarrier<PIPE_ALL>();
    for (uint32_t i = 0; i < 25; ++i) {
        single.SetValue(2 * i, state[i].lo);
        single.SetValue(2 * i + 1, state[i].hi);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    asc_vf_call<KeccakSinglePermutation>(
        reinterpret_cast<__ubuf__ uint32_t*>(single.GetPhyAddr()),
        reinterpret_cast<__ubuf__ uint32_t*>(singleTableBuf_.Get<uint32_t>().GetPhyAddr()));
    AscendC::PipeBarrier<PIPE_ALL>();
    for (uint32_t i = 0; i < 25; ++i) {
        state[i].lo = single.GetValue(2 * i);
        state[i].hi = single.GetValue(2 * i + 1);
    }
#else
    KeccakF1600Scalar(state);
#endif
}
__aicore__ inline void ProcessIndependent()
{
    AscendC::DataCopy(rootsBuf_.Get<int32_t>(), roots_, kMldsaGatherLutOffset);
    AscendC::DataCopy(gatherLutBuf_.Get<uint32_t>(), gatherLutGm_, kMldsaStageLutElements);
    AscendC::PipeBarrier<PIPE_ALL>();
#if 2 && defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    MlDsaMontRootsVF(
        (__ubuf__ int32_t*)montRootsBuf_.Get<int32_t>().GetPhyAddr(),
        (__ubuf__ int32_t*)rootsBuf_.Get<int32_t>().GetPhyAddr());
    AscendC::PipeBarrier<PIPE_ALL>();
#endif
    if (cacheEnabled_ && (tiling_.startAttempt & 2) != 0) {
        AscendC::DataCopy(polyCacheBuf_.Get<int32_t>(), workspace_, tiling_.k * tiling_.l * kPolynomialDegree);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    if (ArithmeticFlag(32768) && cacheEnabled_) {
        AscendC::DataCopy(
            polyCacheBuf_.Get<int32_t>()[kMldsaFlowYPoly * 256], workspace_[kMldsaFlowYPoly * 256], tiling_.l * 256);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    if ((tiling_.startAttempt & 2) == 0)
        ExpandMatrix();
    if (tiling_.operation == static_cast<int32_t>(MldsaFlowOperation::SignIndependent))
        Sign();
    else
        Verify();
    // In the independent path startAttempt selects device-side erasure;
    // candidate nonces always begin at zero inside Sign().
    if ((tiling_.startAttempt & 1) != 0) {
        auto zero = dataBuf_.Get<int32_t>();
        AscendC::Duplicate(zero, 0, kPolynomialDegree);
        AscendC::PipeBarrier<PIPE_ALL>();
        for (int offset = 0; offset < kMldsaFlowWorkspaceBytes / int(sizeof(int32_t)); offset += kPolynomialDegree)
            AscendC::DataCopy(workspace_[offset], zero, kPolynomialDegree);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    if (cacheEnabled_) {
        AscendC::Duplicate(polyCacheBuf_.Get<int32_t>(), 0, kMldsaFlowPolynomialCount * kPolynomialDegree);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}
__aicore__ inline AscendC::GlobalTensor<int32_t> Poly(int32_t index) { return workspace_[index * kPolynomialDegree]; }
__aicore__ inline void ReadPoly(AscendC::LocalTensor<int32_t> dst, int32_t index)
{
    if (cacheEnabled_)
        AscendC::Muls(dst, polyCacheBuf_.Get<int32_t>()[index * kPolynomialDegree], 1, kPolynomialDegree);
    else
        AscendC::DataCopy(dst, Poly(index), kPolynomialDegree);
}
__aicore__ inline void WritePoly(int32_t index, AscendC::LocalTensor<int32_t> src)
{
    if (cacheEnabled_)
        AscendC::Muls(polyCacheBuf_.Get<int32_t>()[index * kPolynomialDegree], src, 1, kPolynomialDegree);
    else
        AscendC::DataCopy(Poly(index), src, kPolynomialDegree);
}
__aicore__ inline void Absorb(KeccakLane state[25], uint32_t& position, uint8_t value, uint32_t rate)
{
    XorByte(state, position++, value);
    if (position == rate) {
        KeccakF1600(state);
        position = 0;
    }
}
__aicore__ inline void AbsorbLocal(
    KeccakLane state[25], uint32_t& position, AscendC::LocalTensor<uint8_t> input, uint32_t offset, uint32_t length,
    uint32_t rate)
{
    uint32_t i = 0;
    // SHAKE rates are multiples of four. Use little-endian words whenever
    // both the input and sponge position are aligned; retain byte tails.
    if (((offset ^ position) & 3U) == 0) {
        while (i < length && (position & 3U) != 0)
            Absorb(state, position, input.GetValue(offset + i++), rate);
        auto words = input.ReinterpretCast<uint32_t>();
        for (; i + 4 <= length; i += 4) {
            const uint32_t value = words.GetValue((offset + i) >> 2);
            if ((position & 4U) == 0)
                state[position >> 3].lo ^= value;
            else
                state[position >> 3].hi ^= value;
            position += 4;
            if (position == rate) {
                KeccakF1600(state);
                position = 0;
            }
        }
    }
    for (; i < length; ++i)
        Absorb(state, position, input.GetValue(offset + i), rate);
}
__aicore__ inline void ClearHashInput(uint32_t bytes)
{
    const uint32_t padded = (bytes / kShake256Rate + 1) * kShake256Rate;
    AscendC::Duplicate(hashInputBuf_.Get<uint32_t>(), 0U, (padded + 31) / 32 * 8);
    AscendC::PipeBarrier<PIPE_ALL>();
}
__aicore__ inline void HashLocalPadded(
    uint32_t bytes, AscendC::LocalTensor<uint8_t> output, uint32_t offset, uint32_t length)
{
    EnsureSingleTables();
    const uint32_t padded = (bytes / kShake256Rate + 1) * kShake256Rate;
    auto input = hashInputBuf_.Get<uint8_t>();
    AscendC::PipeBarrier<PIPE_ALL>();
    input.SetValue(bytes, 0x1f);
    input.SetValue(padded - 1, input.GetValue(padded - 1) ^ 0x80);
    AscendC::PipeBarrier<PIPE_ALL>();
    asc_vf_call<KeccakSingleHash>(
        (__ubuf__ uint32_t*)input.GetPhyAddr(), (__ubuf__ uint32_t*)singleTableBuf_.Get<uint32_t>().GetPhyAddr(),
        (__ubuf__ uint32_t*)output.GetPhyAddr() + offset / 4, padded / 4, length / 4, kShake256Rate / 4);
    AscendC::PipeBarrier<PIPE_ALL>();
}
__aicore__ inline void SqueezeLocal(
    KeccakLane state[25], uint32_t position, uint32_t rate, AscendC::LocalTensor<uint8_t> output, uint32_t outputOffset,
    uint32_t outputBytes)
{
    FinalizeShake(state, position, rate);
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    if (ArithmeticFlag(1024) && ((outputOffset | outputBytes) & 3U) == 0) {
        EnsureSingleTables();
        auto single = singleStateBuf_.Get<uint32_t>();
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t i = 0; i < 25; ++i) {
            single.SetValue(2 * i, state[i].lo);
            single.SetValue(2 * i + 1, state[i].hi);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        asc_vf_call<KeccakSingleSqueeze>(
            (__ubuf__ uint32_t*)single.GetPhyAddr(), (__ubuf__ uint32_t*)singleTableBuf_.Get<uint32_t>().GetPhyAddr(),
            (__ubuf__ uint32_t*)output.GetPhyAddr() + outputOffset / 4, outputBytes / 4, rate / 4);
        AscendC::PipeBarrier<PIPE_ALL>();
        return;
    }
#endif
    uint32_t generated = 0;
    while (generated < outputBytes) {
        KeccakF1600(state);
        uint32_t i = 0;
        if (((outputOffset + generated) & 3U) == 0) {
            auto words = output.ReinterpretCast<uint32_t>();
            for (; i + 4 <= rate && generated + 4 <= outputBytes; i += 4) {
                words.SetValue((outputOffset + generated) >> 2, (i & 4U) == 0 ? state[i >> 3].lo : state[i >> 3].hi);
                generated += 4;
            }
        }
        for (; i < rate && generated < outputBytes; ++i)
            output.SetValue(outputOffset + generated++, ExtractByte(state, i));
    }
}
__aicore__ inline void HashPublicKeyAndMessage(AscendC::LocalTensor<uint8_t> seed)
{
    KeccakLane state[25];
    uint32_t position = 0;
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    if (ArithmeticFlag(8192)) {
        AscendC::DataCopy(seed, workspaceBytes_[kMldsaFlowSharedSeedOffset], 64);
        AscendC::PipeBarrier<PIPE_ALL>();
    } else if (ArithmeticFlag(2048)) {
        ClearHashInput(tiling_.publicKeyBytes);
        AscendC::DataCopy(hashInputBuf_.Get<uint8_t>(), key_, tiling_.publicKeyBytes);
        AscendC::PipeBarrier<PIPE_ALL>();
        HashLocalPadded(tiling_.publicKeyBytes, seed, 0, 64);
    } else
#endif
    {
        ClearState(state);
        auto block = packedBuf_.Get<uint8_t>();
        // Reuse the 1024-byte packing buffer; both DMA chunks are 32-byte aligned.
        for (int32_t offset = 0; offset < tiling_.publicKeyBytes; offset += 1024) {
            const int32_t bytes = tiling_.publicKeyBytes - offset < 1024 ? tiling_.publicKeyBytes - offset : 1024;
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(block, key_[offset], bytes);
            AscendC::PipeBarrier<PIPE_ALL>();
            AbsorbLocal(state, position, block, 0, bytes, kShake256Rate);
        }
        SqueezeLocal(state, position, kShake256Rate, seed, 0, 64);
    }

    ClearState(state);
    position = 0;
    AbsorbLocal(state, position, seed, 0, 64, kShake256Rate);
    Absorb(state, position, 0, kShake256Rate);
    Absorb(state, position, static_cast<uint8_t>(tiling_.contextBytes), kShake256Rate);
    for (int32_t i = 0; i < tiling_.contextBytes; ++i)
        Absorb(state, position, context_.GetValue(i), kShake256Rate);
    for (int32_t i = 0; i < tiling_.messageBytes; ++i)
        Absorb(state, position, message_.GetValue(i), kShake256Rate);
    SqueezeLocal(state, position, kShake256Rate, seed, 64, 64);
}
__aicore__ inline void HashMuAndW1(
    AscendC::LocalTensor<uint8_t> seed, AscendC::LocalTensor<uint8_t> packed, uint32_t outputOffset)
{
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    if (ArithmeticFlag(2048)) {
        const uint32_t bytes = 64 + tiling_.k * tiling_.w1PackedBytes;
        ClearHashInput(bytes);
        auto input = hashInputBuf_.Get<uint8_t>();
        AscendC::DataCopy(input, seed[64], 64);
        AscendC::DataCopy(input[64], packed, tiling_.k * tiling_.w1PackedBytes);
        AscendC::PipeBarrier<PIPE_ALL>();
        HashLocalPadded(bytes, seed, outputOffset, tiling_.ctildeBytes);
        return;
    }
#endif
    KeccakLane state[25];
    ClearState(state);
    uint32_t position = 0;
    AbsorbLocal(state, position, seed, 64, 64, kShake256Rate);
    AbsorbLocal(state, position, packed, 0, tiling_.k * tiling_.w1PackedBytes, kShake256Rate);
    SqueezeLocal(state, position, kShake256Rate, seed, outputOffset, tiling_.ctildeBytes);
}
__aicore__ inline uint8_t RhoByte(uint32_t index) { return key_.GetValue(index); }
__aicore__ inline void SampleMatrixPolynomial(AscendC::LocalTensor<int32_t> polynomial, uint32_t row, uint32_t column)
{
    KeccakLane state[25];
    ClearState(state);
    uint32_t position = 0;
    for (uint32_t i = 0; i < 32; ++i)
        Absorb(state, position, RhoByte(i), kShake128Rate);
    Absorb(state, position, static_cast<uint8_t>(column), kShake128Rate);
    Absorb(state, position, static_cast<uint8_t>(row), kShake128Rate);
    FinalizeShake(state, position, kShake128Rate);
    uint32_t count = 0;
    while (count < kPolynomialDegree) {
        KeccakF1600(state);
        for (uint32_t pos = 0; pos + 2 < kShake128Rate && count < kPolynomialDegree; pos += 3) {
            uint32_t value = ExtractByte(state, pos);
            value |= static_cast<uint32_t>(ExtractByte(state, pos + 1)) << 8;
            value |= static_cast<uint32_t>(ExtractByte(state, pos + 2)) << 16;
            value &= 0x7fffffU;
            if (value < static_cast<uint32_t>(kQ))
                polynomial.SetValue(count++, static_cast<int32_t>(value));
        }
    }
}
__aicore__ inline void ExpandMatrix()
{
    auto polynomial = dataBuf_.Get<int32_t>();
    for (int32_t row = 0; row < tiling_.k; ++row) {
        for (int32_t column = 0; column < tiling_.l; ++column) {
            SampleMatrixPolynomial(polynomial, row, column);
            AscendC::PipeBarrier<PIPE_ALL>();
            WritePoly(kMldsaFlowMatrixPoly + row * tiling_.l + column, polynomial);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}
__aicore__ inline void ExpandMatrixParallel()
{
    auto polynomial = dataBuf_.Get<int32_t>();
    const int32_t owner = static_cast<int32_t>(AscendC::GetBlockIdx());
    for (int32_t task = owner; task < tiling_.k * tiling_.l; task += tiling_.coreCount) {
        const int32_t row = task / tiling_.l;
        const int32_t column = task % tiling_.l;
        SampleMatrixPolynomial(polynomial, row, column);
        AscendC::PipeBarrier<PIPE_ALL>();
        WritePoly(kMldsaFlowMatrixPoly + task, polynomial);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}
__aicore__ inline bool SparseSign() const
{
    return tiling_.operation == int(MldsaFlowOperation::SignIndependent) && ArithmeticFlag(16384);
}
__aicore__ inline void ChallengeProduct(
    AscendC::LocalTensor<int32_t> data, AscendC::LocalTensor<int32_t> rhs, AscendC::LocalTensor<int32_t> product)
{
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    if (SparseSign()) {
        MlDsaSparseProductVF(
            (__ubuf__ int32_t*)product.GetPhyAddr(), (__ubuf__ int32_t*)data.GetPhyAddr(),
            (__ubuf__ uint32_t*)rhs.GetPhyAddr(), tiling_.tau);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Muls(data, product, 1, kPolynomialDegree);
        AscendC::PipeBarrier<PIPE_ALL>();
        return;
    }
#endif
    Multiply(product, data, rhs);
    AscendC::Muls(data, product, 1, kPolynomialDegree);
    Inverse(data);
}
__aicore__ inline void ChallengeProductFromCache(
    AscendC::LocalTensor<int32_t> data, AscendC::LocalTensor<int32_t> rhs, AscendC::LocalTensor<int32_t> product,
    int32_t secretIndex)
{
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    if (cacheEnabled_ && SparseSign()) {
        auto cache = polyCacheBuf_.Get<int32_t>();
        auto window = sparseWindowBuf_.Get<int32_t>();
        MlDsaSparseWindowInitVF(
            (__ubuf__ int32_t*)window.GetPhyAddr(), (__ubuf__ int32_t*)cache[secretIndex * 256].GetPhyAddr());
        AscendC::PipeBarrier<PIPE_V>();
        MlDsaSparseWindowProductVF(
            (__ubuf__ int32_t*)data.GetPhyAddr(), (__ubuf__ int32_t*)window.GetPhyAddr(),
            (__ubuf__ uint32_t*)cache[kMldsaFlowCpPoly * 256].GetPhyAddr(), tiling_.tau);
        AscendC::PipeBarrier<PIPE_ALL>();
        return;
    }
#endif
    ReadPoly(data, secretIndex);
    ReadPoly(rhs, kMldsaFlowCpPoly);
    AscendC::PipeBarrier<PIPE_ALL>();
    ChallengeProduct(data, rhs, product);
}
__aicore__ inline bool SparseResponse(int secretIndex, int accumulatorIndex, int bound, uint32_t mode)
{
    auto cache = polyCacheBuf_.Get<int32_t>();
    auto maximum = scratchBuf_.Get<int32_t>();
    DsaSparseResponseVF(
        (__ubuf__ int32_t*)cache[accumulatorIndex * 256].GetPhyAddr(),
        (__ubuf__ int32_t*)cache[secretIndex * 256].GetPhyAddr(),
        (__ubuf__ uint32_t*)cache[kMldsaFlowCpPoly * 256].GetPhyAddr(),
        (__ubuf__ int32_t*)sparseWindowBuf_.Get<int32_t>().GetPhyAddr(), (__ubuf__ int32_t*)maximum.GetPhyAddr(),
        tiling_.tau, mode);
    AscendC::PipeBarrier<PIPE_ALL>();
    return maximum.GetValue(0) >= bound;
}
__aicore__ inline bool ArithmeticFlag(int32_t flag) const
{
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    if (tiling_.operation == int(MldsaFlowOperation::SignIndependent) ||
        tiling_.operation == int(MldsaFlowOperation::VerifyIndependent))
        return (tiling_.startAttempt & flag) != 0;
    return flag == 8 || flag == 32 || flag == 128 || flag == 512 || flag == 1024 || flag == 2048 || flag == 4096;
#else
    return false;
#endif
}
__aicore__ inline void FlowMul(
    AscendC::LocalTensor<int32_t> output, AscendC::LocalTensor<int32_t> left, AscendC::LocalTensor<int32_t> right,
    uint32_t count)
{
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    if (ArithmeticFlag(8)) {
        MlDsaArithmeticVF(
            (__ubuf__ int32_t*)output.GetPhyAddr(), (__ubuf__ int32_t*)left.GetPhyAddr(),
            (__ubuf__ int32_t*)right.GetPhyAddr(), (__ubuf__ int32_t*)right.GetPhyAddr(), count, 0, 0);
        return;
    }
#endif
    MlDsaMulModVec(output, left, right, termBuf_.Get<int32_t>(), scratchBuf_.Get<int32_t>(), count);
}
