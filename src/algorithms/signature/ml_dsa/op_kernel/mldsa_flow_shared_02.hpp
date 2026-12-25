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

__aicore__ inline void HashSignChallenge(AscendC::LocalTensor<uint8_t> seed, AscendC::LocalTensor<uint8_t> packed)
{
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    if (ArithmeticFlag(2048)) {
        const uint32_t bytes = 64 + tiling_.k * tiling_.w1PackedBytes;
        ClearHashInput(bytes);
        auto input = hashInputBuf_.Get<uint8_t>();
        AscendC::DataCopy(input, seed[128], 64);
        AscendC::DataCopy(input[64], packed, tiling_.k * tiling_.w1PackedBytes);
        AscendC::PipeBarrier<PIPE_ALL>();

        EnsureSingleTables();
        const uint32_t padded = (bytes / kShake256Rate + 1) * kShake256Rate;
        input.SetValue(bytes, 0x1f);
        input.SetValue(padded - 1, input.GetValue(padded - 1) ^ 0x80);
        AscendC::PipeBarrier<PIPE_ALL>();
        DsaChallengeHashVF(
            (__ubuf__ uint32_t*)input.GetPhyAddr(), (__ubuf__ uint32_t*)singleStateBuf_.Get<uint32_t>().GetPhyAddr(),
            (__ubuf__ uint32_t*)singleTableBuf_.Get<uint32_t>().GetPhyAddr(),
            (__ubuf__ uint32_t*)seed.GetPhyAddr() + 64, padded / 4, tiling_.ctildeBytes / 4, kShake256Rate / 4);
        AscendC::PipeBarrier<PIPE_ALL>();
        return;
    }
#endif
    KeccakLane state[25];
    ClearState(state);
    uint32_t position = 0;
    AbsorbLocal(state, position, seed, 128, 64, kShake256Rate);
    AbsorbLocal(state, position, packed, 0, tiling_.k * tiling_.w1PackedBytes, kShake256Rate);
    SqueezeLocal(state, position, kShake256Rate, seed, 256, tiling_.ctildeBytes);
}
__aicore__ inline void LoadSignSecrets()
{
    auto polynomial = dataBuf_.Get<int32_t>();
    for (int32_t row = 0; row < tiling_.l; ++row) {
        UnpackEta(128 + row * tiling_.etaPackedBytes, polynomial);
        AscendC::PipeBarrier<PIPE_ALL>();
        if (!SparseSign())
            Forward(polynomial);
        WritePoly(kMldsaFlowS1Poly + row, polynomial);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    const int32_t s2Offset = 128 + tiling_.l * tiling_.etaPackedBytes;
    for (int32_t row = 0; row < tiling_.k; ++row) {
        UnpackEta(s2Offset + row * tiling_.etaPackedBytes, polynomial);
        AscendC::PipeBarrier<PIPE_ALL>();
        if (!SparseSign())
            Forward(polynomial);
        WritePoly(kMldsaFlowS2Poly + row, polynomial);
        AscendC::PipeBarrier<PIPE_ALL>();
        UnpackT0(row, polynomial);
        AscendC::PipeBarrier<PIPE_ALL>();
        if (!SparseSign())
            Forward(polynomial);
        WritePoly(kMldsaFlowT0Poly + row, polynomial);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}
__aicore__ inline void PrepareSignSecretTask(int32_t task, AscendC::LocalTensor<int32_t> polynomial)
{
    if (task < tiling_.l) {
        UnpackEta(128 + task * tiling_.etaPackedBytes, polynomial);
        AscendC::PipeBarrier<PIPE_ALL>();
        Forward(polynomial);
        WritePoly(kMldsaFlowS1Poly + task, polynomial);
    } else if (task < tiling_.l + tiling_.k) {
        const int32_t row = task - tiling_.l;
        const int32_t s2Offset = 128 + tiling_.l * tiling_.etaPackedBytes;
        UnpackEta(s2Offset + row * tiling_.etaPackedBytes, polynomial);
        AscendC::PipeBarrier<PIPE_ALL>();
        Forward(polynomial);
        WritePoly(kMldsaFlowS2Poly + row, polynomial);
    } else {
        const int32_t row = task - tiling_.l - tiling_.k;
        UnpackT0(row, polynomial);
        AscendC::PipeBarrier<PIPE_ALL>();
        Forward(polynomial);
        WritePoly(kMldsaFlowT0Poly + row, polynomial);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}
__aicore__ inline void PrepareSignParallel()
{
    auto polynomial = dataBuf_.Get<int32_t>();
    auto seed = seedBuf_.Get<uint8_t>();
    const int32_t owner = static_cast<int32_t>(AscendC::GetBlockIdx());
    const int32_t workers = tiling_.coreCount;
    const int64_t wholeStart = SignProfileStart();
    const int32_t matrixTasks = tiling_.k * tiling_.l;
    const int32_t secretTasks = tiling_.l + 2 * tiling_.k;
    const int32_t prepareTasks = matrixTasks + secretTasks + 1;
    for (int32_t task = owner; task < prepareTasks; task += workers) {
        const int64_t taskStart = SignProfileStart();
        if (task < matrixTasks) {
            const int32_t row = task / tiling_.l;
            const int32_t column = task % tiling_.l;
            SampleMatrixPolynomial(polynomial, row, column);
            AscendC::PipeBarrier<PIPE_ALL>();
            WritePoly(kMldsaFlowMatrixPoly + task, polynomial);
            AscendC::PipeBarrier<PIPE_ALL>();
            if (tiling_.profile != 0)
                status_.SetValue(
                    16 + owner,
                    status_.GetValue(16 + owner) + static_cast<int32_t>(AscendC::GetSystemCycle() - taskStart));
        } else if (task < matrixTasks + secretTasks) {
            PrepareSignSecretTask(task - matrixTasks, polynomial);
            if (tiling_.profile != 0)
                status_.SetValue(
                    32 + owner,
                    status_.GetValue(32 + owner) + static_cast<int32_t>(AscendC::GetSystemCycle() - taskStart));
        } else {
            PrepareSignHashes(seed);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(workspaceBytes_[kMldsaFlowSharedSeedOffset], seed, 256);
            AscendC::PipeBarrier<PIPE_ALL>();
            if (tiling_.profile != 0)
                status_.SetValue(
                    48 + owner,
                    status_.GetValue(48 + owner) + static_cast<int32_t>(AscendC::GetSystemCycle() - taskStart));
        }
    }
    if (tiling_.profile != 0) {
        status_.SetValue(64 + owner, static_cast<int32_t>(AscendC::GetSystemCycle() - wholeStart));
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}
__aicore__ inline void SampleY(
    uint16_t nonce, AscendC::LocalTensor<int32_t> polynomial, AscendC::LocalTensor<uint8_t> seed,
    AscendC::LocalTensor<uint8_t> packed)
{
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    if (ArithmeticFlag(2048)) {
        ClearHashInput(66);
        auto input = hashInputBuf_.Get<uint8_t>();
        AscendC::DataCopy(input, seed[192], 64);
        AscendC::PipeBarrier<PIPE_ALL>();
        input.ReinterpretCast<uint16_t>().SetValue(32, nonce);
        HashLocalPadded(66, packed, 0, tiling_.zPackedBytes);
    } else
#endif
    {
        KeccakLane state[25];
        ClearState(state);
        uint32_t position = 0;
        AbsorbLocal(state, position, seed, 192, 64, kShake256Rate);
        Absorb(state, position, static_cast<uint8_t>(nonce), kShake256Rate);
        Absorb(state, position, static_cast<uint8_t>(nonce >> 8), kShake256Rate);
        SqueezeLocal(state, position, kShake256Rate, packed, 0, tiling_.zPackedBytes);
    }
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    if (ArithmeticFlag(512)) {
        auto maximum = scratchBuf_.Get<int32_t>();
        AscendC::PipeBarrier<PIPE_ALL>();
        MlDsaUnpackVF(
            (__ubuf__ int32_t*)polynomial.GetPhyAddr(), (__ubuf__ uint32_t*)packed.GetPhyAddr(),
            (__ubuf__ int32_t*)maximum.GetPhyAddr(), tiling_.zPackedBytes == 576 ? 18 : 20);
        AscendC::PipeBarrier<PIPE_ALL>();
        return;
    }
#endif
    if (tiling_.zPackedBytes == 576)
        DecodeSampleY18(polynomial, packed);
    else
        DecodeSampleY20(polynomial, packed);
}

/** SampleY 的 18-bit 解码。 */
__aicore__ inline void DecodeSampleY18(AscendC::LocalTensor<int32_t> polynomial, AscendC::LocalTensor<uint8_t> packed)
{
    for (int32_t group = 0; group < 64; ++group) {
        const int32_t base = group * 9;
        uint32_t value0 = packed.GetValue(base);
        value0 |= static_cast<uint32_t>(packed.GetValue(base + 1)) << 8;
        value0 |= static_cast<uint32_t>(packed.GetValue(base + 2)) << 16;
        value0 &= 0x3ffffU;
        uint32_t value1 = packed.GetValue(base + 2) >> 2;
        value1 |= static_cast<uint32_t>(packed.GetValue(base + 3)) << 6;
        value1 |= static_cast<uint32_t>(packed.GetValue(base + 4)) << 14;
        value1 &= 0x3ffffU;
        uint32_t value2 = packed.GetValue(base + 4) >> 4;
        value2 |= static_cast<uint32_t>(packed.GetValue(base + 5)) << 4;
        value2 |= static_cast<uint32_t>(packed.GetValue(base + 6)) << 12;
        value2 &= 0x3ffffU;
        uint32_t value3 = packed.GetValue(base + 6) >> 6;
        value3 |= static_cast<uint32_t>(packed.GetValue(base + 7)) << 2;
        value3 |= static_cast<uint32_t>(packed.GetValue(base + 8)) << 10;
        value3 &= 0x3ffffU;
        polynomial.SetValue(group * 4, tiling_.gamma1 - static_cast<int32_t>(value0));
        polynomial.SetValue(group * 4 + 1, tiling_.gamma1 - static_cast<int32_t>(value1));
        polynomial.SetValue(group * 4 + 2, tiling_.gamma1 - static_cast<int32_t>(value2));
        polynomial.SetValue(group * 4 + 3, tiling_.gamma1 - static_cast<int32_t>(value3));
    }
}

/** SampleY 的 20-bit 解码。 */
__aicore__ inline void DecodeSampleY20(AscendC::LocalTensor<int32_t> polynomial, AscendC::LocalTensor<uint8_t> packed)
{
    for (int32_t group = 0; group < 128; ++group) {
        const int32_t base = group * 5;
        uint32_t value0 = packed.GetValue(base);
        value0 |= static_cast<uint32_t>(packed.GetValue(base + 1)) << 8;
        value0 |= static_cast<uint32_t>(packed.GetValue(base + 2)) << 16;
        value0 &= 0xfffffU;
        uint32_t value1 = packed.GetValue(base + 2) >> 4;
        value1 |= static_cast<uint32_t>(packed.GetValue(base + 3)) << 4;
        value1 |= static_cast<uint32_t>(packed.GetValue(base + 4)) << 12;
        polynomial.SetValue(group * 2, tiling_.gamma1 - static_cast<int32_t>(value0));
        polynomial.SetValue(group * 2 + 1, tiling_.gamma1 - static_cast<int32_t>(value1));
    }
}
__aicore__ inline bool MakeHint(int32_t low, int32_t high)
{
    return low > tiling_.gamma2 || low < -tiling_.gamma2 || (low == -tiling_.gamma2 && high != 0);
}
__aicore__ inline void PublishStatus(int32_t result, int32_t attempts)
{
    if (tiling_.profile != 0) {
        status_.SetValue(0, result);
        status_.SetValue(1, attempts);
        AscendC::PipeBarrier<PIPE_ALL>();
        return;
    }
    auto values = packedBuf_.Get<int32_t>();
    AscendC::Duplicate(values, 0, 8);
    AscendC::PipeBarrier<PIPE_ALL>();
    values.SetValue(0, result);
    values.SetValue(1, attempts);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopy(status_, values, 8);
    AscendC::PipeBarrier<PIPE_ALL>();
}
__aicore__ inline int64_t SignProfileStart() const { return tiling_.profile != 0 ? AscendC::GetSystemCycle() : 0; }
__aicore__ inline void AccumulateSignProfile(int32_t& accumulator, int64_t startCycle)
{
    if (tiling_.profile == 0)
        return;
    if (AscendC::GetBlockIdx() == 0)
        accumulator += static_cast<int32_t>(AscendC::GetSystemCycle() - startCycle);
    // Profiling must not let the non-owner AIVs start the next stage while
    // AIV0 is still recording this stage's cycle count.  Accumulation stays
    // local until the successful/terminal exit, where one aligned MTE copy
    // publishes every counter.  This avoids unreliable scalar GM stores on
    // C310.  The extra barrier exists only when tiling.profile != 0.
    SignTeamBarrier();
}
__aicore__ inline void FinishSignProfile(
    int64_t startCycle, int32_t result, int32_t attempts, int32_t expandMaskCycles, int32_t matrixCycles,
    int32_t challengeCycles, int32_t responseCycles, int32_t hintCycles, int32_t packCycles)
{
    if (tiling_.profile == 0 || AscendC::GetBlockIdx() != 0)
        return;
    auto values = packedBuf_.Get<int32_t>();
    AscendC::Duplicate(values, 0, 16);
    values.SetValue(0, result);
    values.SetValue(1, attempts);
    values.SetValue(2, static_cast<int32_t>(AscendC::GetSystemCycle() - startCycle));
    values.SetValue(3, expandMaskCycles);
    values.SetValue(4, matrixCycles);
    values.SetValue(5, challengeCycles);
    values.SetValue(6, responseCycles);
    values.SetValue(7, hintCycles);
    values.SetValue(8, packCycles);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopy(status_, values, 16);
    AscendC::PipeBarrier<PIPE_ALL>();
}
__aicore__ inline int32_t SignWorkerCount() const
{
    return tiling_.coreCount < kMldsaFlowMaximumSignWorkers ? tiling_.coreCount : kMldsaFlowMaximumSignWorkers;
}
__aicore__ inline void SignTeamBarrier()
{
    // Each AIV owns one 32-byte slot. A peer may already be in the next
    // round when we poll, so compare every epoch with >=, never a sum or
    // an exact first-round total. Workspace is cleared before each launch.
    const int32_t workers = SignWorkerCount();
    const int32_t owner = static_cast<int32_t>(AscendC::GetBlockIdx());
    const int32_t epoch = ++signBarrierEpoch_;
    auto sync = workspace_[kMldsaFlowSyncOffset / static_cast<int32_t>(sizeof(int32_t))];
    auto values = packedBuf_.Get<int32_t>();
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::Duplicate(values, 0, 8);
    AscendC::PipeBarrier<PIPE_ALL>();
    values.SetValue(0, epoch);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopy(sync[owner * 8], values, 8);
    AscendC::PipeBarrier<PIPE_ALL>();
    bool ready = false;
    while (!ready) {
        AscendC::DataCopy(values, sync, workers * 8);
        AscendC::PipeBarrier<PIPE_ALL>();
        ready = true;
        for (int32_t peer = 0; peer < workers; ++peer) {
            if (values.GetValue(peer * 8) < epoch) {
                ready = false;
                break;
            }
        }
    }
}
__aicore__ inline void PublishSignFlag(int32_t task, int32_t value)
{
    auto values = packedBuf_.Get<int32_t>();
    AscendC::Duplicate(values, 0, 8);
    values.SetValue(0, value);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopy(
        workspace_[(kMldsaFlowFlagOffset + task * 32) / static_cast<int32_t>(sizeof(int32_t))], values, 8);
    AscendC::PipeBarrier<PIPE_ALL>();
}
__aicore__ inline void LoadSignFlags(int32_t taskCount)
{
    auto values = packedBuf_.Get<int32_t>();
    AscendC::DataCopy(values, workspace_[kMldsaFlowFlagOffset / static_cast<int32_t>(sizeof(int32_t))], taskCount * 8);
    AscendC::PipeBarrier<PIPE_ALL>();
}
__aicore__ inline int32_t LoadedSignFlag(int32_t task) { return packedBuf_.Get<int32_t>().GetValue(task * 8); }
__aicore__ inline void PublishSignControl(int32_t value)
{
    auto values = packedBuf_.Get<int32_t>();
    AscendC::Duplicate(values, 0, 8);
    values.SetValue(0, value);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopy(workspace_[kMldsaFlowControlOffset / static_cast<int32_t>(sizeof(int32_t))], values, 8);
    AscendC::PipeBarrier<PIPE_ALL>();
}
__aicore__ inline int32_t ReadSignControl()
{
    auto values = packedBuf_.Get<int32_t>();
    AscendC::DataCopy(values, workspace_[kMldsaFlowControlOffset / static_cast<int32_t>(sizeof(int32_t))], 8);
    AscendC::PipeBarrier<PIPE_ALL>();
    return values.GetValue(0);
}
__aicore__ inline void SignSyncProbe()
{
    const int32_t owner = static_cast<int32_t>(AscendC::GetBlockIdx());
    const int32_t workers = SignWorkerCount();
    PublishSignFlag(owner, owner + 1);
    SignTeamBarrier();

    if (owner == 0) {
        int32_t sum = 0;
        LoadSignFlags(workers);
        for (int32_t task = 0; task < workers; ++task)
            sum += LoadedSignFlag(task);
        PublishSignControl(sum == (workers * (workers + 1)) / 2 ? 0 : -2);
    }
    SignTeamBarrier();
    const int32_t result = ReadSignControl();
    SignTeamBarrier();
    if (owner == 0)
        PublishStatus(result, workers);
    SignTeamBarrier();
}
__aicore__ inline void ComputeSignYTask(int32_t column, uint16_t kappa, AscendC::LocalTensor<uint8_t> seed)
{
    auto data = dataBuf_.Get<int32_t>();
    auto packed = packedBuf_.Get<uint8_t>();
    SampleY(static_cast<uint16_t>(kappa + column), data, seed, packed);
    AscendC::PipeBarrier<PIPE_ALL>();
    WritePoly(kMldsaFlowYPoly + column, data);
    AscendC::PipeBarrier<PIPE_ALL>();
    Forward(data);
    WritePoly(kMldsaFlowYHatPoly + column, data);
    AscendC::PipeBarrier<PIPE_ALL>();
}
__aicore__ inline void ComputeSignMatrixRow(int32_t row)
{
    auto data = dataBuf_.Get<int32_t>();
    auto rhs = rhsBuf_.Get<int32_t>();
    auto accumulator = accumulatorBuf_.Get<int32_t>();
    auto product = productBuf_.Get<int32_t>();
    auto scratch = scratchBuf_.Get<int32_t>();
    auto term = termBuf_.Get<int32_t>();
    auto packed = packedBuf_.Get<uint8_t>();

    AscendC::Duplicate(accumulator, 0, kPolynomialDegree);
    for (int32_t column = 0; column < tiling_.l; ++column) {
        ReadPoly(data, kMldsaFlowMatrixPoly + row * tiling_.l + column);
        ReadPoly(rhs, kMldsaFlowYHatPoly + column);
        AscendC::PipeBarrier<PIPE_ALL>();
        Multiply(product, data, rhs);
        AddMod(accumulator, accumulator, product, scratch, term, kQ, kPolynomialDegree);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    Inverse(accumulator);
    CanonicalizeSigned(accumulator, scratch, term, kQ, kPolynomialDegree);
    AscendC::PipeBarrier<PIPE_ALL>();
    SplitPolynomial(accumulator, data, rhs);
    WritePoly(kMldsaFlowW1Poly + row, rhs);
    WritePoly(kMldsaFlowW0Poly + row, data);
    AscendC::PipeBarrier<PIPE_ALL>();
    PackW1(row, rhs, packed);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopy(
        workspaceBytes_[kMldsaFlowPackedW1Offset + row * tiling_.w1PackedBytes], packed[row * tiling_.w1PackedBytes],
        tiling_.w1PackedBytes);
    AscendC::PipeBarrier<PIPE_ALL>();
}
