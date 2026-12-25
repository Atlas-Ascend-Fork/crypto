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

__aicore__ inline void ComputeSignResponseTask(int32_t task)
{
    auto data = dataBuf_.Get<int32_t>();
    auto rhs = rhsBuf_.Get<int32_t>();
    auto accumulator = accumulatorBuf_.Get<int32_t>();
    auto product = productBuf_.Get<int32_t>();
    const bool isS1 = task < tiling_.l;
    const bool isS2 = !isS1 && task < tiling_.l + tiling_.k;
    const int32_t row = isS1 ? task : (isS2 ? task - tiling_.l : task - tiling_.l - tiling_.k);
    const int32_t source = isS1 ? kMldsaFlowS1Poly + row : isS2 ? kMldsaFlowS2Poly + row : kMldsaFlowT0Poly + row;
    ReadPoly(data, source);
    ReadPoly(rhs, kMldsaFlowCpPoly);
    AscendC::PipeBarrier<PIPE_ALL>();
    Multiply(product, data, rhs);
    AscendC::Muls(data, product, 1, kPolynomialDegree);
    Inverse(data);
    AscendC::PipeBarrier<PIPE_ALL>();

    bool invalid = false;
    if (isS1)
        invalid = ApplySignS1Response(row, data, accumulator);
    else if (isS2)
        invalid = ApplySignS2Response(row, data, accumulator);
    else
        invalid = ApplySignT0Response(row, data);
    AscendC::PipeBarrier<PIPE_ALL>();
    PublishSignFlag(task, invalid ? 1 : 0);
}

/** 并行 Sign：z = y + c*s1 并检查 ||z||。 */
__aicore__ inline bool ApplySignS1Response(
    int32_t row, AscendC::LocalTensor<int32_t> data, AscendC::LocalTensor<int32_t> accumulator)
{
    bool invalid = false;
    ReadPoly(accumulator, kMldsaFlowYPoly + row);
    AscendC::PipeBarrier<PIPE_ALL>();
    for (int32_t i = 0; i < kPolynomialDegree; ++i) {
        const int32_t value = ReduceSigned(accumulator.GetValue(i) + ReduceSigned(data.GetValue(i)));
        accumulator.SetValue(i, value);
        if (NormFails(value, tiling_.gamma1 - tiling_.beta))
            invalid = true;
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    WritePoly(kMldsaFlowYPoly + row, accumulator);
    return invalid;
}

/** 并行 Sign：r0 = w0 - c*s2 并检查范数。 */
__aicore__ inline bool ApplySignS2Response(
    int32_t row, AscendC::LocalTensor<int32_t> data, AscendC::LocalTensor<int32_t> accumulator)
{
    bool invalid = false;
    ReadPoly(accumulator, kMldsaFlowW0Poly + row);
    AscendC::PipeBarrier<PIPE_ALL>();
    for (int32_t i = 0; i < kPolynomialDegree; ++i) {
        const int32_t value = ReduceSigned(accumulator.GetValue(i) - ReduceSigned(data.GetValue(i)));
        accumulator.SetValue(i, value);
        if (NormFails(value, tiling_.gamma2 - tiling_.beta))
            invalid = true;
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    WritePoly(kMldsaFlowW0Poly + row, accumulator);
    return invalid;
}

/** 并行 Sign：检查 c*t0 范数。 */
__aicore__ inline bool ApplySignT0Response(int32_t row, AscendC::LocalTensor<int32_t> data)
{
    bool invalid = false;
    for (int32_t i = 0; i < kPolynomialDegree; ++i) {
        const int32_t value = ReduceSigned(data.GetValue(i));
        data.SetValue(i, value);
        if (NormFails(value, tiling_.gamma2))
            invalid = true;
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    WritePoly(kMldsaFlowCt0Poly + row, data);
    return invalid;
}
__aicore__ inline void ComputeSignHintRow(int32_t row)
{
    auto low = accumulatorBuf_.Get<int32_t>();
    auto correction = dataBuf_.Get<int32_t>();
    auto high = rhsBuf_.Get<int32_t>();
    ReadPoly(low, kMldsaFlowW0Poly + row);
    ReadPoly(correction, kMldsaFlowCt0Poly + row);
    ReadPoly(high, kMldsaFlowW1Poly + row);
    AscendC::PipeBarrier<PIPE_ALL>();
    int32_t hintCount = 0;
    for (int32_t i = 0; i < kPolynomialDegree; ++i) {
        const int32_t value = ReduceSigned(low.GetValue(i) + correction.GetValue(i));
        low.SetValue(i, value);
        const int32_t hint = MakeHint(value, high.GetValue(i)) ? 1 : 0;
        correction.SetValue(i, hint);
        hintCount += hint;
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    WritePoly(kMldsaFlowW0Poly + row, low);
    WritePoly(kMldsaFlowCt0Poly + row, correction);
    AscendC::PipeBarrier<PIPE_ALL>();
    PublishSignFlag(row, hintCount);
}
__aicore__ inline void PackSignHintsParallelResult()
{
    auto hints = dataBuf_.Get<int32_t>();
    auto packed = packedBuf_.Get<uint8_t>();
    for (int32_t i = 0; i < 96; ++i)
        packed.SetValue(i, 0);
    int32_t output = 0;
    for (int32_t row = 0; row < tiling_.k; ++row) {
        ReadPoly(hints, kMldsaFlowCt0Poly + row);
        AscendC::PipeBarrier<PIPE_ALL>();
        for (int32_t i = 0; i < kPolynomialDegree; ++i)
            if (hints.GetValue(i) != 0)
                packed.SetValue(output++, static_cast<uint8_t>(i));
        packed.SetValue(tiling_.omega + row, static_cast<uint8_t>(output));
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    const int32_t hintOffset = tiling_.ctildeBytes + tiling_.l * tiling_.zPackedBytes;
    const int32_t hintCopyBytes = ((tiling_.omega + tiling_.k + 31) / 32) * 32;
    AscendC::DataCopy(signature_[hintOffset], packed, hintCopyBytes);
    AscendC::PipeBarrier<PIPE_ALL>();
}
/** 并行 Sign：owner0 生成挑战并写入 cp。 */
__aicore__ inline void ParallelSignChallenge(
    int32_t owner, AscendC::LocalTensor<uint8_t> seed, AscendC::LocalTensor<uint8_t> packed,
    AscendC::LocalTensor<int32_t> data)
{
    if (owner == 0) {
        AscendC::DataCopy(packed, workspaceBytes_[kMldsaFlowPackedW1Offset], tiling_.k * tiling_.w1PackedBytes);
        AscendC::PipeBarrier<PIPE_ALL>();
        HashSignChallenge(seed, packed);
        SampleChallenge(data, seed, 256);
        Forward(data);
        WritePoly(kMldsaFlowCpPoly, data);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    SignTeamBarrier();
}

/** 并行 Sign：汇总响应拒绝标志。 */
__aicore__ inline void ParallelSignReduceResponse(int32_t owner, int32_t relativeAttempt, int32_t responseTasks)
{
    if (owner == 0) {
        int32_t invalid = 0;
        int32_t rejectionMask = 0;
        LoadSignFlags(responseTasks);
        for (int32_t task = 0; task < responseTasks; ++task) {
            const int32_t rejected = LoadedSignFlag(task);
            invalid |= rejected;
            if (rejected != 0)
                rejectionMask |= 1 << task;
        }
        if (tiling_.profile != 0 && relativeAttempt < 8)
            status_.SetValue(80 + relativeAttempt, rejectionMask);
        PublishSignControl(invalid != 0 ? 1 : 0);
    }
    SignTeamBarrier();
}

/** 并行 Sign：汇总 hint 计数。 */
__aicore__ inline void ParallelSignReduceHints(int32_t owner, int32_t relativeAttempt)
{
    if (owner == 0) {
        int32_t hintCount = 0;
        LoadSignFlags(tiling_.k);
        for (int32_t row = 0; row < tiling_.k; ++row)
            hintCount += LoadedSignFlag(row);
        if (tiling_.profile != 0 && relativeAttempt < 8)
            status_.SetValue(80 + relativeAttempt, status_.GetValue(80 + relativeAttempt) | (hintCount << 16));
        PublishSignControl(hintCount > tiling_.omega ? 1 : 0);
    }
    SignTeamBarrier();
}

/** 并行 Sign：写出 c-tilde、z 与 hint。 */
__aicore__ inline void ParallelSignPack(
    int32_t owner, int32_t workers, int32_t attempt, AscendC::LocalTensor<uint8_t> seed,
    AscendC::LocalTensor<uint8_t> packed, AscendC::LocalTensor<int32_t> data)
{
    if (owner == 0) {
        const int32_t challengeCopyBytes = ((tiling_.ctildeBytes + 31) / 32) * 32;
        for (int32_t i = tiling_.ctildeBytes; i < challengeCopyBytes; ++i)
            seed.SetValue(256 + i, 0);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(signature_, seed[256], challengeCopyBytes);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    SignTeamBarrier();
    for (int32_t task = owner; task < tiling_.l; task += workers) {
        ReadPoly(data, kMldsaFlowYPoly + task);
        AscendC::PipeBarrier<PIPE_ALL>();
        PackZ(task, data, packed);
    }
    SignTeamBarrier();
    if (owner == 0) {
        PackSignHintsParallelResult();
        if (tiling_.profile == 0)
            PublishStatus(0, attempt + 1);
    }
    SignTeamBarrier();
}

/** 并行 Sign：采样 y 并计算矩阵行。 */
__aicore__ inline void ParallelSignExpandAndMatrix(
    int32_t owner, int32_t workers, uint16_t kappa, AscendC::LocalTensor<uint8_t> seed, int32_t& expandMaskCycles,
    int32_t& matrixCycles)
{
    int64_t stageStart = SignProfileStart();
    for (int32_t task = owner; task < tiling_.l; task += workers)
        ComputeSignYTask(task, kappa, seed);
    SignTeamBarrier();
    AccumulateSignProfile(expandMaskCycles, stageStart);
    stageStart = SignProfileStart();
    for (int32_t task = owner; task < tiling_.k; task += workers)
        ComputeSignMatrixRow(task);
    SignTeamBarrier();
    AccumulateSignProfile(matrixCycles, stageStart);
}

/** 并行 Sign 的一次尝试；成功打包返回 true。 */
__aicore__ inline bool ParallelSignAttempt(
    int32_t owner, int32_t workers, int32_t attempt, AscendC::LocalTensor<uint8_t> seed,
    AscendC::LocalTensor<uint8_t> packed, AscendC::LocalTensor<int32_t> data, int32_t& expandMaskCycles,
    int32_t& matrixCycles, int32_t& challengeCycles, int32_t& responseCycles, int32_t& hintCycles, int32_t& packCycles)
{
    const int32_t relativeAttempt = attempt - tiling_.startAttempt;
    const uint16_t kappa = static_cast<uint16_t>(attempt * tiling_.l);
    ParallelSignExpandAndMatrix(owner, workers, kappa, seed, expandMaskCycles, matrixCycles);
    int64_t stageStart = SignProfileStart();
    ParallelSignChallenge(owner, seed, packed, data);
    AccumulateSignProfile(challengeCycles, stageStart);

    stageStart = SignProfileStart();
    const int32_t responseTasks = tiling_.l + 2 * tiling_.k;
    for (int32_t task = owner; task < responseTasks; task += workers)
        ComputeSignResponseTask(task);
    SignTeamBarrier();
    ParallelSignReduceResponse(owner, relativeAttempt, responseTasks);
    AccumulateSignProfile(responseCycles, stageStart);
    if (ReadSignControl() != 0)
        return false;

    stageStart = SignProfileStart();
    for (int32_t task = owner; task < tiling_.k; task += workers)
        ComputeSignHintRow(task);
    SignTeamBarrier();
    ParallelSignReduceHints(owner, relativeAttempt);
    AccumulateSignProfile(hintCycles, stageStart);
    if (ReadSignControl() != 0)
        return false;

    stageStart = SignProfileStart();
    ParallelSignPack(owner, workers, attempt, seed, packed, data);
    AccumulateSignProfile(packCycles, stageStart);
    return true;
}

__aicore__ inline void ParallelSign()
{
    const int32_t owner = static_cast<int32_t>(AscendC::GetBlockIdx());
    const int32_t workers = SignWorkerCount();
    const int64_t wholeStart = SignProfileStart();
    int32_t expandMaskCycles = 0;
    int32_t matrixCycles = 0;
    int32_t challengeCycles = 0;
    int32_t responseCycles = 0;
    int32_t hintCycles = 0;
    int32_t packCycles = 0;
    auto seed = seedBuf_.Get<uint8_t>();
    auto packed = packedBuf_.Get<uint8_t>();
    auto data = dataBuf_.Get<int32_t>();
    AscendC::DataCopy(seed, workspaceBytes_[kMldsaFlowSharedSeedOffset], 256);
    AscendC::PipeBarrier<PIPE_ALL>();

    const int32_t endAttempt = tiling_.startAttempt + tiling_.maxAttempts;
    for (int32_t attempt = tiling_.startAttempt; attempt < endAttempt; ++attempt) {
        if (ParallelSignAttempt(
                owner, workers, attempt, seed, packed, data, expandMaskCycles, matrixCycles, challengeCycles,
                responseCycles, hintCycles, packCycles)) {
            FinishSignProfile(
                wholeStart, 0, attempt + 1, expandMaskCycles, matrixCycles, challengeCycles, responseCycles, hintCycles,
                packCycles);
            return;
        }
    }

    if (owner == 0 && tiling_.profile == 0)
        PublishStatus(-1, tiling_.maxAttempts);
    FinishSignProfile(
        wholeStart, -1, tiling_.maxAttempts, expandMaskCycles, matrixCycles, challengeCycles, responseCycles,
        hintCycles, packCycles);
    SignTeamBarrier();
}
__aicore__ inline bool ResponseNorm(
    AscendC::LocalTensor<int32_t> accumulator, AscendC::LocalTensor<int32_t> correction, int32_t bound, uint32_t mode)
{
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    auto maximum = scratchBuf_.Get<int32_t>();
    MlDsaResponseNormVF(
        (__ubuf__ int32_t*)accumulator.GetPhyAddr(), (__ubuf__ int32_t*)correction.GetPhyAddr(),
        (__ubuf__ int32_t*)maximum.GetPhyAddr(), mode);
    AscendC::PipeBarrier<PIPE_ALL>();
    return maximum.GetValue(0) >= bound;
#else
    return false;
#endif
}
__aicore__ inline void Sign()
{
    auto seed = seedBuf_.Get<uint8_t>();
    auto packed = packedBuf_.Get<uint8_t>();
    auto data = dataBuf_.Get<int32_t>();
    auto rhs = rhsBuf_.Get<int32_t>();
    auto accumulator = accumulatorBuf_.Get<int32_t>();
    auto product = productBuf_.Get<int32_t>();
    auto scratch = scratchBuf_.Get<int32_t>();
    auto term = termBuf_.Get<int32_t>();

    PrepareSignHashes(seed);
    LoadSignSecrets();
    for (int32_t attempt = 0; attempt < tiling_.maxAttempts; ++attempt) {
        const uint16_t kappa = static_cast<uint16_t>(attempt * tiling_.l);
        if (TrySignCandidate(kappa, seed, packed, data, rhs, accumulator, product, scratch, term)) {
            PublishStatus(0, attempt + 1);
            return;
        }
    }
    PublishStatus(-1, tiling_.maxAttempts);
}
