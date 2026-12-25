/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * Sign TU 与 Verify TU 共用的 MlDsaFlowKernel 方法。
 * 由 mldsa_flow.cpp / mldsa_flow_v3.cpp 在 class 体内包含，避免两份翻译单元复制同一实现。
 */
#pragma once

/** 将一组 4 个 z 系数按 18-bit 打包进 9 字节；顺序与 FIPS 204 BitPack 一致。 */
__aicore__ inline void PackZ18Group(
    int32_t group, AscendC::LocalTensor<int32_t> polynomial, AscendC::LocalTensor<uint8_t> packed)
{
    const uint32_t t0 = static_cast<uint32_t>(tiling_.gamma1 - polynomial.GetValue(group * 4));
    const uint32_t t1 = static_cast<uint32_t>(tiling_.gamma1 - polynomial.GetValue(group * 4 + 1));
    const uint32_t t2 = static_cast<uint32_t>(tiling_.gamma1 - polynomial.GetValue(group * 4 + 2));
    const uint32_t t3 = static_cast<uint32_t>(tiling_.gamma1 - polynomial.GetValue(group * 4 + 3));
    const int32_t base = group * 9;
    packed.SetValue(base, static_cast<uint8_t>(t0));
    packed.SetValue(base + 1, static_cast<uint8_t>(t0 >> 8));
    packed.SetValue(base + 2, static_cast<uint8_t>((t0 >> 16) | (t1 << 2)));
    packed.SetValue(base + 3, static_cast<uint8_t>(t1 >> 6));
    packed.SetValue(base + 4, static_cast<uint8_t>((t1 >> 14) | (t2 << 4)));
    packed.SetValue(base + 5, static_cast<uint8_t>(t2 >> 4));
    packed.SetValue(base + 6, static_cast<uint8_t>((t2 >> 12) | (t3 << 6)));
    packed.SetValue(base + 7, static_cast<uint8_t>(t3 >> 2));
    packed.SetValue(base + 8, static_cast<uint8_t>(t3 >> 10));
}

/** 将一组 2 个 z 系数按 20-bit 打包进 5 字节。 */
__aicore__ inline void PackZ20Group(
    int32_t group, AscendC::LocalTensor<int32_t> polynomial, AscendC::LocalTensor<uint8_t> packed)
{
    const uint32_t t0 = static_cast<uint32_t>(tiling_.gamma1 - polynomial.GetValue(group * 2));
    const uint32_t t1 = static_cast<uint32_t>(tiling_.gamma1 - polynomial.GetValue(group * 2 + 1));
    const int32_t base = group * 5;
    packed.SetValue(base, static_cast<uint8_t>(t0));
    packed.SetValue(base + 1, static_cast<uint8_t>(t0 >> 8));
    packed.SetValue(base + 2, static_cast<uint8_t>((t0 >> 16) | (t1 << 4)));
    packed.SetValue(base + 3, static_cast<uint8_t>(t1 >> 4));
    packed.SetValue(base + 4, static_cast<uint8_t>(t1 >> 12));
}

/** 标量路径：按 zPackedBytes 选择 18/20-bit 打包整多项式。 */
__aicore__ inline void PackZScalar(AscendC::LocalTensor<int32_t> polynomial, AscendC::LocalTensor<uint8_t> packed)
{
    if (tiling_.zPackedBytes == 576) {
        for (int32_t group = 0; group < 64; ++group)
            PackZ18Group(group, polynomial, packed);
    } else {
        for (int32_t group = 0; group < 128; ++group)
            PackZ20Group(group, polynomial, packed);
    }
}

/** 写出对齐后的 c-tilde，再逐行 PackZ。 */
__aicore__ inline void WriteCtildeAndZRows(
    AscendC::LocalTensor<uint8_t> seed, AscendC::LocalTensor<uint8_t> packed, AscendC::LocalTensor<int32_t> data)
{
    const int32_t challengeCopyBytes = ((tiling_.ctildeBytes + 31) / 32) * 32;
    for (int32_t i = tiling_.ctildeBytes; i < challengeCopyBytes; ++i)
        seed.SetValue(256 + i, 0);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopy(signature_, seed[256], challengeCopyBytes);
    AscendC::PipeBarrier<PIPE_ALL>();
    for (int32_t row = 0; row < tiling_.l; ++row) {
        ReadPoly(data, kMldsaFlowYPoly + row);
        AscendC::PipeBarrier<PIPE_ALL>();
        PackZ(row, data, packed);
    }
}

/** 标量扫描全部 hint，返回置位个数。 */
__aicore__ inline int32_t CountHintsScalar(AscendC::LocalTensor<int32_t> data, AscendC::LocalTensor<int32_t> rhs)
{
    int32_t hintCount = 0;
    for (int32_t row = 0; row < tiling_.k; ++row) {
        ReadPoly(data, kMldsaFlowW0Poly + row);
        ReadPoly(rhs, kMldsaFlowW1Poly + row);
        AscendC::PipeBarrier<PIPE_ALL>();
        for (int32_t i = 0; i < kPolynomialDegree; ++i)
            if (MakeHint(data.GetValue(i), rhs.GetValue(i)))
                ++hintCount;
    }
    return hintCount;
}

/** 标量按行收集 hint 下标，并写入每行累计计数。 */
__aicore__ inline void WriteHintsScalar(
    AscendC::LocalTensor<uint8_t> packed, AscendC::LocalTensor<int32_t> data, AscendC::LocalTensor<int32_t> rhs)
{
    int32_t output = 0;
    for (int32_t row = 0; row < tiling_.k; ++row) {
        ReadPoly(data, kMldsaFlowW0Poly + row);
        ReadPoly(rhs, kMldsaFlowW1Poly + row);
        AscendC::PipeBarrier<PIPE_ALL>();
        for (int32_t i = 0; i < kPolynomialDegree; ++i) {
            if (MakeHint(data.GetValue(i), rhs.GetValue(i)))
                packed.SetValue(output++, static_cast<uint8_t>(i));
        }
        packed.SetValue(tiling_.omega + row, static_cast<uint8_t>(output));
    }
}

/** 将 hint 缓冲 DMA 到签名尾部。 */
__aicore__ inline void CopyHintsToSignature(AscendC::LocalTensor<uint8_t> packed)
{
    AscendC::PipeBarrier<PIPE_ALL>();
    const int32_t hintOffset = tiling_.ctildeBytes + tiling_.l * tiling_.zPackedBytes;
    const int32_t hintCopyBytes = ((tiling_.omega + tiling_.k + 31) / 32) * 32;
    AscendC::DataCopy(signature_[hintOffset], packed, hintCopyBytes);
    AscendC::PipeBarrier<PIPE_ALL>();
}

/** 剩余列逐个 SampleY，并写出 y 与 NTT(y)。 */
__aicore__ inline void ExpandYSerial(
    uint16_t kappa, int32_t column, AscendC::LocalTensor<uint8_t> seed, AscendC::LocalTensor<uint8_t> packed,
    AscendC::LocalTensor<int32_t> data)
{
    for (; column < tiling_.l; ++column) {
        SampleY(static_cast<uint16_t>(kappa + column), data, seed, packed);
        AscendC::PipeBarrier<PIPE_ALL>();
        WritePoly(kMldsaFlowYPoly + column, data);
        AscendC::PipeBarrier<PIPE_ALL>();
        Forward(data);
        WritePoly(kMldsaFlowYHatPoly + column, data);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

/** 稀疏响应与范数门；任一多项式超界则拒绝。 */
__aicore__ inline bool ResponseRejected()
{
    for (int row = 0; row < tiling_.l; ++row)
        if (SparseResponse(kMldsaFlowS1Poly + row, kMldsaFlowYPoly + row, tiling_.gamma1 - tiling_.beta, 0))
            return true;
    for (int row = 0; row < tiling_.k; ++row) {
        if (SparseResponse(kMldsaFlowS2Poly + row, kMldsaFlowW0Poly + row, tiling_.gamma2 - tiling_.beta, 1))
            return true;
        if (SparseResponse(kMldsaFlowT0Poly + row, kMldsaFlowW0Poly + row, tiling_.gamma2, 2))
            return true;
    }
    return false;
}

/** Verify：解包全部 z 行，并按需做正向 NTT。 */
__aicore__ inline int32_t VerifyUnpackZRows(AscendC::LocalTensor<int32_t> data, AscendC::LocalTensor<uint8_t> packed)
{
    int32_t rejected = 0;
    for (int32_t row = 0; row < tiling_.l; ++row) {
        if (UnpackZ(row, data, packed))
            rejected = 1;
        if (ArithmeticFlag(32768))
            continue;
        Forward(data);
        AscendC::PipeBarrier<PIPE_ALL>();
        WritePoly(kMldsaFlowYPoly + row, data);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    return rejected;
}

/** 标量路径：一行 A*z 点积累加。lhsPoly 为 y 或 y_hat 的起始槽。 */
__aicore__ inline void VerifyDotAzSerial(
    int32_t row, int32_t lhsPoly, AscendC::LocalTensor<int32_t> data, AscendC::LocalTensor<int32_t> rhs,
    AscendC::LocalTensor<int32_t> accumulator, AscendC::LocalTensor<int32_t> product,
    AscendC::LocalTensor<int32_t> scratch, AscendC::LocalTensor<int32_t> term)
{
    AscendC::Duplicate(accumulator, 0, kPolynomialDegree);
    for (int32_t column = 0; column < tiling_.l; ++column) {
        ReadPoly(data, kMldsaFlowMatrixPoly + row * tiling_.l + column);
        ReadPoly(rhs, lhsPoly + column);
        AscendC::PipeBarrier<PIPE_ALL>();
        Multiply(product, data, rhs);
        AddMod(accumulator, accumulator, product, scratch, term, kQ, kPolynomialDegree);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

/** Verify：减去 c*t1 后逆变换并规范化。 */
__aicore__ inline void VerifySubtractT1(
    int32_t row, AscendC::LocalTensor<int32_t> data, AscendC::LocalTensor<int32_t> rhs,
    AscendC::LocalTensor<int32_t> accumulator, AscendC::LocalTensor<int32_t> product,
    AscendC::LocalTensor<int32_t> scratch, AscendC::LocalTensor<int32_t> term)
{
    UnpackT1(row, data);
    Forward(data);
    ReadPoly(rhs, kMldsaFlowCpPoly);
    AscendC::PipeBarrier<PIPE_ALL>();
    Multiply(product, data, rhs);
    SubMod(accumulator, accumulator, product, scratch, term, kQ, kPolynomialDegree);
    Inverse(accumulator);
    CanonicalizeSigned(accumulator, scratch, term, kQ, kPolynomialDegree);
}

/** hint 解码失败时置拒绝并清零 hint 多项式。 */
__aicore__ inline int32_t VerifyDecodeHints(int32_t row, int32_t rejected, AscendC::LocalTensor<int32_t> rhs)
{
    if (!DecodeHints(row, rhs)) {
        rejected = 1;
        AscendC::Duplicate(rhs, 0, kPolynomialDegree);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    return rejected;
}

/** 标量 UseHint 写回 accumulator。 */
__aicore__ inline void VerifyUseHintScalar(AscendC::LocalTensor<int32_t> accumulator, AscendC::LocalTensor<int32_t> rhs)
{
    for (int32_t i = 0; i < kPolynomialDegree; ++i)
        accumulator.SetValue(i, UseHint(accumulator.GetValue(i), rhs.GetValue(i), tiling_.gamma2));
}

/** Verify：比较 c-tilde，可选写出调试副本，并发布状态。 */
__aicore__ inline void VerifyFinish(
    int32_t rejected, AscendC::LocalTensor<uint8_t> seed, AscendC::LocalTensor<uint8_t> packed)
{
    if (tiling_.maxAttempts != 0) {
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(workspaceBytes_[kVerifyDebugOffset + 192], packed, tiling_.k * tiling_.w1PackedBytes);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    HashMuAndW1(seed, packed, 192);
    if (tiling_.maxAttempts != 0) {
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(
            workspaceBytes_[kVerifyDebugOffset + 192 + tiling_.k * tiling_.w1PackedBytes], seed[192],
            tiling_.ctildeBytes);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    int32_t mismatch = rejected;
    for (int32_t i = 0; i < tiling_.ctildeBytes; ++i)
        mismatch |= static_cast<int32_t>(seed.GetValue(128 + i) ^ seed.GetValue(192 + i));
    PublishStatus(mismatch == 0 ? 0 : 301, 0);
}

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
/** 分组 SampleY：准备 SHAKE 输入并写入 nonce。 */
__aicore__ inline void SampleYGroupPrepare(
    int count, uint16_t nonce, AscendC::LocalTensor<uint8_t> seed, AscendC::LocalTensor<uint32_t> input)
{
    EnsureSingleTables();
    AscendC::Duplicate(input, 0U, (count > 4 ? 1536 : 768));
    AscendC::PipeBarrier<PIPE_ALL>();
    auto bytes = hashInputBuf_.Get<uint8_t>();
    for (int side = 0; side < count; ++side)
        AscendC::DataCopy(bytes[side * 256], seed[192], 64);
    AscendC::PipeBarrier<PIPE_ALL>();
    for (int side = 0; side < count; ++side) {
        input.SetValue(side * 64 + 16, uint32_t(uint16_t(nonce + side)) | 0x1f0000U);
        input.SetValue(side * 64 + 33, 0x80000000U);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

/** 分组 SampleY：对每路 squeeze 做 ExpandMaskNtt。 */
__aicore__ inline void SampleYGroupExpandNtt(int count, int32_t column, AscendC::LocalTensor<uint32_t> input)
{
    auto cache = polyCacheBuf_.Get<int32_t>();
    for (int side = 0; side < count; ++side) {
        DsaExpandMaskNttVF(
            (__ubuf__ int32_t*)cache[(kMldsaFlowYPoly + column + side) * 256].GetPhyAddr(),
            (__ubuf__ int32_t*)cache[(kMldsaFlowYHatPoly + column + side) * 256].GetPhyAddr(),
            (__ubuf__ uint32_t*)input[side * (count == 2 ? 256 : 192)].GetPhyAddr(),
            (__ubuf__ int32_t*)montRootsBuf_.Get<int32_t>().GetPhyAddr(), tiling_.zPackedBytes == 576 ? 18 : 20);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

/** 2/4 路 SampleY 的 SHAKE squeeze；5/7 路由 Sign TU 单独处理。 */
__aicore__ inline void SampleYGroupSqueezePair(int count, AscendC::LocalTensor<uint32_t> input)
{
    if (count == 4)
        KeccakQuadMaskSqueeze(
            (__ubuf__ uint32_t*)input.GetPhyAddr(), (__ubuf__ uint32_t*)singleTableBuf_.Get<uint32_t>().GetPhyAddr(),
            tiling_.zPackedBytes / 4);
    else
        KeccakDualMaskSqueeze(
            (__ubuf__ uint32_t*)input.GetPhyAddr(), (__ubuf__ uint32_t*)singleTableBuf_.Get<uint32_t>().GetPhyAddr(),
            tiling_.zPackedBytes / 4);
    AscendC::PipeBarrier<PIPE_ALL>();
}
#endif

/** cache 命中时对指定左向量做矩阵点积，否则走标量累加。 */
__aicore__ inline void VerifyDotAzCacheOrSerial(
    int32_t row, int32_t lhsPoly, AscendC::LocalTensor<int32_t> data, AscendC::LocalTensor<int32_t> rhs,
    AscendC::LocalTensor<int32_t> accumulator, AscendC::LocalTensor<int32_t> product,
    AscendC::LocalTensor<int32_t> scratch, AscendC::LocalTensor<int32_t> term)
{
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    if (cacheEnabled_) {
        auto cache = polyCacheBuf_.Get<int32_t>();
        MlDsaLazyDotVF(
            (__ubuf__ int32_t*)accumulator.GetPhyAddr(),
            (__ubuf__ int32_t*)cache[(kMldsaFlowMatrixPoly + row * tiling_.l) * 256].GetPhyAddr(),
            (__ubuf__ int32_t*)cache[lhsPoly * 256].GetPhyAddr(), tiling_.l);
        AscendC::PipeBarrier<PIPE_ALL>();
        return;
    }
#endif
    VerifyDotAzSerial(row, lhsPoly, data, rhs, accumulator, product, scratch, term);
}

/** Sign 候选：对 y_hat 做一行矩阵点积。 */
__aicore__ inline void ComputeSignWDot(
    int32_t row, AscendC::LocalTensor<int32_t> data, AscendC::LocalTensor<int32_t> rhs,
    AscendC::LocalTensor<int32_t> accumulator, AscendC::LocalTensor<int32_t> product,
    AscendC::LocalTensor<int32_t> scratch, AscendC::LocalTensor<int32_t> term)
{
    VerifyDotAzCacheOrSerial(row, kMldsaFlowYHatPoly, data, rhs, accumulator, product, scratch, term);
}

/** Verify：绑定本请求用到的 UB 视图。 */
__aicore__ inline void BindFlowLocals(
    AscendC::LocalTensor<uint8_t>& seed, AscendC::LocalTensor<uint8_t>& packed, AscendC::LocalTensor<int32_t>& data,
    AscendC::LocalTensor<int32_t>& rhs, AscendC::LocalTensor<int32_t>& accumulator,
    AscendC::LocalTensor<int32_t>& product, AscendC::LocalTensor<int32_t>& scratch, AscendC::LocalTensor<int32_t>& term)
{
    seed = seedBuf_.Get<uint8_t>();
    packed = packedBuf_.Get<uint8_t>();
    data = dataBuf_.Get<int32_t>();
    rhs = rhsBuf_.Get<int32_t>();
    accumulator = accumulatorBuf_.Get<int32_t>();
    product = productBuf_.Get<int32_t>();
    scratch = scratchBuf_.Get<int32_t>();
    term = termBuf_.Get<int32_t>();
}
