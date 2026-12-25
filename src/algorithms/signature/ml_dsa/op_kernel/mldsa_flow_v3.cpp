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
 * ML-DSA device batch implementation shared by Sign and Verify.
 *
 * Main entry: mldsa_flow_independent_batch — one AIV owns one independent Sign or Verify request.
 * Also contains specialized entries (sign/verify/expand_matrix/prepare) and the internal MlDsaFlowKernel.
 * Build: mldsa_independent.cpp includes this file with 1.
 * Do not mix this with older single-request shard semantics.
 */
#include "mldsa_ascend950_batch_math_constants.hpp"
#include "mldsa_ascend950_batch_ball_vector.hpp"
#include "mldsa_ascend950_batch_challenge.hpp"
#include "mldsa_ascend950_batch_sparse_fused.hpp"
#include "mldsa_ascend950_batch_expand_ntt.hpp"
#include "mldsa_sparse_verify_vf.hpp"
#include "mldsa_sparse_vf.hpp"
#include "kernel_operator.h"
#include "mldsa_flow_includes.hpp"
#include "mldsa_signature_io_vf.hpp"
#include "mldsa_sparse_window_vf.hpp"
#include "mldsa_ascend950_batch_norm_vf.hpp"

namespace ascend_pqc {

namespace {

#include "mldsa_flow_scalar.hpp"

} // namespace

/**
 * MlDsaFlowKernel: single-request Sign/Verify state machine (UB buffers + GM views).
 * The 950 batch path uses ProcessIndependent(); the older multi-AIV cooperative path uses Process()/ParallelSign().
 */
class MlDsaFlowKernel {
public:
    /** 绑定 Verify 路径 GM 视图。 */
    __aicore__ inline void BindVerifyGm(
        GM_ADDR message, GM_ADDR context, GM_ADDR key, GM_ADDR signature, GM_ADDR randomness, GM_ADDR workspace,
        GM_ADDR roots, GM_ADDR status)
    {
        message_.SetGlobalBuffer(
            reinterpret_cast<__gm__ uint8_t*>(message), tiling_.messageBytes > 0 ? tiling_.messageBytes : 1);
        context_.SetGlobalBuffer(
            reinterpret_cast<__gm__ uint8_t*>(context), tiling_.contextBytes > 0 ? tiling_.contextBytes : 1);
        const bool secretOp = tiling_.operation == static_cast<int32_t>(MldsaFlowOperation::SignIndependent) ||
                              tiling_.operation == static_cast<int32_t>(MldsaFlowOperation::Sign) ||
                              tiling_.operation == static_cast<int32_t>(MldsaFlowOperation::PrepareSign);
        key_.SetGlobalBuffer(
            reinterpret_cast<__gm__ uint8_t*>(key), secretOp ? tiling_.secretKeyBytes : tiling_.publicKeyBytes);
        roots_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(roots), kMldsaRootPayloadElements);
        signature_.SetGlobalBuffer(
            reinterpret_cast<__gm__ uint8_t*>(signature), ((tiling_.signatureBytes + 31) / 32) * 32);
        randomness_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(randomness), 32);
        workspaceBytes_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(workspace), kMldsaFlowWorkspaceBytes);
        workspace_.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t*>(workspace),
            kMldsaFlowWorkspaceBytes / static_cast<int32_t>(sizeof(int32_t)));
        gatherLutGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ uint32_t*>(roots) + kMldsaGatherLutOffset, kMldsaStageLutElements);
        status_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(status), 128);
    }

    /** 按 Verify 调度分配 UB，含 hint 压缩缓冲。 */
    __aicore__ inline void InitVerifyUb()
    {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
        pipe_.InitBuffer(singleStateBuf_, 256);
        pipe_.InitBuffer(hashInputBuf_, manyYEnabled_ ? 6144 : 3072);
        pipe_.InitBuffer(singleTableBuf_, kKeccakSingleTableWords * sizeof(uint32_t));
#endif
        pipe_.InitBuffer(productBuf_, kPolynomialDegree * sizeof(int32_t));
        pipe_.InitBuffer(dataBuf_, kPolynomialDegree * sizeof(int32_t));
        pipe_.InitBuffer(rhsBuf_, kPolynomialDegree * sizeof(int32_t));
        pipe_.InitBuffer(accumulatorBuf_, kPolynomialDegree * sizeof(int32_t));
        pipe_.InitBuffer(termBuf_, kPolynomialDegree * sizeof(int32_t));
        pipe_.InitBuffer(scratchBuf_, kPolynomialDegree * sizeof(int32_t));
        pipe_.InitBuffer(rootsBuf_, kMldsaGatherLutOffset * sizeof(int32_t));
        pipe_.InitBuffer(gatherLutBuf_, kMldsaStageLutElements * sizeof(uint32_t));
        pipe_.InitBuffer(seedBuf_, 512);
        pipe_.InitBuffer(packedBuf_, 1024);
        pipe_.InitBuffer(hintCompactBuf_, 1024);
        pipe_.InitBuffer(sparseWindowBuf_, 4096);
        pipe_.InitBuffer(montRootsBuf_, kMldsaRootValueCount * 4);
        pipe_.InitBuffer(polyCacheBuf_, cacheEnabled_ ? kMldsaFlowPolynomialCount * 1024 : 32);
    }

    /** Init: bind GM buffers and allocate UB by operation (hash/NTT/poly cache). */
    __aicore__ inline void Init(
        GM_ADDR message, GM_ADDR context, GM_ADDR key, GM_ADDR signature, GM_ADDR randomness, GM_ADDR workspace,
        GM_ADDR roots, GM_ADDR status, const PqcMldsaFlowTiling& tiling)
    {
        tiling_ = tiling;
        cacheEnabled_ = (tiling_.operation == int(MldsaFlowOperation::SignIndependent) ||
                         tiling_.operation == int(MldsaFlowOperation::VerifyIndependent)) &&
                        (tiling_.startAttempt & 4) != 0;
        manyYEnabled_ = 0 && cacheEnabled_ && tiling_.operation == int(MldsaFlowOperation::SignIndependent) &&
                        (tiling_.l == 5 || tiling_.l == 7);
        BindVerifyGm(message, context, key, signature, randomness, workspace, roots, status);
        InitVerifyUb();
    }

    /**
     * Process: dispatch on tiling.operation (ExpandMatrix / Verify / PrepareSign / ParallelSign).
     * The independent batch path does not use this; it uses ProcessIndependent().
     */
#include "mldsa_flow_shared_00.hpp"
#include "mldsa_flow_shared_02.hpp"
#include "mldsa_flow_shared_01.hpp"
#include "mldsa_flow_shared_03.hpp"
#include "mldsa_flow_shared_04.hpp"

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
#endif

    /**
     * ProcessIndependent: 950 batch main path (one AIV <-> one independent request).
     * Optionally preload the matrix cache -> ExpandMatrix if needed -> Sign() or Verify() -> optional erase.
     */

    /** EraseHashScratch: clear hash-related UB to reduce sensitive residue. */
    __aicore__ inline void EraseHashScratch()
    {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Duplicate(hintCompactBuf_.Get<uint32_t>(), 0U, 256);
        AscendC::Duplicate(sparseWindowBuf_.Get<int32_t>(), 0, 1024);
        AscendC::Duplicate(singleStateBuf_.Get<uint32_t>(), 0U, 64);
        AscendC::Duplicate(hashInputBuf_.Get<uint32_t>(), 0U, (manyYEnabled_ ? 6144 : 3072) / 4);
        AscendC::PipeBarrier<PIPE_ALL>();
#endif
    }

private:
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
#endif

    /** HashPublicKeyAndMessage: prepare mu = H(H(pk)||ctx||msg) (shared by Verify/Sign). */

    /** HashMuAndW1: squeeze the challenge seed / c-tilde from mu and packed w1. */

    /** ExpandMatrix: this AIV serially expands the A-hat matrix polynomials (independent-path default). */

    /** ExpandMatrixParallel: multiple AIVs expand the matrix (pre-stage / non-independent schedule). */

    /** ChallengeProduct: sparse challenge multiply-add against a polynomial (cache / VF). */

    /** Forward: polynomial NTT. */

    /** Inverse: polynomial inverse NTT. */

    /** Verify 路径：从标量 Keccak 状态读出 64 位符号字。 */
    __aicore__ inline void LoadVerifyChallengeSigns(const KeccakLane state[25], uint32_t& signLo, uint32_t& signHi)
    {
        signLo = 0;
        signHi = 0;
        for (uint32_t i = 0; i < 4; ++i)
            signLo |= static_cast<uint32_t>(ExtractByte(state, i)) << (8 * i);
        for (uint32_t i = 0; i < 4; ++i)
            signHi |= static_cast<uint32_t>(ExtractByte(state, i + 4)) << (8 * i);
    }

    /** SampleChallenge: sample challenge polynomial c from the seed. */
    __aicore__ inline void SampleChallenge(
        AscendC::LocalTensor<int32_t> polynomial, AscendC::LocalTensor<uint8_t> challenge, uint32_t challengeOffset)
    {
        KeccakLane state[25];
        ClearState(state);
        uint32_t absorbPosition = 0;
        AbsorbLocal(state, absorbPosition, challenge, challengeOffset, tiling_.ctildeBytes, kShake256Rate);
        FinalizeShake(state, absorbPosition, kShake256Rate);
        KeccakF1600(state);
        uint32_t squeezePosition = 8;
        uint32_t signLo = 0;
        uint32_t signHi = 0;
        LoadVerifyChallengeSigns(state, signLo, signHi);
        AscendC::Duplicate(polynomial, 0, kPolynomialDegree);
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t i = kPolynomialDegree - tiling_.tau; i < static_cast<uint32_t>(kPolynomialDegree); ++i) {
            uint32_t index = 0;
            do {
                if (squeezePosition == kShake256Rate) {
                    KeccakF1600(state);
                    squeezePosition = 0;
                }
                index = ExtractByte(state, squeezePosition++);
            } while (index > i);
            polynomial.SetValue(i, polynomial.GetValue(index));
            const uint32_t sign = signLo & 1U;
            polynomial.SetValue(index, sign == 0 ? 1 : -1);
            signLo = (signLo >> 1) | (signHi << 31);
            signHi >>= 1;
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    /** SampleSparseChallenge: sample the sparse tau-nonzero challenge. */

    /** PrepareSignHashes: Sign-side hash preparation for rho'/K/tr. */

    __aicore__ inline void UnpackEta(int32_t packedOffset, AscendC::LocalTensor<int32_t> polynomial)
    {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
        {
            auto stage = hashInputBuf_.Get<uint8_t>();
            AscendC::Duplicate(stage.ReinterpretCast<uint32_t>(), 0U, tiling_.etaPackedBytes / 4 + 8);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(stage, key_[packedOffset], tiling_.etaPackedBytes);
            AscendC::PipeBarrier<PIPE_ALL>();
            MlDsaSecretUnpackVF(
                (__ubuf__ int32_t*)polynomial.GetPhyAddr(), (__ubuf__ uint32_t*)stage.GetPhyAddr(),
                tiling_.eta == 2 ? 3 : 4, tiling_.eta);
            AscendC::PipeBarrier<PIPE_ALL>();
            return;
        }
#endif
        if (tiling_.eta == 2) {
            for (int32_t coefficient = 0; coefficient < kPolynomialDegree; ++coefficient) {
                const uint32_t bit = static_cast<uint32_t>(coefficient * 3);
                const uint32_t shift = bit & 7U;
                const uint32_t byte = bit >> 3;
                uint32_t packed = key_.GetValue(packedOffset + byte) >> shift;
                if (shift > 5U)
                    packed |= static_cast<uint32_t>(key_.GetValue(packedOffset + byte + 1)) << (8U - shift);
                polynomial.SetValue(coefficient, 2 - static_cast<int32_t>(packed & 7U));
            }
        } else {
            for (int32_t coefficient = 0; coefficient < kPolynomialDegree; coefficient += 2) {
                const uint32_t packed = key_.GetValue(packedOffset + coefficient / 2);
                polynomial.SetValue(coefficient + 1, 4 - static_cast<int32_t>((packed >> 4) & 0x0fU));
                polynomial.SetValue(coefficient, 4 - static_cast<int32_t>(packed & 0x0fU));
            }
        }
    }

    __aicore__ inline void UnpackT0(int32_t row, AscendC::LocalTensor<int32_t> polynomial)
    {
        const int32_t packedOffset = 128 + (tiling_.l + tiling_.k) * tiling_.etaPackedBytes + row * 416;
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
        {
            auto stage = hashInputBuf_.Get<uint8_t>();
            AscendC::Duplicate(stage.ReinterpretCast<uint32_t>(), 0U, 112);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(stage, key_[packedOffset], 416);
            AscendC::PipeBarrier<PIPE_ALL>();
            MlDsaSecretUnpackVF(
                (__ubuf__ int32_t*)polynomial.GetPhyAddr(), (__ubuf__ uint32_t*)stage.GetPhyAddr(), 13, 4096);
            AscendC::PipeBarrier<PIPE_ALL>();
            return;
        }
#endif
        for (int32_t coefficient = 0; coefficient < kPolynomialDegree; ++coefficient) {
            const uint32_t bit = static_cast<uint32_t>(coefficient * 13);
            const uint32_t shift = bit & 7U;
            const uint32_t byte = bit >> 3;
            uint32_t word = key_.GetValue(packedOffset + byte);
            word |= static_cast<uint32_t>(key_.GetValue(packedOffset + byte + 1)) << 8;
            if (shift > 3U)
                word |= static_cast<uint32_t>(key_.GetValue(packedOffset + byte + 2)) << 16;
            polynomial.SetValue(coefficient, 4096 - static_cast<int32_t>((word >> shift) & 0x1fffU));
        }
    }

    /** LoadSignSecrets: unpack s1/s2/t0 into the workspace. */

    /** PrepareSignParallel: multi-AIV cooperative Sign preprocessing. */

    /** SampleY: sample mask vector y by nonce. */

    __aicore__ inline void PackZ(
        int32_t row, AscendC::LocalTensor<int32_t> polynomial, AscendC::LocalTensor<uint8_t> packed)
    {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
        MlDsaPackZVF(
            (__ubuf__ uint32_t*)packed.GetPhyAddr(), (__ubuf__ int32_t*)polynomial.GetPhyAddr(),
            tiling_.zPackedBytes == 576 ? 18 : 20, tiling_.gamma1);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(signature_[tiling_.ctildeBytes + row * tiling_.zPackedBytes], packed, tiling_.zPackedBytes);
        AscendC::PipeBarrier<PIPE_ALL>();
        return;
#endif
        PackZScalar(polynomial, packed);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(signature_[tiling_.ctildeBytes + row * tiling_.zPackedBytes], packed, tiling_.zPackedBytes);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    /** Verify TU 内 Sign 回退：统计 hint 数，cache 可用时走向量压缩。 */
    __aicore__ inline int32_t CountVerifyTuHints(
        bool& vectorHints, AscendC::LocalTensor<int32_t> data, AscendC::LocalTensor<int32_t> rhs)
    {
        int32_t hintCount = 0;
        vectorHints = false;
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
        if (cacheEnabled_) {
            auto cache = polyCacheBuf_.Get<int32_t>();
            MlDsaHintCompactVF(
                (__ubuf__ uint32_t*)hintCompactBuf_.Get<uint32_t>().GetPhyAddr(),
                (__ubuf__ int32_t*)cache[kMldsaFlowW0Poly * 256].GetPhyAddr(),
                (__ubuf__ int32_t*)cache[kMldsaFlowW1Poly * 256].GetPhyAddr(), tiling_.k, tiling_.gamma2,
                tiling_.omega);
            AscendC::PipeBarrier<PIPE_ALL>();
            hintCount = hintCompactBuf_.Get<uint32_t>().GetValue(128 + (tiling_.k - 1) * 8);
            vectorHints = true;
            return hintCount;
        }
#endif
        return CountHintsScalar(data, rhs);
    }

    /** Verify TU：把 hint 写入 packed 并 DMA 到签名。 */
    __aicore__ inline void WriteVerifyTuHints(
        bool vectorHints, int32_t hintCount, AscendC::LocalTensor<uint8_t> packed, AscendC::LocalTensor<int32_t> data,
        AscendC::LocalTensor<int32_t> rhs)
    {
        AscendC::Duplicate(packed.ReinterpretCast<uint32_t>(), 0U, 24);
        AscendC::PipeBarrier<PIPE_ALL>();
        if (vectorHints) {
            for (int32_t i = 0; i < hintCount; ++i)
                packed.SetValue(i, uint8_t(hintCompactBuf_.Get<uint32_t>().GetValue(i)));
            for (int32_t row = 0; row < tiling_.k; ++row)
                packed.SetValue(tiling_.omega + row, uint8_t(hintCompactBuf_.Get<uint32_t>().GetValue(128 + row * 8)));
        } else {
            WriteHintsScalar(packed, data, rhs);
        }
        CopyHintsToSignature(packed);
    }

    __aicore__ inline bool PackSign(
        AscendC::LocalTensor<uint8_t> seed, AscendC::LocalTensor<uint8_t> packed, AscendC::LocalTensor<int32_t> data,
        AscendC::LocalTensor<int32_t> rhs)
    {
        bool vectorHints = false;
        const int32_t hintCount = CountVerifyTuHints(vectorHints, data, rhs);
        if (hintCount > tiling_.omega)
            return false;
        WriteCtildeAndZRows(seed, packed, data);
        WriteVerifyTuHints(vectorHints, hintCount, packed, data, rhs);
        return true;
    }

    /** PublishStatus: write the result code and attempt count to status GM. */

    /** SignSyncProbe: simulator-only sync probe (maxAttempts<0); not a throughput path. */

    /** ParallelSign: multi-AIV cooperative Sign (not the independent_batch main path). */

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    template <int Count>
    __aicore__ inline void SampleYGroup(
        uint16_t nonce, int32_t column, AscendC::LocalTensor<uint8_t> seed, AscendC::LocalTensor<int32_t> data)
    {
        auto input = hashInputBuf_.Get<uint32_t>();
        SampleYGroupPrepare(Count, nonce, seed, input);
        SampleYGroupSqueezePair(Count, input);
        SampleYGroupExpandNtt(Count, column, input);
    }
#endif
    /** Verify TU 内 Sign 回退：4/2 路采样 y。 */
    __aicore__ inline int32_t ExpandVerifyTuYGrouped(
        uint16_t kappa, AscendC::LocalTensor<uint8_t> seed, AscendC::LocalTensor<int32_t> data)
    {
        int32_t column = 0;
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
        if (cacheEnabled_ && ArithmeticFlag(2048) && ArithmeticFlag(512)) {
            for (; column + 3 < tiling_.l; column += 4)
                SampleYGroup<4>(uint16_t(kappa + column), column, seed, data);
            for (; column + 1 < tiling_.l; column += 2)
                SampleYGroup<2>(uint16_t(kappa + column), column, seed, data);
        }
#endif
        return column;
    }

    /** Verify TU：串行补齐剩余 y 列。 */
    __aicore__ inline void ExpandVerifyTuYSerial(
        uint16_t kappa, int32_t column, AscendC::LocalTensor<uint8_t> seed, AscendC::LocalTensor<uint8_t> packed,
        AscendC::LocalTensor<int32_t> data)
    {
        ExpandYSerial(kappa, column, seed, packed, data);
    }

    /** Verify TU：规范化并打包一行 w，写回顺序与 Sign TU 区分。 */
    __aicore__ inline void FinishVerifyTuWRow(
        int32_t row, AscendC::LocalTensor<uint8_t> packed, AscendC::LocalTensor<int32_t> data,
        AscendC::LocalTensor<int32_t> rhs, AscendC::LocalTensor<int32_t> accumulator,
        AscendC::LocalTensor<int32_t> scratch, AscendC::LocalTensor<int32_t> term)
    {
        CanonicalizeSigned(accumulator, scratch, term, kQ, kPolynomialDegree);
        SplitPolynomial(accumulator, data, rhs);
        AscendC::PipeBarrier<PIPE_ALL>();
        WritePoly(kMldsaFlowW0Poly + row, data);
        PackW1(row, rhs, packed);
        WritePoly(kMldsaFlowW1Poly + row, rhs);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    /** Verify TU：一行矩阵乘、逆变换、分解并打包 w1。 */
    __aicore__ inline void ComputeVerifyTuWRow(
        int32_t row, AscendC::LocalTensor<uint8_t> packed, AscendC::LocalTensor<int32_t> data,
        AscendC::LocalTensor<int32_t> rhs, AscendC::LocalTensor<int32_t> accumulator,
        AscendC::LocalTensor<int32_t> product, AscendC::LocalTensor<int32_t> scratch,
        AscendC::LocalTensor<int32_t> term)
    {
        ComputeSignWDot(row, data, rhs, accumulator, product, scratch, term);
        Inverse(accumulator);
        FinishVerifyTuWRow(row, packed, data, rhs, accumulator, scratch, term);
    }

    /** Verify TU：响应范数门。 */
    __aicore__ inline bool VerifyTuResponseRejected() { return ResponseRejected(); }

    __aicore__ inline bool TrySignCandidate(
        uint16_t kappa, AscendC::LocalTensor<uint8_t> seed, AscendC::LocalTensor<uint8_t> packed,
        AscendC::LocalTensor<int32_t> data, AscendC::LocalTensor<int32_t> rhs,
        AscendC::LocalTensor<int32_t> accumulator, AscendC::LocalTensor<int32_t> product,
        AscendC::LocalTensor<int32_t> scratch, AscendC::LocalTensor<int32_t> term)
    {
        const int32_t column = ExpandVerifyTuYGrouped(kappa, seed, data);
        ExpandVerifyTuYSerial(kappa, column, seed, packed, data);
        for (int32_t row = 0; row < tiling_.k; ++row)
            ComputeVerifyTuWRow(row, packed, data, rhs, accumulator, product, scratch, term);
        HashSignChallenge(seed, packed);
        SampleSparseChallenge(data, seed, 256);
        if (VerifyTuResponseRejected())
            return false;
        return PackSign(seed, packed, data, rhs);
    }

    /**
     * Sign: independent-request signing loop.
     * PrepareSignHashes -> LoadSignSecrets -> up to maxAttempts TrySignCandidate calls -> PublishStatus.
     */

    /**
     * Verify: independent-request verification.
     * Unpack z / sample c / reconstruct by matrix multiply -> compare c-tilde; failures return via PublishStatus.
     */
    /** Verify：装入签名 c-tilde 并计算 mu。 */
    __aicore__ inline void VerifyLoadMu(AscendC::LocalTensor<uint8_t> seed)
    {
        for (int32_t i = 0; i < tiling_.ctildeBytes; ++i)
            seed.SetValue(128 + i, signature_.GetValue(i));
        HashPublicKeyAndMessage(seed);
        if (tiling_.maxAttempts != 0) {
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(workspaceBytes_[kVerifyDebugOffset], seed, 192);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }

    /** Verify：解包全部 z 行。 */
    __aicore__ inline int32_t VerifyLoadZ(AscendC::LocalTensor<int32_t> data, AscendC::LocalTensor<uint8_t> packed)
    {
        return VerifyUnpackZRows(data, packed);
    }

    /** Verify：采样挑战；独立 Verify 且 cache 开启时保留稀疏列表。 */
    __aicore__ inline bool VerifyPrepareChallenge(
        AscendC::LocalTensor<int32_t> data, AscendC::LocalTensor<int32_t> rhs, AscendC::LocalTensor<uint8_t> seed)
    {
        SampleChallenge(data, seed, 128);
#if 2 && defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
        const bool sparseVerify =
            cacheEnabled_ && tiling_.operation == static_cast<int>(MldsaFlowOperation::VerifyIndependent);
        if (sparseVerify) {
            AscendC::Duplicate(rhs, 0, kPolynomialDegree);
            AscendC::PipeBarrier<PIPE_ALL>();
            MlDsaSparseListVF((__ubuf__ int32_t*)data.GetPhyAddr(), (__ubuf__ uint32_t*)rhs.GetPhyAddr());
            AscendC::PipeBarrier<PIPE_ALL>();
            WritePoly(kMldsaFlowCpPoly, rhs);
            AscendC::PipeBarrier<PIPE_ALL>();
            return true;
        }
#endif
        Forward(data);
        WritePoly(kMldsaFlowCpPoly, data);
        AscendC::PipeBarrier<PIPE_ALL>();
        return false;
    }

    /** Verify：一行 A*z。 */
    __aicore__ inline void VerifyDotAz(
        int32_t row, AscendC::LocalTensor<int32_t> data, AscendC::LocalTensor<int32_t> rhs,
        AscendC::LocalTensor<int32_t> accumulator, AscendC::LocalTensor<int32_t> product,
        AscendC::LocalTensor<int32_t> scratch, AscendC::LocalTensor<int32_t> term)
    {
        VerifyDotAzCacheOrSerial(row, kMldsaFlowYPoly, data, rhs, accumulator, product, scratch, term);
    }

    /** Verify：稀疏路径 invNTT(A*z) - c*(t1<<13)。 */
    __aicore__ inline void VerifySparseT1(
        int32_t row, AscendC::LocalTensor<int32_t> data, AscendC::LocalTensor<int32_t> accumulator,
        AscendC::LocalTensor<int32_t> product)
    {
#if 2 && defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
        Inverse(accumulator);
        UnpackT1(row, data);
        AscendC::PipeBarrier<PIPE_ALL>();
        auto cache = polyCacheBuf_.Get<int32_t>();
        auto window = sparseWindowBuf_.Get<int32_t>();
        MlDsaSparseWindowInitVF((__ubuf__ int32_t*)window.GetPhyAddr(), (__ubuf__ int32_t*)data.GetPhyAddr());
        AscendC::PipeBarrier<PIPE_V>();
        MlDsaSparseWindowProductVF(
            (__ubuf__ int32_t*)product.GetPhyAddr(), (__ubuf__ int32_t*)window.GetPhyAddr(),
            (__ubuf__ uint32_t*)cache[kMldsaFlowCpPoly * 256].GetPhyAddr(), tiling_.tau);
        AscendC::PipeBarrier<PIPE_ALL>();
        MlDsaSparseVerifySubtractVF(
            (__ubuf__ int32_t*)accumulator.GetPhyAddr(), (__ubuf__ int32_t*)product.GetPhyAddr());
        AscendC::PipeBarrier<PIPE_ALL>();
#else
        (void)row;
        (void)data;
        (void)accumulator;
        (void)product;
#endif
    }

    /** Verify：稠密路径减去 c*t1 并逆变换。 */
    __aicore__ inline void VerifyDenseT1(
        int32_t row, AscendC::LocalTensor<int32_t> data, AscendC::LocalTensor<int32_t> rhs,
        AscendC::LocalTensor<int32_t> accumulator, AscendC::LocalTensor<int32_t> product,
        AscendC::LocalTensor<int32_t> scratch, AscendC::LocalTensor<int32_t> term)
    {
        VerifySubtractT1(row, data, rhs, accumulator, product, scratch, term);
    }

    /** Verify：应用 hint 并打包 w1。 */
    __aicore__ inline int32_t VerifyHintsAndPack(
        int32_t row, int32_t rejected, AscendC::LocalTensor<int32_t> accumulator, AscendC::LocalTensor<int32_t> rhs,
        AscendC::LocalTensor<uint8_t> packed)
    {
        rejected = VerifyDecodeHints(row, rejected, rhs);
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
        if (ArithmeticFlag(128)) {
            AscendC::PipeBarrier<PIPE_ALL>();
            MlDsaRoundVF(
                (__ubuf__ int32_t*)accumulator.GetPhyAddr(), (__ubuf__ int32_t*)accumulator.GetPhyAddr(),
                (__ubuf__ int32_t*)rhs.GetPhyAddr(), tiling_.gamma2, 1);
            AscendC::PipeBarrier<PIPE_ALL>();
        } else
#endif
        {
            VerifyUseHintScalar(accumulator, rhs);
        }
        PackW1(row, accumulator, packed);
        return rejected;
    }

    /** Verify：重算 c-tilde 并发布状态。 */
    __aicore__ inline void VerifyPublish(
        int32_t rejected, AscendC::LocalTensor<uint8_t> seed, AscendC::LocalTensor<uint8_t> packed)
    {
        VerifyFinish(rejected, seed, packed);
    }

    __aicore__ inline void Verify()
    {
        AscendC::LocalTensor<uint8_t> seed, packed;
        AscendC::LocalTensor<int32_t> data, rhs, accumulator, product, scratch, term;
        BindFlowLocals(seed, packed, data, rhs, accumulator, product, scratch, term);

        VerifyLoadMu(seed);
        int32_t rejected = VerifyLoadZ(data, packed);
        const bool sparseVerify = VerifyPrepareChallenge(data, rhs, seed);

        for (int32_t row = 0; row < tiling_.k; ++row) {
            VerifyDotAz(row, data, rhs, accumulator, product, scratch, term);
            if (sparseVerify)
                VerifySparseT1(row, data, accumulator, product);
            else
                VerifyDenseT1(row, data, rhs, accumulator, product, scratch, term);
            rejected = VerifyHintsAndPack(row, rejected, accumulator, rhs, packed);
        }
        VerifyPublish(rejected, seed, packed);
    }

private:
    PqcMldsaFlowTiling tiling_{};
    AscendC::TPipe pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> hintCompactBuf_;
    bool cacheEnabled_ = false;
    bool manyYEnabled_ = false;
    bool singleReady_ = false;
    AscendC::TBuf<AscendC::TPosition::VECCALC> hashInputBuf_, singleTableBuf_, singleStateBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sparseWindowBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> montRootsBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> polyCacheBuf_;
    AscendC::GlobalTensor<uint8_t> signature_, key_, context_, message_;
    AscendC::GlobalTensor<int32_t> status_, roots_, workspace_;
    AscendC::GlobalTensor<uint8_t> randomness_;
    AscendC::GlobalTensor<uint32_t> gatherLutGm_;
    AscendC::GlobalTensor<uint8_t> workspaceBytes_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> rhsBuf_, dataBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> productBuf_, accumulatorBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scratchBuf_, termBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> gatherLutBuf_, rootsBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> packedBuf_, seedBuf_;
    int32_t signBarrierEpoch_ = 0;
};

#include "mldsa_flow_entry.hpp"
