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
#include "mldsa_sparse_vf.hpp"
#include "kernel_operator.h"
#include "mldsa_ascend950_batch_keccak_many_mask.hpp"
#include "mldsa_flow_includes.hpp"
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
    /** 绑定 Sign 路径 GM 视图：消息、上下文、密钥、签名与 workspace。 */
    __aicore__ inline void BindSignGm(
        GM_ADDR message, GM_ADDR context, GM_ADDR key, GM_ADDR signature, GM_ADDR randomness, GM_ADDR workspace,
        GM_ADDR roots, GM_ADDR status)
    {
        message_.SetGlobalBuffer(
            reinterpret_cast<__gm__ uint8_t*>(message), tiling_.messageBytes > 0 ? tiling_.messageBytes : 1);
        context_.SetGlobalBuffer(
            reinterpret_cast<__gm__ uint8_t*>(context), tiling_.contextBytes > 0 ? tiling_.contextBytes : 1);
        const bool usesSecretKey = tiling_.operation == static_cast<int32_t>(MldsaFlowOperation::SignIndependent) ||
                                   tiling_.operation == static_cast<int32_t>(MldsaFlowOperation::Sign) ||
                                   tiling_.operation == static_cast<int32_t>(MldsaFlowOperation::PrepareSign);
        key_.SetGlobalBuffer(
            reinterpret_cast<__gm__ uint8_t*>(key), usesSecretKey ? tiling_.secretKeyBytes : tiling_.publicKeyBytes);
        signature_.SetGlobalBuffer(
            reinterpret_cast<__gm__ uint8_t*>(signature), ((tiling_.signatureBytes + 31) / 32) * 32);
        randomness_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(randomness), 32);
        workspace_.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t*>(workspace),
            kMldsaFlowWorkspaceBytes / static_cast<int32_t>(sizeof(int32_t)));
        workspaceBytes_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(workspace), kMldsaFlowWorkspaceBytes);
        roots_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(roots), kMldsaRootPayloadElements);
        gatherLutGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ uint32_t*>(roots) + kMldsaGatherLutOffset, kMldsaStageLutElements);
        status_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(status), 128);
    }

    /** 按 Sign 调度分配 UB：哈希状态、多项式暂存与可选 poly cache。 */
    __aicore__ inline void InitSignUb()
    {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
        pipe_.InitBuffer(singleStateBuf_, 256);
        pipe_.InitBuffer(hashInputBuf_, manyYEnabled_ ? 6144 : 3072);
        pipe_.InitBuffer(singleTableBuf_, kKeccakSingleTableWords * sizeof(uint32_t));
#endif
        pipe_.InitBuffer(dataBuf_, kPolynomialDegree * sizeof(int32_t));
        pipe_.InitBuffer(rhsBuf_, kPolynomialDegree * sizeof(int32_t));
        pipe_.InitBuffer(accumulatorBuf_, kPolynomialDegree * sizeof(int32_t));
        pipe_.InitBuffer(productBuf_, kPolynomialDegree * sizeof(int32_t));
        pipe_.InitBuffer(termBuf_, kPolynomialDegree * sizeof(int32_t));
        pipe_.InitBuffer(scratchBuf_, kPolynomialDegree * sizeof(int32_t));
        pipe_.InitBuffer(rootsBuf_, kMldsaGatherLutOffset * sizeof(int32_t));
        pipe_.InitBuffer(gatherLutBuf_, kMldsaStageLutElements * sizeof(uint32_t));
        pipe_.InitBuffer(seedBuf_, 512);
        pipe_.InitBuffer(packedBuf_, 1024);
        pipe_.InitBuffer(polyCacheBuf_, cacheEnabled_ ? kMldsaFlowPolynomialCount * 1024 : 32);
        pipe_.InitBuffer(montRootsBuf_, kMldsaRootValueCount * 4);
        pipe_.InitBuffer(sparseWindowBuf_, 4096);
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
        manyYEnabled_ = 1 && cacheEnabled_ && tiling_.operation == int(MldsaFlowOperation::SignIndependent) &&
                        (tiling_.l == 5 || tiling_.l == 7);
        BindSignGm(message, context, key, signature, randomness, workspace, roots, status);
        InitSignUb();
    }

    /**
     * Process: dispatch on tiling.operation (ExpandMatrix / Verify / PrepareSign / ParallelSign).
     * The independent batch path does not use this; it uses ProcessIndependent().
     */
#include "mldsa_flow_shared_00.hpp"
#include "mldsa_flow_shared_01.hpp"
#include "mldsa_flow_shared_02.hpp"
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
        AscendC::Duplicate(hashInputBuf_.Get<uint32_t>(), 0U, (manyYEnabled_ ? 6144 : 3072) / 4);
        AscendC::Duplicate(singleStateBuf_.Get<uint32_t>(), 0U, 64);
        AscendC::Duplicate(sparseWindowBuf_.Get<int32_t>(), 0, 1024);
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

    /** Sign 路径：从 SHAKE 状态挤出下一个挑战下标，必要时置换并缓存当前字。 */
    __aicore__ inline uint32_t NextSignChallengeIndex(
        AscendC::LocalTensor<uint32_t> single, uint32_t& squeezePosition, uint32_t& cachedIndex, uint32_t& cachedWord)
    {
        if (squeezePosition == kShake256Rate) {
            squeezePosition = 0;
            cachedIndex = 0xffffffffU;
            KeccakSinglePermutation(
                (__ubuf__ uint32_t*)single.GetPhyAddr(),
                (__ubuf__ uint32_t*)singleTableBuf_.Get<uint32_t>().GetPhyAddr());
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        uint32_t word = squeezePosition >> 2;
        if (word != cachedIndex) {
            cachedWord = single.GetValue(word);
            cachedIndex = word;
        }
        const uint32_t index = (cachedWord >> ((squeezePosition & 3) * 8)) & 255U;
        ++squeezePosition;
        return index;
    }

    /** SampleChallenge: sample challenge polynomial c from the seed. */
    __aicore__ inline void SampleChallenge(
        AscendC::LocalTensor<int32_t> polynomial, AscendC::LocalTensor<uint8_t> challenge, uint32_t challengeOffset)
    {
        auto single = singleStateBuf_.Get<uint32_t>();
        EnsureSingleTables();
        const bool reuseHashState = challengeOffset == 256 && ArithmeticFlag(2048) &&
                                    tiling_.operation == int(MldsaFlowOperation::SignIndependent);
        if (!reuseHashState)
            DsaChallengeInitVF(
                (__ubuf__ uint32_t*)single.GetPhyAddr(),
                (__ubuf__ uint32_t*)challenge.GetPhyAddr() + challengeOffset / 4, tiling_.ctildeBytes / 4,
                (__ubuf__ uint32_t*)singleTableBuf_.Get<uint32_t>().GetPhyAddr());
        AscendC::PipeBarrier<PIPE_ALL>();
        uint32_t signHi = single.GetValue(1), signLo = single.GetValue(0);
        uint32_t squeezePosition = 8, cachedIndex = 0xffffffffU, cachedWord = 0;
        AscendC::Duplicate(polynomial, 0, kPolynomialDegree);
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t i = kPolynomialDegree - tiling_.tau; i < uint32_t(kPolynomialDegree); ++i) {
            uint32_t index;
            do {
                index = NextSignChallengeIndex(single, squeezePosition, cachedIndex, cachedWord);
            } while (index > i);
            polynomial.SetValue(i, polynomial.GetValue(index));
            polynomial.SetValue(index, (signLo & 1U) ? -1 : 1);
            signLo = (signLo >> 1) | (signHi << 31);
            signHi >>= 1;
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    /** SampleSparseChallenge: sample the sparse tau-nonzero challenge. */

    /** PrepareSignHashes: Sign-side hash preparation for rho'/K/tr. */

    __aicore__ inline void UnpackEta(int32_t packedOffset, AscendC::LocalTensor<int32_t> polynomial)
    {
        if (tiling_.eta == 2) {
            for (int32_t coefficient = 0; coefficient < kPolynomialDegree; ++coefficient) {
                const uint32_t bit = static_cast<uint32_t>(coefficient * 3);
                const uint32_t byte = bit >> 3;
                const uint32_t shift = bit & 7U;
                uint32_t value = key_.GetValue(packedOffset + byte) >> shift;
                if (shift > 5U)
                    value |= static_cast<uint32_t>(key_.GetValue(packedOffset + byte + 1)) << (8U - shift);
                polynomial.SetValue(coefficient, 2 - static_cast<int32_t>(value & 7U));
            }
        } else {
            for (int32_t coefficient = 0; coefficient < kPolynomialDegree; coefficient += 2) {
                const uint32_t value = key_.GetValue(packedOffset + coefficient / 2);
                polynomial.SetValue(coefficient, 4 - static_cast<int32_t>(value & 0x0fU));
                polynomial.SetValue(coefficient + 1, 4 - static_cast<int32_t>((value >> 4) & 0x0fU));
            }
        }
    }

    __aicore__ inline void UnpackT0(int32_t row, AscendC::LocalTensor<int32_t> polynomial)
    {
        const int32_t packedOffset = 128 + (tiling_.l + tiling_.k) * tiling_.etaPackedBytes + row * 416;
        for (int32_t coefficient = 0; coefficient < kPolynomialDegree; ++coefficient) {
            const uint32_t bit = static_cast<uint32_t>(coefficient * 13);
            const uint32_t byte = bit >> 3;
            const uint32_t shift = bit & 7U;
            uint32_t word = key_.GetValue(packedOffset + byte);
            word |= static_cast<uint32_t>(key_.GetValue(packedOffset + byte + 1)) << 8;
            if (shift > 3U)
                word |= static_cast<uint32_t>(key_.GetValue(packedOffset + byte + 2)) << 16;
            const int32_t value = 4096 - static_cast<int32_t>((word >> shift) & 0x1fffU);
            polynomial.SetValue(coefficient, value);
        }
    }

    /** LoadSignSecrets: unpack s1/s2/t0 into the workspace. */

    /** PrepareSignParallel: multi-AIV cooperative Sign preprocessing. */

    /** SampleY: sample mask vector y by nonce. */

    __aicore__ inline void PackZ(
        int32_t row, AscendC::LocalTensor<int32_t> polynomial, AscendC::LocalTensor<uint8_t> packed)
    {
        PackZScalar(polynomial, packed);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(signature_[tiling_.ctildeBytes + row * tiling_.zPackedBytes], packed, tiling_.zPackedBytes);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    /** Sign 路径：按行收集 hint 下标并写回签名。 */
    __aicore__ inline void WriteSignHints(
        AscendC::LocalTensor<uint8_t> packed, AscendC::LocalTensor<int32_t> data, AscendC::LocalTensor<int32_t> rhs)
    {
        AscendC::Duplicate(packed.ReinterpretCast<uint32_t>(), 0U, 24);
        AscendC::PipeBarrier<PIPE_ALL>();
        WriteHintsScalar(packed, data, rhs);
        CopyHintsToSignature(packed);
    }

    __aicore__ inline bool PackSign(
        AscendC::LocalTensor<uint8_t> seed, AscendC::LocalTensor<uint8_t> packed, AscendC::LocalTensor<int32_t> data,
        AscendC::LocalTensor<int32_t> rhs)
    {
        if (CountHintsScalar(data, rhs) > tiling_.omega)
            return false;
        WriteCtildeAndZRows(seed, packed, data);
        WriteSignHints(packed, data, rhs);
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
        if constexpr (Count == 5)
            KeccakMany5MaskSqueeze(
                (__ubuf__ uint32_t*)input.GetPhyAddr(),
                (__ubuf__ uint32_t*)singleTableBuf_.Get<uint32_t>().GetPhyAddr(), tiling_.zPackedBytes / 4);
        else if constexpr (Count == 7)
            KeccakMany7MaskSqueeze(
                (__ubuf__ uint32_t*)input.GetPhyAddr(),
                (__ubuf__ uint32_t*)singleTableBuf_.Get<uint32_t>().GetPhyAddr(), tiling_.zPackedBytes / 4);
        else {
            SampleYGroupSqueezePair(Count, input);
            SampleYGroupExpandNtt(Count, column, input);
            return;
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        SampleYGroupExpandNtt(Count, column, input);
    }
#endif
    /** Sign：按 many-Y / 4 路 / 2 路分组采样 y，返回已处理列数。 */
    __aicore__ inline int32_t ExpandSignYGrouped(
        uint16_t kappa, AscendC::LocalTensor<uint8_t> seed, AscendC::LocalTensor<int32_t> data)
    {
        int32_t column = 0;
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
        if (cacheEnabled_ && ArithmeticFlag(2048) && ArithmeticFlag(512)) {
            if (manyYEnabled_ && tiling_.l == 5) {
                SampleYGroup<5>(kappa, 0, seed, data);
                column = 5;
            } else if (manyYEnabled_ && tiling_.l == 7) {
                SampleYGroup<7>(kappa, 0, seed, data);
                column = 7;
            }
            for (; column + 3 < tiling_.l; column += 4)
                SampleYGroup<4>(uint16_t(kappa + column), column, seed, data);
            for (; column + 1 < tiling_.l; column += 2)
                SampleYGroup<2>(uint16_t(kappa + column), column, seed, data);
        }
#endif
        return column;
    }

    /** Sign：剩余列逐个 SampleY 并写出 y / NTT(y)。 */
    __aicore__ inline void ExpandSignYSerial(
        uint16_t kappa, int32_t column, AscendC::LocalTensor<uint8_t> seed, AscendC::LocalTensor<uint8_t> packed,
        AscendC::LocalTensor<int32_t> data)
    {
        ExpandYSerial(kappa, column, seed, packed, data);
    }

    /** Sign：规范化、分解并打包一行 w。 */
    __aicore__ inline void FinishSignWRow(
        int32_t row, AscendC::LocalTensor<uint8_t> packed, AscendC::LocalTensor<int32_t> data,
        AscendC::LocalTensor<int32_t> rhs, AscendC::LocalTensor<int32_t> accumulator,
        AscendC::LocalTensor<int32_t> scratch, AscendC::LocalTensor<int32_t> term)
    {
        CanonicalizeSigned(accumulator, scratch, term, kQ, kPolynomialDegree);
        AscendC::PipeBarrier<PIPE_ALL>();
        SplitPolynomial(accumulator, data, rhs);
        AscendC::PipeBarrier<PIPE_ALL>();
        WritePoly(kMldsaFlowW0Poly + row, data);
        WritePoly(kMldsaFlowW1Poly + row, rhs);
        PackW1(row, rhs, packed);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    /** Sign：计算一行 w=invNTT(A_hat .* y_hat) 并分解、打包 w1。 */
    __aicore__ inline void ComputeSignWRow(
        int32_t row, AscendC::LocalTensor<uint8_t> packed, AscendC::LocalTensor<int32_t> data,
        AscendC::LocalTensor<int32_t> rhs, AscendC::LocalTensor<int32_t> accumulator,
        AscendC::LocalTensor<int32_t> product, AscendC::LocalTensor<int32_t> scratch,
        AscendC::LocalTensor<int32_t> term)
    {
        ComputeSignWDot(row, data, rhs, accumulator, product, scratch, term);
        Inverse(accumulator);
        FinishSignWRow(row, packed, data, rhs, accumulator, scratch, term);
    }

    /** Sign：稀疏响应与范数门；任一多项式超界则拒绝。 */
    __aicore__ inline bool SignResponseRejected() { return ResponseRejected(); }

    __aicore__ inline bool TrySignCandidate(
        uint16_t kappa, AscendC::LocalTensor<uint8_t> seed, AscendC::LocalTensor<uint8_t> packed,
        AscendC::LocalTensor<int32_t> data, AscendC::LocalTensor<int32_t> rhs,
        AscendC::LocalTensor<int32_t> accumulator, AscendC::LocalTensor<int32_t> product,
        AscendC::LocalTensor<int32_t> scratch, AscendC::LocalTensor<int32_t> term)
    {
        const int32_t column = ExpandSignYGrouped(kappa, seed, data);
        ExpandSignYSerial(kappa, column, seed, packed, data);
        for (int32_t row = 0; row < tiling_.k; ++row)
            ComputeSignWRow(row, packed, data, rhs, accumulator, product, scratch, term);
        HashSignChallenge(seed, packed);
        SampleSparseChallenge(data, seed, 256);
        if (SignResponseRejected())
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
    /** Sign TU 的 Verify：一行 A*z 点积。 */
    __aicore__ inline void VerifyMatrixRow(
        int32_t row, AscendC::LocalTensor<int32_t> data, AscendC::LocalTensor<int32_t> rhs,
        AscendC::LocalTensor<int32_t> accumulator, AscendC::LocalTensor<int32_t> product,
        AscendC::LocalTensor<int32_t> scratch, AscendC::LocalTensor<int32_t> term)
    {
        VerifyDotAzCacheOrSerial(row, kMldsaFlowYPoly, data, rhs, accumulator, product, scratch, term);
    }

    /** Sign TU 的 Verify：解码 hint 并 UseHint / Round。 */
    __aicore__ inline int32_t VerifyApplyHints(
        int32_t row, int32_t rejected, AscendC::LocalTensor<int32_t> accumulator, AscendC::LocalTensor<int32_t> rhs)
    {
        rejected = VerifyDecodeHints(row, rejected, rhs);
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
        if (ArithmeticFlag(128)) {
            AscendC::PipeBarrier<PIPE_ALL>();
            MlDsaRoundVF(
                (__ubuf__ int32_t*)accumulator.GetPhyAddr(), (__ubuf__ int32_t*)accumulator.GetPhyAddr(),
                (__ubuf__ int32_t*)rhs.GetPhyAddr(), tiling_.gamma2, 1);
            AscendC::PipeBarrier<PIPE_ALL>();
            return rejected;
        }
#endif
        VerifyUseHintScalar(accumulator, rhs);
        return rejected;
    }

    __aicore__ inline void Verify()
    {
        AscendC::LocalTensor<uint8_t> seed, packed;
        AscendC::LocalTensor<int32_t> data, rhs, accumulator, product, scratch, term;
        BindFlowLocals(seed, packed, data, rhs, accumulator, product, scratch, term);

        for (int32_t i = 0; i < tiling_.ctildeBytes; ++i)
            seed.SetValue(128 + i, signature_.GetValue(i));
        HashPublicKeyAndMessage(seed);
        if (tiling_.maxAttempts != 0) {
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(workspaceBytes_[kVerifyDebugOffset], seed, 192);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        int32_t rejected = VerifyUnpackZRows(data, packed);
        SampleChallenge(data, seed, 128);
        Forward(data);
        WritePoly(kMldsaFlowCpPoly, data);
        AscendC::PipeBarrier<PIPE_ALL>();

        for (int32_t row = 0; row < tiling_.k; ++row) {
            VerifyMatrixRow(row, data, rhs, accumulator, product, scratch, term);
            VerifySubtractT1(row, data, rhs, accumulator, product, scratch, term);
            rejected = VerifyApplyHints(row, rejected, accumulator, rhs);
            PackW1(row, accumulator, packed);
        }
        VerifyFinish(rejected, seed, packed);
    }

private:
    PqcMldsaFlowTiling tiling_{};
    AscendC::TPipe pipe_;
    bool singleReady_ = false;
    bool manyYEnabled_ = false;
    bool cacheEnabled_ = false;
    AscendC::TBuf<AscendC::TPosition::VECCALC> polyCacheBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> montRootsBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sparseWindowBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> singleStateBuf_, singleTableBuf_, hashInputBuf_;
    AscendC::GlobalTensor<uint8_t> message_, context_, key_, signature_;
    AscendC::GlobalTensor<uint8_t> randomness_;
    AscendC::GlobalTensor<int32_t> workspace_, roots_, status_;
    AscendC::GlobalTensor<uint8_t> workspaceBytes_;
    AscendC::GlobalTensor<uint32_t> gatherLutGm_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> dataBuf_, rhsBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> accumulatorBuf_, productBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> termBuf_, scratchBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> rootsBuf_, gatherLutBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> seedBuf_, packedBuf_;
    int32_t signBarrierEpoch_ = 0;
};

#include "mldsa_flow_entry.hpp"
