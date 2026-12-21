/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#if PQC_MLDSA_SIGN_KERNEL
#include "../dsa_ball_vector.hpp"
#include "../dsa_challenge.hpp"
#include "../dsa_sparse_fused.hpp"
#include "../dsa_expand_ntt.hpp"
#ifndef PQC_MLDSA_MANY_Y
#define PQC_MLDSA_MANY_Y 0
#endif
#if PQC_MLDSA_MANY_Y < 0 || PQC_MLDSA_MANY_Y > 1
#error Invalid PQC_MLDSA_MANY_Y
#endif
#if PQC_MLDSA_MANY_Y && (!PQC_MLDSA_DUAL_Y || !PQC_MLDSA_QUAD_Y)
#error PQC_MLDSA_MANY_Y requires selected dual/quad support
#endif
#else
#ifndef PQC_MLDSA_SPARSE_VERIFY
#define PQC_MLDSA_SPARSE_VERIFY 0
#endif
#if PQC_MLDSA_SPARSE_VERIFY < 0 || PQC_MLDSA_SPARSE_VERIFY > 2
#error Invalid PQC_MLDSA_SPARSE_VERIFY
#endif
#if PQC_MLDSA_SPARSE_VERIFY
#include "../mldsa_sparse_verify_vf.hpp"
#endif
#endif
#include "../mldsa_sparse_vf.hpp"
#include "kernel_operator.h"
#include "../../../../../math/pqc/op_host/tiling.hpp"
#include "../../../../../math/pqc/op_kernel/vector_math.hpp"
#include "../../../../../primitives/keccak/op_kernel/pqc/keccak_single.hpp"
#if PQC_MLDSA_DUAL_Y
#include "../../../../../primitives/keccak/op_kernel/pqc/keccak_mask.hpp"
#endif
#include "../../../../../math/pqc/op_kernel/mldsa_arithmetic_vf.hpp"
#if PQC_MLDSA_MONT_NTT
#if PQC_MLDSA_SIGN_KERNEL
#include "../../../../../math/pqc/op_kernel/sign/mldsa_mont_ntt.hpp"
#else
#include "../../../../../math/pqc/op_kernel/verify/mldsa_mont_ntt.hpp"
#endif
#endif
#if PQC_MLDSA_FUSED_DOT
#include "../mldsa_matrix_dot_vf.hpp"
#if PQC_MLDSA_LAZY_DOT
#include "../mldsa_lazy_dot_vf.hpp"
#define MlDsaMatrixDotVF MlDsaLazyDotVF
#endif
#endif
#ifndef PQC_MLDSA_REGISTER_NTT_MASK
#define PQC_MLDSA_REGISTER_NTT_MASK 3
#endif
#if PQC_MLDSA_REGISTER_NTT
#include "../../../../../math/pqc/op_kernel/mldsa_register_ntt.hpp"
#endif
#include "../mldsa_postprocess_vf.hpp"
#if PQC_MLDSA_VECTOR_IO
#include "../mldsa_signature_io_vf.hpp"
#endif
#if PQC_MLDSA_SPARSE_WINDOW || PQC_MLDSA_SPARSE_VERIFY == 2
#include "../mldsa_sparse_window_vf.hpp"
#endif
#include "../mldsa_norm_vf.hpp"

#include "mldsa_scalar.hpp"

namespace ascend_pqc {
class MlDsaFlowKernel {
public:
    __aicore__ inline void Init(
        GM_ADDR message, GM_ADDR context, GM_ADDR key, GM_ADDR signature, GM_ADDR randomness, GM_ADDR workspace,
        GM_ADDR roots, GM_ADDR status, const PqcMldsaFlowTiling& tiling)
    {
        tiling_ = tiling;
        cacheEnabled_ = (tiling_.operation == int(MldsaFlowOperation::SignIndependent) ||
                         tiling_.operation == int(MldsaFlowOperation::VerifyIndependent)) &&
                        (tiling_.startAttempt & 4) != 0;
#if PQC_MLDSA_MANY_Y
        manyYEnabled_ = cacheEnabled_ && tiling_.operation == int(MldsaFlowOperation::SignIndependent) &&
                        (tiling_.l == 5 || tiling_.l == 7);
#endif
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

        InitBuffers();
    }

    __aicore__ inline void InitBuffers()
    {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
        pipe_.InitBuffer(singleStateBuf_, 256);
        pipe_.InitBuffer(hashInputBuf_, HashInputBytes());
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
#if PQC_MLDSA_VECTOR_IO
        pipe_.InitBuffer(hintCompactBuf_, 1024);
#endif
        pipe_.InitBuffer(polyCacheBuf_, cacheEnabled_ ? kMldsaFlowPolynomialCount * 1024 : 32);
#if PQC_MLDSA_MONT_NTT
        pipe_.InitBuffer(montRootsBuf_, kMldsaRootValueCount * 4);
#endif
#if PQC_MLDSA_SPARSE_WINDOW || PQC_MLDSA_SPARSE_VERIFY == 2
        pipe_.InitBuffer(sparseWindowBuf_, 4096);
#endif
    }

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    __aicore__ inline void EnsureSingleTables()
    {
        if (singleReady_)
            return;
        if (ArithmeticFlag(4096)) {
            AscendC::DataCopy(
                singleTableBuf_.Get<int32_t>(), roots_[kMldsaKeccakTableOffset], kMldsaKeccakTableElements);
            AscendC::PipeBarrier<PIPE_ALL>();
        } else
            InitKeccakSingleTables(singleTableBuf_.Get<uint32_t>(), kKeccakRoundConstantLo, kKeccakRoundConstantHi);
        singleReady_ = true;
    }
#endif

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
#if PQC_MLDSA_MONT_NTT && defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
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
                polyCacheBuf_.Get<int32_t>()[kMldsaFlowYPoly * 256], workspace_[kMldsaFlowYPoly * 256],
                tiling_.l * 256);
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

    __aicore__ inline void EraseHashScratch()
    {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Duplicate(hashInputBuf_.Get<uint32_t>(), 0U, HashInputBytes() / 4);
        AscendC::Duplicate(singleStateBuf_.Get<uint32_t>(), 0U, 64);
#if (PQC_MLDSA_SPARSE_WINDOW || PQC_MLDSA_SPARSE_VERIFY == 2)
        AscendC::Duplicate(sparseWindowBuf_.Get<int32_t>(), 0, 1024);
#endif
#if PQC_MLDSA_VECTOR_IO
        AscendC::Duplicate(hintCompactBuf_.Get<uint32_t>(), 0U, 256);
#endif
        AscendC::PipeBarrier<PIPE_ALL>();
#endif
    }

private:
    __aicore__ inline AscendC::GlobalTensor<int32_t> Poly(int32_t index)
    {
        return workspace_[index * kPolynomialDegree];
    }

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

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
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
#endif

    __aicore__ inline void SqueezeLocal(
        KeccakLane state[25], uint32_t position, uint32_t rate, AscendC::LocalTensor<uint8_t> output,
        uint32_t outputOffset, uint32_t outputBytes)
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
                (__ubuf__ uint32_t*)single.GetPhyAddr(),
                (__ubuf__ uint32_t*)singleTableBuf_.Get<uint32_t>().GetPhyAddr(),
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
                    words.SetValue(
                        (outputOffset + generated) >> 2, (i & 4U) == 0 ? state[i >> 3].lo : state[i >> 3].hi);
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

    __aicore__ inline void SampleMatrixPolynomial(
        AscendC::LocalTensor<int32_t> polynomial, uint32_t row, uint32_t column)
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
#if PQC_MLDSA_DIRECT_CHALLENGE && defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
        if (cacheEnabled_ && SparseSign()) {
            auto cache = polyCacheBuf_.Get<int32_t>();
#if PQC_MLDSA_SPARSE_WINDOW || PQC_MLDSA_SPARSE_VERIFY == 2
            auto window = sparseWindowBuf_.Get<int32_t>();
            MlDsaSparseWindowInitVF(
                (__ubuf__ int32_t*)window.GetPhyAddr(), (__ubuf__ int32_t*)cache[secretIndex * 256].GetPhyAddr());
            AscendC::PipeBarrier<PIPE_V>();
            MlDsaSparseWindowProductVF(
                (__ubuf__ int32_t*)data.GetPhyAddr(), (__ubuf__ int32_t*)window.GetPhyAddr(),
                (__ubuf__ uint32_t*)cache[kMldsaFlowCpPoly * 256].GetPhyAddr(), tiling_.tau);
#else
            MlDsaSparseProductVF(
                (__ubuf__ int32_t*)data.GetPhyAddr(), (__ubuf__ int32_t*)cache[secretIndex * 256].GetPhyAddr(),
                (__ubuf__ uint32_t*)cache[kMldsaFlowCpPoly * 256].GetPhyAddr(), tiling_.tau);
#endif
            AscendC::PipeBarrier<PIPE_ALL>();
            return;
        }
#endif
        ReadPoly(data, secretIndex);
        ReadPoly(rhs, kMldsaFlowCpPoly);
        AscendC::PipeBarrier<PIPE_ALL>();
        ChallengeProduct(data, rhs, product);
    }
#if PQC_MLDSA_SIGN_KERNEL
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
#endif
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

    __aicore__ inline bool TransformVector(AscendC::LocalTensor<int32_t> values, bool inverse)
    {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
        if (ArithmeticFlag(16)) {
            AscendC::PipeBarrier<PIPE_ALL>();
#if PQC_MLDSA_MONT_NTT
#if PQC_MLDSA_MONT_NTT == 2
            MlDsaMontRegisterNttVF(
                (__ubuf__ int32_t*)values.GetPhyAddr(), (__ubuf__ int32_t*)montRootsBuf_.Get<int32_t>().GetPhyAddr(),
                inverse);
#else
            MlDsaMontNttWideVF(
                (__ubuf__ int32_t*)values.GetPhyAddr(), (__ubuf__ int32_t*)montRootsBuf_.Get<int32_t>().GetPhyAddr(),
                inverse);
#endif
#else
#if PQC_MLDSA_REGISTER_NTT
            if (PQC_MLDSA_REGISTER_NTT_MASK & (inverse ? 2 : 1)) {
                MlDsaRegisterNttVF(
                    (__ubuf__ int32_t*)values.GetPhyAddr(), (__ubuf__ int32_t*)rootsBuf_.Get<int32_t>().GetPhyAddr(),
                    inverse);
            } else
#endif
                MlDsaNttWideVF(
                    (__ubuf__ int32_t*)values.GetPhyAddr(), (__ubuf__ int32_t*)rootsBuf_.Get<int32_t>().GetPhyAddr(),
                    inverse);
#endif
            AscendC::PipeBarrier<PIPE_ALL>();
            return true;
        }
#endif
        return false;
    }
    __aicore__ inline void Forward(AscendC::LocalTensor<int32_t> values)
    {
        if (TransformVector(values, false))
            return;
        auto packed = rhsBuf_.Get<int32_t>();
        auto roots = rootsBuf_.Get<int32_t>();
        auto gather = gatherLutBuf_.Get<uint32_t>();
        auto scratch = scratchBuf_.Get<int32_t>();
        auto term = termBuf_.Get<int32_t>();
        AddModulusIfNegative(values, scratch, term, kQ, kPolynomialDegree);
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
        for (uint32_t stage = 0; stage < kMldsaSmallStageCount; ++stage) {
            const uint32_t lutOffset = stage * kMldsaStagePackedElements;
            const uint32_t rootOffset = kMldsaForwardSmallRootOffset + stage * kMldsaSmallStageElements;
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Gather(packed, values, gather[lutOffset], 0U, kMldsaStagePackedElements);
            AscendC::PipeBarrier<PIPE_ALL>();
            ButterflyVector(packed, packed[kMldsaSmallStageElements], roots[rootOffset], kMldsaSmallStageElements);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Gather(
                values, packed, gather[kMldsaRestoreLutLocalOffset + lutOffset], 0U, kMldsaStagePackedElements);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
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

    __aicore__ inline void Inverse(AscendC::LocalTensor<int32_t> values)
    {
        if (TransformVector(values, true))
            return;
        auto packed = rhsBuf_.Get<int32_t>();
        auto roots = rootsBuf_.Get<int32_t>();
        auto gather = gatherLutBuf_.Get<uint32_t>();
        auto term = termBuf_.Get<int32_t>();
        auto scratch = scratchBuf_.Get<int32_t>();
        for (uint32_t stage = 0; stage < kMldsaSmallStageCount; ++stage) {
            const uint32_t tableStage = kMldsaSmallStageCount - 1 - stage;
            const uint32_t lutOffset = tableStage * kMldsaStagePackedElements;
            const uint32_t rootOffset = kMldsaInverseSmallRootOffset + stage * kMldsaSmallStageElements;
            AscendC::Gather(packed, values, gather[lutOffset], 0U, kMldsaStagePackedElements);
            AscendC::PipeBarrier<PIPE_ALL>();
            InverseButterflyVector(
                packed, packed[kMldsaSmallStageElements], roots[rootOffset], kMldsaSmallStageElements);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Gather(
                values, packed, gather[kMldsaRestoreLutLocalOffset + lutOffset], 0U, kMldsaStagePackedElements);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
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

    __aicore__ inline void Multiply(
        AscendC::LocalTensor<int32_t> output, AscendC::LocalTensor<int32_t> lhs, AscendC::LocalTensor<int32_t> rhs)
    {
        FlowMul(output, lhs, rhs, kPolynomialDegree);
    }

#if PQC_MLDSA_SIGN_KERNEL
    __aicore__ inline uint32_t NextChallengeIndex(
        uint32_t i, uint32_t& squeezePosition, uint32_t& cachedIndex, uint32_t& cachedWord)
    {
        auto single = singleStateBuf_.Get<uint32_t>();
        uint32_t index;
        do {
            if (squeezePosition == kShake256Rate) {
                KeccakSinglePermutation(
                    (__ubuf__ uint32_t*)single.GetPhyAddr(),
                    (__ubuf__ uint32_t*)singleTableBuf_.Get<uint32_t>().GetPhyAddr());
                AscendC::PipeBarrier<PIPE_ALL>();
                squeezePosition = 0;
                cachedIndex = 0xffffffffU;
            }
            uint32_t word = squeezePosition >> 2;
            if (word != cachedIndex) {
                cachedWord = single.GetValue(word);
                cachedIndex = word;
            }
            index = (cachedWord >> ((squeezePosition & 3) * 8)) & 255U;
            ++squeezePosition;
        } while (index > i);
        return index;
    }

    template <bool Sparse>
    __aicore__ inline void DrawChallenge(
        AscendC::LocalTensor<int32_t> polynomial, AscendC::LocalTensor<uint8_t> challenge, uint32_t challengeOffset)
    {
        EnsureSingleTables();
        auto single = singleStateBuf_.Get<uint32_t>();
        if (!(challengeOffset == 256 && ArithmeticFlag(2048) &&
              tiling_.operation == int(MldsaFlowOperation::SignIndependent)))
            DsaChallengeInitVF(
                (__ubuf__ uint32_t*)single.GetPhyAddr(),
                (__ubuf__ uint32_t*)challenge.GetPhyAddr() + challengeOffset / 4, tiling_.ctildeBytes / 4,
                (__ubuf__ uint32_t*)singleTableBuf_.Get<uint32_t>().GetPhyAddr());
        AscendC::PipeBarrier<PIPE_ALL>();
        uint32_t signLo = single.GetValue(0), signHi = single.GetValue(1);
        uint32_t squeezePosition = 8, cachedIndex = 0xffffffffU, cachedWord = 0;
        auto accepted = hashInputBuf_.Get<uint32_t>();
        if constexpr (Sparse)
            AscendC::Duplicate(accepted, 0U, 64);
        else
            AscendC::Duplicate(polynomial, 0, kPolynomialDegree);
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t i = kPolynomialDegree - tiling_.tau; i < uint32_t(kPolynomialDegree); ++i) {
            const uint32_t index = NextChallengeIndex(i, squeezePosition, cachedIndex, cachedWord);
            if constexpr (Sparse) {
                accepted.SetValue(i - (kPolynomialDegree - tiling_.tau), index);
            } else {
                polynomial.SetValue(i, polynomial.GetValue(index));
                polynomial.SetValue(index, (signLo & 1U) ? -1 : 1);
                signLo = (signLo >> 1) | (signHi << 31);
                signHi >>= 1;
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        if constexpr (Sparse) {
            auto cache = polyCacheBuf_.Get<uint32_t>();
            DsaBallVectorVF(
                (__ubuf__ uint32_t*)cache[kMldsaFlowCpPoly * 256].GetPhyAddr(),
                (__ubuf__ uint32_t*)accepted.GetPhyAddr(), tiling_.tau, signLo, signHi);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
    __aicore__ inline void SampleChallenge(
        AscendC::LocalTensor<int32_t> polynomial, AscendC::LocalTensor<uint8_t> challenge, uint32_t challengeOffset)
    {
        DrawChallenge<false>(polynomial, challenge, challengeOffset);
    }
    __aicore__ inline void SampleSparseChallenge(
        AscendC::LocalTensor<int32_t> polynomial, AscendC::LocalTensor<uint8_t> challenge, uint32_t challengeOffset)
    {
        DrawChallenge<true>(polynomial, challenge, challengeOffset);
    }

#else
    __aicore__ inline void SampleChallenge(
        AscendC::LocalTensor<int32_t> polynomial, AscendC::LocalTensor<uint8_t> challenge, uint32_t challengeOffset)
    {
        KeccakLane state[25];
        ClearState(state);
        uint32_t absorbPosition = 0;
        AbsorbLocal(state, absorbPosition, challenge, challengeOffset, tiling_.ctildeBytes, kShake256Rate);
        FinalizeShake(state, absorbPosition, kShake256Rate);
        KeccakF1600(state);
        uint32_t squeezePosition = 0;
        uint32_t signLo = 0;
        uint32_t signHi = 0;
        for (uint32_t i = 0; i < 4; ++i)
            signLo |= static_cast<uint32_t>(ExtractByte(state, i)) << (8 * i);
        for (uint32_t i = 0; i < 4; ++i)
            signHi |= static_cast<uint32_t>(ExtractByte(state, i + 4)) << (8 * i);
        squeezePosition = 8;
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
#endif
    template <bool CheckNorm>
    __aicore__ inline bool DecodeResponse18(
        AscendC::LocalTensor<int32_t> polynomial, AscendC::LocalTensor<uint8_t> packed)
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
                if (CheckNorm && NormFails(coefficient, tiling_.gamma1 - tiling_.beta))
                    invalid = true;
            }
        }
        return invalid;
    }
    template <bool CheckNorm>
    __aicore__ inline bool DecodeResponse20(
        AscendC::LocalTensor<int32_t> polynomial, AscendC::LocalTensor<uint8_t> packed)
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
            if (CheckNorm && (NormFails(coefficient0, tiling_.gamma1 - tiling_.beta) ||
                              NormFails(coefficient1, tiling_.gamma1 - tiling_.beta)))
                invalid = true;
        }
        return invalid;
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
        const bool invalid = tiling_.zPackedBytes == 576 ? DecodeResponse18<true>(polynomial, packed) :
                                                           DecodeResponse20<true>(polynomial, packed);
        AscendC::PipeBarrier<PIPE_ALL>();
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
#if PQC_MLDSA_SIGN_KERNEL

            EnsureSingleTables();
            const uint32_t padded = (bytes / kShake256Rate + 1) * kShake256Rate;
            input.SetValue(bytes, 0x1f);
            input.SetValue(padded - 1, input.GetValue(padded - 1) ^ 0x80);
            AscendC::PipeBarrier<PIPE_ALL>();
            DsaChallengeHashVF(
                (__ubuf__ uint32_t*)input.GetPhyAddr(),
                (__ubuf__ uint32_t*)singleStateBuf_.Get<uint32_t>().GetPhyAddr(),
                (__ubuf__ uint32_t*)singleTableBuf_.Get<uint32_t>().GetPhyAddr(),
                (__ubuf__ uint32_t*)seed.GetPhyAddr() + 64, padded / 4, tiling_.ctildeBytes / 4, kShake256Rate / 4);
            AscendC::PipeBarrier<PIPE_ALL>();
#else
            HashLocalPadded(bytes, seed, 256, tiling_.ctildeBytes);
#endif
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

    __aicore__ inline void UnpackEta(int32_t packedOffset, AscendC::LocalTensor<int32_t> polynomial)
    {
#if PQC_MLDSA_VECTOR_IO && defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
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
#if PQC_MLDSA_VECTOR_IO && defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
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
            DecodeResponse18<false>(polynomial, packed);
        else
            DecodeResponse20<false>(polynomial, packed);
    }

    __aicore__ inline bool MakeHint(int32_t low, int32_t high)
    {
        return low > tiling_.gamma2 || low < -tiling_.gamma2 || (low == -tiling_.gamma2 && high != 0);
    }

    __aicore__ inline void PackZ(
        int32_t row, AscendC::LocalTensor<int32_t> polynomial, AscendC::LocalTensor<uint8_t> packed)
    {
#if PQC_MLDSA_VECTOR_IO && defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
        MlDsaPackZVF(
            (__ubuf__ uint32_t*)packed.GetPhyAddr(), (__ubuf__ int32_t*)polynomial.GetPhyAddr(),
            tiling_.zPackedBytes == 576 ? 18 : 20, tiling_.gamma1);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(signature_[tiling_.ctildeBytes + row * tiling_.zPackedBytes], packed, tiling_.zPackedBytes);
        AscendC::PipeBarrier<PIPE_ALL>();
        return;
#endif
        if (tiling_.zPackedBytes == 576) {
            for (int32_t group = 0; group < 64; ++group) {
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
        } else {
            for (int32_t group = 0; group < 128; ++group) {
                const uint32_t t0 = static_cast<uint32_t>(tiling_.gamma1 - polynomial.GetValue(group * 2));
                const uint32_t t1 = static_cast<uint32_t>(tiling_.gamma1 - polynomial.GetValue(group * 2 + 1));
                const int32_t base = group * 5;
                packed.SetValue(base, static_cast<uint8_t>(t0));
                packed.SetValue(base + 1, static_cast<uint8_t>(t0 >> 8));
                packed.SetValue(base + 2, static_cast<uint8_t>((t0 >> 16) | (t1 << 4)));
                packed.SetValue(base + 3, static_cast<uint8_t>(t1 >> 4));
                packed.SetValue(base + 4, static_cast<uint8_t>(t1 >> 12));
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(signature_[tiling_.ctildeBytes + row * tiling_.zPackedBytes], packed, tiling_.zPackedBytes);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline int32_t CountHints(
        AscendC::LocalTensor<int32_t> data, AscendC::LocalTensor<int32_t> rhs, bool& vectorHints)
    {
        int32_t hintCount = 0;
#if PQC_MLDSA_VECTOR_IO && defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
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
        }
#endif
        if (!vectorHints)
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
    __aicore__ inline void StoreHints(
        AscendC::LocalTensor<uint8_t> packed, AscendC::LocalTensor<int32_t> data, AscendC::LocalTensor<int32_t> rhs,
        bool vectorHints, int32_t hintCount)
    {
        AscendC::Duplicate(packed.ReinterpretCast<uint32_t>(), 0U, 24);
        AscendC::PipeBarrier<PIPE_ALL>();
        int32_t output = 0;
#if PQC_MLDSA_VECTOR_IO
        if (vectorHints) {
            for (int32_t i = 0; i < hintCount; ++i)
                packed.SetValue(i, uint8_t(hintCompactBuf_.Get<uint32_t>().GetValue(i)));
            for (int32_t row = 0; row < tiling_.k; ++row)
                packed.SetValue(tiling_.omega + row, uint8_t(hintCompactBuf_.Get<uint32_t>().GetValue(128 + row * 8)));
        } else
#endif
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
        // The backing allocation includes aligned padding for every parameter
        // set; only signatureBytes are copied back to the caller.
        AscendC::PipeBarrier<PIPE_ALL>();
        const int32_t hintOffset = tiling_.ctildeBytes + tiling_.l * tiling_.zPackedBytes;
        const int32_t hintCopyBytes = ((tiling_.omega + tiling_.k + 31) / 32) * 32;
        AscendC::DataCopy(signature_[hintOffset], packed, hintCopyBytes);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline bool PackSign(
        AscendC::LocalTensor<uint8_t> seed, AscendC::LocalTensor<uint8_t> packed, AscendC::LocalTensor<int32_t> data,
        AscendC::LocalTensor<int32_t> rhs)
    {
        bool vectorHints = false;
        const int32_t hintCount = CountHints(data, rhs, vectorHints);
        if (hintCount > tiling_.omega)
            return false;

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
        StoreHints(packed, data, rhs, vectorHints, hintCount);
        return true;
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

    __aicore__ inline bool ResponseNorm(
        AscendC::LocalTensor<int32_t> accumulator, AscendC::LocalTensor<int32_t> correction, int32_t bound,
        uint32_t mode)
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
#if PQC_MLDSA_DUAL_Y && defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    template <int Count>
    __aicore__ inline void SampleYGroup(
        uint16_t nonce, int32_t column, AscendC::LocalTensor<uint8_t> seed, AscendC::LocalTensor<int32_t> data)
    {
        EnsureSingleTables();
        auto input = hashInputBuf_.Get<uint32_t>();
        AscendC::Duplicate(input, 0U, (Count > 4 ? 1536 : 768));
        AscendC::PipeBarrier<PIPE_ALL>();
        auto bytes = hashInputBuf_.Get<uint8_t>();
        for (int side = 0; side < Count; ++side)
            AscendC::DataCopy(bytes[side * 256], seed[192], 64);
        AscendC::PipeBarrier<PIPE_ALL>();
        for (int side = 0; side < Count; ++side) {
            input.SetValue(side * 64 + 16, uint32_t(uint16_t(nonce + side)) | 0x1f0000U);
            input.SetValue(side * 64 + 33, 0x80000000U);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        KeccakMaskSqueeze<Count>(
            (__ubuf__ uint32_t*)input.GetPhyAddr(), (__ubuf__ uint32_t*)singleTableBuf_.Get<uint32_t>().GetPhyAddr(),
            tiling_.zPackedBytes / 4);
        AscendC::PipeBarrier<PIPE_ALL>();
#if PQC_MLDSA_SIGN_KERNEL
        auto cache = polyCacheBuf_.Get<int32_t>();
#endif
        for (int side = 0; side < Count; ++side) {
#if PQC_MLDSA_SIGN_KERNEL
            DsaExpandMaskNttVF(
                (__ubuf__ int32_t*)cache[(kMldsaFlowYPoly + column + side) * 256].GetPhyAddr(),
                (__ubuf__ int32_t*)cache[(kMldsaFlowYHatPoly + column + side) * 256].GetPhyAddr(),
                (__ubuf__ uint32_t*)input[side * (Count == 2 ? 256 : 192)].GetPhyAddr(),
                (__ubuf__ int32_t*)montRootsBuf_.Get<int32_t>().GetPhyAddr(), tiling_.zPackedBytes == 576 ? 18 : 20);
#else

            MlDsaUnpackVF(
                (__ubuf__ int32_t*)data.GetPhyAddr(),
                (__ubuf__ uint32_t*)input[side * (Count == 4 ? 192 : 256)].GetPhyAddr(),
                (__ubuf__ int32_t*)scratchBuf_.Get<int32_t>().GetPhyAddr(), tiling_.zPackedBytes == 576 ? 18 : 20);
            AscendC::PipeBarrier<PIPE_ALL>();
            WritePoly(kMldsaFlowYPoly + column + side, data);
            AscendC::PipeBarrier<PIPE_ALL>();
            Forward(data);
            WritePoly(kMldsaFlowYHatPoly + column + side, data);
#endif
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
#endif
    __aicore__ inline void SampleMask(
        uint16_t kappa, AscendC::LocalTensor<uint8_t> seed, AscendC::LocalTensor<uint8_t> packed,
        AscendC::LocalTensor<int32_t> data)
    {
        // ExpandMask and preserve both y and NTT(y). The dedicated YHat slots
        // keep the expanded matrix immutable across rejection attempts.
        int32_t column = 0;
#if PQC_MLDSA_DUAL_Y && defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
        if (cacheEnabled_ && ArithmeticFlag(2048) && ArithmeticFlag(512)) {
#if PQC_MLDSA_MANY_Y
            if (manyYEnabled_ && tiling_.l == 5) {
                SampleYGroup<5>(kappa, 0, seed, data);
                column = 5;
            } else if (manyYEnabled_ && tiling_.l == 7) {
                SampleYGroup<7>(kappa, 0, seed, data);
                column = 7;
            }
#endif
#if PQC_MLDSA_QUAD_Y
            for (; column + 3 < tiling_.l; column += 4)
                SampleYGroup<4>(uint16_t(kappa + column), column, seed, data);
#endif
            for (; column + 1 < tiling_.l; column += 2)
                SampleYGroup<2>(uint16_t(kappa + column), column, seed, data);
        }
#endif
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
    __aicore__ inline void MultiplyRow(
        int32_t row, int32_t vectorBase, AscendC::LocalTensor<int32_t> data, AscendC::LocalTensor<int32_t> rhs,
        AscendC::LocalTensor<int32_t> accumulator, AscendC::LocalTensor<int32_t> product,
        AscendC::LocalTensor<int32_t> scratch, AscendC::LocalTensor<int32_t> term)
    {
#if PQC_MLDSA_FUSED_DOT && defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
        if (cacheEnabled_) {
            auto cache = polyCacheBuf_.Get<int32_t>();
            MlDsaMatrixDotVF(
                (__ubuf__ int32_t*)accumulator.GetPhyAddr(),
                (__ubuf__ int32_t*)cache[(kMldsaFlowMatrixPoly + row * tiling_.l) * 256].GetPhyAddr(),
                (__ubuf__ int32_t*)cache[vectorBase * 256].GetPhyAddr(), tiling_.l);
            AscendC::PipeBarrier<PIPE_ALL>();
        } else
#endif
        {
            AscendC::Duplicate(accumulator, 0, kPolynomialDegree);
            for (int32_t column = 0; column < tiling_.l; ++column) {
                ReadPoly(data, kMldsaFlowMatrixPoly + row * tiling_.l + column);
                ReadPoly(rhs, vectorBase + column);
                AscendC::PipeBarrier<PIPE_ALL>();
                Multiply(product, data, rhs);
                AddMod(accumulator, accumulator, product, scratch, term, kQ, kPolynomialDegree);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
    }
    __aicore__ inline void ComputeCommitment(
        AscendC::LocalTensor<uint8_t> packed, AscendC::LocalTensor<int32_t> data, AscendC::LocalTensor<int32_t> rhs,
        AscendC::LocalTensor<int32_t> accumulator, AscendC::LocalTensor<int32_t> product,
        AscendC::LocalTensor<int32_t> scratch, AscendC::LocalTensor<int32_t> term)
    {
        // w = invNTT(A_hat .* y_hat), followed by coefficient-domain
        // decomposition. Both halves remain device-resident for rejection and
        // hint generation.
        for (int32_t row = 0; row < tiling_.k; ++row) {
            MultiplyRow(row, kMldsaFlowYHatPoly, data, rhs, accumulator, product, scratch, term);
            Inverse(accumulator);
            CanonicalizeSigned(accumulator, scratch, term, kQ, kPolynomialDegree);
            AscendC::PipeBarrier<PIPE_ALL>();
            SplitPolynomial(accumulator, data, rhs);
            AscendC::PipeBarrier<PIPE_ALL>();
            WritePoly(kMldsaFlowW0Poly + row, data);
            WritePoly(kMldsaFlowW1Poly + row, rhs);
            AscendC::PipeBarrier<PIPE_ALL>();
            PackW1(row, rhs, packed);
        }
    }
    __aicore__ inline void CacheChallenge(
        AscendC::LocalTensor<int32_t> data, AscendC::LocalTensor<int32_t> rhs, bool sparse, bool clear)
    {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
        if (sparse) {
            if (clear) {
                AscendC::Duplicate(rhs, 0, kPolynomialDegree);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            MlDsaSparseListVF((__ubuf__ int32_t*)data.GetPhyAddr(), (__ubuf__ uint32_t*)rhs.GetPhyAddr());
            AscendC::PipeBarrier<PIPE_ALL>();
            WritePoly(kMldsaFlowCpPoly, rhs);
        } else
#endif
        {
            Forward(data);
            WritePoly(kMldsaFlowCpPoly, data);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }
#if !PQC_MLDSA_SIGN_KERNEL
    __aicore__ inline bool CheckZResponse(
        AscendC::LocalTensor<int32_t> data, AscendC::LocalTensor<int32_t> rhs,
        AscendC::LocalTensor<int32_t> accumulator, AscendC::LocalTensor<int32_t> product)
    {
        // z = y + invNTT(c_hat .* s1_hat), rejecting before any candidate is
        // published. Accepted z overwrites dead y in the workspace.
        for (int32_t row = 0; row < tiling_.l; ++row) {
            ChallengeProductFromCache(data, rhs, product, kMldsaFlowS1Poly + row);
            ReadPoly(accumulator, kMldsaFlowYPoly + row);
            AscendC::PipeBarrier<PIPE_ALL>();
            bool invalid = false;
            if (ArithmeticFlag(64))
                invalid = ResponseNorm(accumulator, data, tiling_.gamma1 - tiling_.beta, 0);
            else
                for (int32_t i = 0; i < kPolynomialDegree; ++i) {
                    const int32_t value = ReduceSigned(accumulator.GetValue(i) + ReduceSigned(data.GetValue(i)));
                    accumulator.SetValue(i, value);
                    if (NormFails(value, tiling_.gamma1 - tiling_.beta))
                        invalid = true;
                }
            if (invalid)
                return false;
            AscendC::PipeBarrier<PIPE_ALL>();
            WritePoly(kMldsaFlowYPoly + row, accumulator);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        return true;
    }
    __aicore__ inline bool CheckLowResponse(
        AscendC::LocalTensor<int32_t> data, AscendC::LocalTensor<int32_t> rhs,
        AscendC::LocalTensor<int32_t> accumulator, AscendC::LocalTensor<int32_t> product)
    {
        // Form w0-cs2+ct0 and apply both remaining norm gates exactly as the
        // allowed Round-3/FIPS alternative used by the portable reference.
        for (int32_t row = 0; row < tiling_.k; ++row) {
            ChallengeProductFromCache(data, rhs, product, kMldsaFlowS2Poly + row);
            ReadPoly(accumulator, kMldsaFlowW0Poly + row);
            AscendC::PipeBarrier<PIPE_ALL>();
            bool invalid = false;
            if (ArithmeticFlag(64))
                invalid = ResponseNorm(accumulator, data, tiling_.gamma2 - tiling_.beta, 1);
            else
                for (int32_t i = 0; i < kPolynomialDegree; ++i) {
                    const int32_t value = ReduceSigned(accumulator.GetValue(i) - ReduceSigned(data.GetValue(i)));
                    accumulator.SetValue(i, value);
                    if (NormFails(value, tiling_.gamma2 - tiling_.beta))
                        invalid = true;
                }
            if (invalid)
                return false;

            ChallengeProductFromCache(data, rhs, product, kMldsaFlowT0Poly + row);
            AscendC::PipeBarrier<PIPE_ALL>();
            invalid = false;
            if (ArithmeticFlag(64))
                invalid = ResponseNorm(accumulator, data, tiling_.gamma2, 2);
            else
                for (int32_t i = 0; i < kPolynomialDegree; ++i) {
                    const int32_t correction = ReduceSigned(data.GetValue(i));
                    if (NormFails(correction, tiling_.gamma2))
                        invalid = true;
                    accumulator.SetValue(i, ReduceSigned(accumulator.GetValue(i) + correction));
                }
            if (invalid)
                return false;
            AscendC::PipeBarrier<PIPE_ALL>();
            WritePoly(kMldsaFlowW0Poly + row, accumulator);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        return true;
    }
#endif
    __aicore__ inline bool TrySignCandidate(
        uint16_t kappa, AscendC::LocalTensor<uint8_t> seed, AscendC::LocalTensor<uint8_t> packed,
        AscendC::LocalTensor<int32_t> data, AscendC::LocalTensor<int32_t> rhs,
        AscendC::LocalTensor<int32_t> accumulator, AscendC::LocalTensor<int32_t> product,
        AscendC::LocalTensor<int32_t> scratch, AscendC::LocalTensor<int32_t> term)
    {
        SampleMask(kappa, seed, packed, data);
        ComputeCommitment(packed, data, rhs, accumulator, product, scratch, term);
        HashSignChallenge(seed, packed);
#if PQC_MLDSA_SIGN_KERNEL
        SampleSparseChallenge(data, seed, 256);

        // Fused convolution, response update, and norm gate. Preserve the
        // polynomial order and first accepted nonce of the reference path.
        for (int row = 0; row < tiling_.l; ++row)
            if (SparseResponse(kMldsaFlowS1Poly + row, kMldsaFlowYPoly + row, tiling_.gamma1 - tiling_.beta, 0))
                return false;
        for (int row = 0; row < tiling_.k; ++row) {
            if (SparseResponse(kMldsaFlowS2Poly + row, kMldsaFlowW0Poly + row, tiling_.gamma2 - tiling_.beta, 1))
                return false;
            if (SparseResponse(kMldsaFlowT0Poly + row, kMldsaFlowW0Poly + row, tiling_.gamma2, 2))
                return false;
        }
#else
        SampleChallenge(data, seed, 256);
        CacheChallenge(data, rhs, SparseSign(), false);
        if (!CheckZResponse(data, rhs, accumulator, product) || !CheckLowResponse(data, rhs, accumulator, product))
            return false;
#endif

        return PackSign(seed, packed, data, rhs);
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

    __aicore__ inline bool LoadVerificationInput(
        AscendC::LocalTensor<uint8_t> seed, AscendC::LocalTensor<uint8_t> packed, AscendC::LocalTensor<int32_t> data)
    {
        for (int32_t i = 0; i < tiling_.ctildeBytes; ++i)
            seed.SetValue(128 + i, signature_.GetValue(i));
        HashPublicKeyAndMessage(seed);
        if (tiling_.maxAttempts != 0) {
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(workspaceBytes_[kVerifyDebugOffset], seed, 192);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        for (int32_t row = 0; row < tiling_.l; ++row) {
            if (UnpackZ(row, data, packed)) {
                PublishStatus(101 + row, 0);
                return false;
            }
            if (ArithmeticFlag(32768))
                continue;
            Forward(data);
            AscendC::PipeBarrier<PIPE_ALL>();
            WritePoly(kMldsaFlowYPoly + row, data);
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        SampleChallenge(data, seed, 128);
        return true;
    }
    __aicore__ inline void SubtractChallenge(
        int32_t row, bool sparseVerify, AscendC::LocalTensor<int32_t> data, AscendC::LocalTensor<int32_t> rhs,
        AscendC::LocalTensor<int32_t> accumulator, AscendC::LocalTensor<int32_t> product,
        AscendC::LocalTensor<int32_t> scratch, AscendC::LocalTensor<int32_t> term)
    {
#if PQC_MLDSA_SPARSE_VERIFY && defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
        if (sparseVerify) {
            Inverse(accumulator);
            UnpackT1(row, data);
            AscendC::PipeBarrier<PIPE_ALL>();
            auto cache = polyCacheBuf_.Get<int32_t>();
#if PQC_MLDSA_SPARSE_VERIFY == 2
            auto window = sparseWindowBuf_.Get<int32_t>();
            MlDsaSparseWindowInitVF((__ubuf__ int32_t*)window.GetPhyAddr(), (__ubuf__ int32_t*)data.GetPhyAddr());
            AscendC::PipeBarrier<PIPE_V>();
            MlDsaSparseWindowProductVF(
                (__ubuf__ int32_t*)product.GetPhyAddr(), (__ubuf__ int32_t*)window.GetPhyAddr(),
                (__ubuf__ uint32_t*)cache[kMldsaFlowCpPoly * 256].GetPhyAddr(), tiling_.tau);
#else
            MlDsaSparseProductVF(
                (__ubuf__ int32_t*)product.GetPhyAddr(), (__ubuf__ int32_t*)data.GetPhyAddr(),
                (__ubuf__ uint32_t*)cache[kMldsaFlowCpPoly * 256].GetPhyAddr(), tiling_.tau);
#endif
            AscendC::PipeBarrier<PIPE_ALL>();
            MlDsaSparseVerifySubtractVF(
                (__ubuf__ int32_t*)accumulator.GetPhyAddr(), (__ubuf__ int32_t*)product.GetPhyAddr());
            AscendC::PipeBarrier<PIPE_ALL>();
        } else
#endif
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
    }
    __aicore__ inline bool RecoverHighBits(
        AscendC::LocalTensor<uint8_t> packed, bool sparseVerify, AscendC::LocalTensor<int32_t> data,
        AscendC::LocalTensor<int32_t> rhs, AscendC::LocalTensor<int32_t> accumulator,
        AscendC::LocalTensor<int32_t> product, AscendC::LocalTensor<int32_t> scratch,
        AscendC::LocalTensor<int32_t> term)
    {
        for (int32_t row = 0; row < tiling_.k; ++row) {
            MultiplyRow(row, kMldsaFlowYPoly, data, rhs, accumulator, product, scratch, term);
            SubtractChallenge(row, sparseVerify, data, rhs, accumulator, product, scratch, term);
            if (!DecodeHints(row, rhs)) {
                PublishStatus(201 + row, 0);
                return false;
            }
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
            if (ArithmeticFlag(128)) {
                AscendC::PipeBarrier<PIPE_ALL>();
                MlDsaRoundVF(
                    (__ubuf__ int32_t*)accumulator.GetPhyAddr(), (__ubuf__ int32_t*)accumulator.GetPhyAddr(),
                    (__ubuf__ int32_t*)rhs.GetPhyAddr(), tiling_.gamma2, 1);
                AscendC::PipeBarrier<PIPE_ALL>();
            } else
#endif
                for (int32_t i = 0; i < kPolynomialDegree; ++i) {
                    accumulator.SetValue(i, UseHint(accumulator.GetValue(i), rhs.GetValue(i), tiling_.gamma2));
                }
            PackW1(row, accumulator, packed);
        }
        return true;
    }
    __aicore__ inline void CheckDigest(AscendC::LocalTensor<uint8_t> seed, AscendC::LocalTensor<uint8_t> packed)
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
        int32_t mismatch = 0;
        for (int32_t i = 0; i < tiling_.ctildeBytes; ++i)
            mismatch |= static_cast<int32_t>(seed.GetValue(128 + i) ^ seed.GetValue(192 + i));
        PublishStatus(mismatch == 0 ? 0 : 301, 0);
    }
    __aicore__ inline void Verify()
    {
        auto seed = seedBuf_.Get<uint8_t>();
        auto packed = packedBuf_.Get<uint8_t>();
        auto data = dataBuf_.Get<int32_t>();
        auto rhs = rhsBuf_.Get<int32_t>();
        auto accumulator = accumulatorBuf_.Get<int32_t>();
        auto product = productBuf_.Get<int32_t>();
        auto scratch = scratchBuf_.Get<int32_t>();
        auto term = termBuf_.Get<int32_t>();

        if (!LoadVerificationInput(seed, packed, data))
            return;
            // The challenge is public. Keep its sparse coefficient-domain list,
            // so invNTT(A*z)-c*(t1<<13) needs no challenge/t1 forward transforms.
#if PQC_MLDSA_SPARSE_VERIFY && defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
        const bool sparseVerify =
            cacheEnabled_ && tiling_.operation == static_cast<int>(MldsaFlowOperation::VerifyIndependent);
#else
        const bool sparseVerify = false;
#endif
        CacheChallenge(data, rhs, sparseVerify, true);
        if (RecoverHighBits(packed, sparseVerify, data, rhs, accumulator, product, scratch, term))
            CheckDigest(seed, packed);
    }

private:
    PqcMldsaFlowTiling tiling_{};
    AscendC::TPipe pipe_;
    bool singleReady_ = false;
#if PQC_MLDSA_MANY_Y
    bool manyYEnabled_ = false;
#endif
    __aicore__ inline uint32_t HashInputBytes() const
    {
#if PQC_MLDSA_MANY_Y
        return manyYEnabled_ ? 6144 : 3072;
#else
        return 3072;
#endif
    }
#if PQC_MLDSA_VECTOR_IO
    AscendC::TBuf<AscendC::TPosition::VECCALC> hintCompactBuf_;
#endif
    bool cacheEnabled_ = false;
    AscendC::TBuf<AscendC::TPosition::VECCALC> polyCacheBuf_;
#if PQC_MLDSA_MONT_NTT
    AscendC::TBuf<AscendC::TPosition::VECCALC> montRootsBuf_;
#endif
#if PQC_MLDSA_SPARSE_WINDOW || PQC_MLDSA_SPARSE_VERIFY == 2
    AscendC::TBuf<AscendC::TPosition::VECCALC> sparseWindowBuf_;
#endif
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
};

} // namespace ascend_pqc

// Independent-request scheduling needs no cross-AIV barriers. Logical blocks
// beyond the physical AIV count are scheduled as earlier requests complete.
extern "C" __global__ __aicore__ void mldsa_flow_independent_batch(
    GM_ADDR message, GM_ADDR context, GM_ADDR key, GM_ADDR signature, GM_ADDR randomness, GM_ADDR workspace,
    GM_ADDR roots, GM_ADDR status, PqcMldsaFlowTiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int request = AscendC::GetBlockIdx();
    if (request >= tiling.coreCount)
        return;
    const bool sign = tiling.operation == static_cast<int>(ascend_pqc::MldsaFlowOperation::SignIndependent);
    const int keyStride = sign ? tiling.secretKeyBytes : tiling.publicKeyBytes;
    const int signatureStride = (tiling.signatureBytes + 31) & ~31;
    const int messageStride = (tiling.messageBytes + 31) & ~31;
    const int contextStride = (tiling.contextBytes + 31) & ~31;
    const uint64_t index = static_cast<uint64_t>(request);
    tiling.profile = 0;
    tiling.coreCount = 1;
    ascend_pqc::MlDsaFlowKernel kernel;
    kernel.Init(
        message + index * messageStride, context + index * contextStride, key + index * keyStride,
        signature + index * signatureStride, randomness + index * 32,
        workspace + index * ascend_pqc::kMldsaFlowWorkspaceBytes, roots, status + index * 512, tiling);
    kernel.ProcessIndependent();
    kernel.EraseHashScratch();
}
