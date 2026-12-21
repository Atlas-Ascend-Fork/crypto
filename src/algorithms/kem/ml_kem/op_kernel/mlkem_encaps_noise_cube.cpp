/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_operator.h"
#include "c_api/asc_simd.h"
#define PQC_MLKEM_TILING_FN __aicore__ inline
#include "../op_host/mlkem_flow_tiling.hpp"
#include "../../../../math/pqc/op_host/cube_small_tiling.hpp"
#define PQC_ENCAPS_FN __aicore__ inline
#include "../op_host/mlkem_encaps_noise_tiling.hpp"
#include "../../../../primitives/keccak/op_host/pqc/sha3_tiling.hpp"
// This entry preserves the selected 64-state noise permutation schedule.
#ifdef PQC_BATCH_PERMUTATION_MODE
#undef PQC_BATCH_PERMUTATION_MODE
#endif
#define PQC_BATCH_PERMUTATION_MODE 8
#include "../../../../primitives/keccak/op_kernel/pqc/batch_permutation.hpp"
#include "../../../../math/pqc/op_kernel/matrix_seed_init.hpp"
#include "../../../../math/pqc/op_kernel/cube_small_vf.hpp"
#ifndef PQC_NOISE_CUBE_PIPELINE
#define PQC_NOISE_CUBE_PIPELINE 0
#endif

#include "../../../../math/pqc/op_kernel/noise_cube_buffers.hpp"
#include "mlkem_noise_seed.hpp"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace {
using namespace AscendC;
constexpr FixpipeConfig NoiseCubeToUb{CO2Layout::ROW_MAJOR, true};

// Keep signed CBD coefficients in their original 64-stream SoA layout. The
// only consumers are the half encoder below and the final UB erasure.
__simd_vf__ inline void NoiseCubeCbd(__ubuf__ uint32_t* prf, __ubuf__ int32_t* poly, uint32_t eta)
{
    using namespace AscendC::Reg;
    MaskReg mask = CreateMask<uint32_t>();
#pragma nounroll
    for (uint16_t i = 0; i < (eta == 2 ? 32 : 64); ++i) {
        RegTensor<uint32_t> a, b, c, d, u, v;
        if (eta == 2) {
            LoadAlign(a, prf + i * 64);
            Duplicate(c, 0x55555555U);
            And(d, a, c, mask);
            ShiftRights(a, a, int16_t(1), mask);
            And(a, a, c, mask);
            Add(d, d, a, mask);
        } else {
            const uint16_t pos = i * 3, shift = (pos % 4) * 8;
            LoadAlign(a, prf + (pos / 4) * 64);
            ShiftRights(u, a, int16_t(shift), mask);
            if (shift > 8) {
                LoadAlign(b, prf + (pos / 4 + 1) * 64);
                ShiftLefts(b, b, int16_t(32 - shift), mask);
                Or(u, u, b, mask);
            }
            Duplicate(c, 0x249249U);
            And(d, u, c, mask);
            ShiftRights(a, u, int16_t(1), mask);
            And(a, a, c, mask);
            Add(d, d, a, mask);
            ShiftRights(a, u, int16_t(2), mask);
            And(a, a, c, mask);
            Add(d, d, a, mask);
        }
#pragma unroll
        for (uint16_t j = 0; j < (eta == 2 ? 8 : 4); ++j) {
            const uint16_t step = eta == 2 ? 4 : 6;
            ShiftRights(u, d, int16_t(step * j), mask);
            ShiftRights(v, d, int16_t(step * j + eta), mask);
            Duplicate(c, uint32_t((1U << eta) - 1));
            And(u, u, c, mask);
            And(v, v, c, mask);
            RegTensor<int32_t> x;
            Sub(x, (RegTensor<int32_t>&)u, (RegTensor<int32_t>&)v, mask);
            StoreAlign(poly + (i * (eta == 2 ? 8 : 4) + j) * 64, x, mask);
        }
    }
}

// CBD values are integers in [-3,3]. Form their exact IEEE half bits with
// integer selects, avoiding both a dense transpose and a float conversion.
__simd_callee__ inline void NoiseCubeHalfBits(
    AscendC::Reg::RegTensor<uint32_t>& bits, AscendC::Reg::RegTensor<int32_t>& value, AscendC::Reg::MaskReg& mask)
{
    using namespace AscendC::Reg;
    RegTensor<int32_t> sign, absolute;
    RegTensor<uint32_t> c, a, z, second, third;
    ShiftRights(sign, value, int16_t(31), mask);
    Xor(absolute, value, sign, mask);
    Sub(absolute, absolute, sign, mask);
    a = (RegTensor<uint32_t>&)absolute;
    Duplicate(bits, 0x3c00U);
    Duplicate(second, 0x4000U);
    Duplicate(third, 0x4200U);
    MaskReg useSecond, useThird, isZero;
    Compares<uint32_t, CMPMODE::GE>(useSecond, a, 2U, mask);
    Compares<uint32_t, CMPMODE::EQ>(useThird, a, 3U, mask);
    Compares<uint32_t, CMPMODE::EQ>(isZero, a, 0U, mask);
    Select(bits, second, bits, useSecond);
    Select(bits, third, bits, useThird);
    Duplicate(z, 0U);
    Select(bits, z, bits, isZero);
    Duplicate(c, 0x8000U);
    And(c, c, (RegTensor<uint32_t>&)sign, mask);
    Or(bits, bits, c, mask);
}

// NZ is [K/16][M][16 K]. Each row is one parity half of a polynomial.
// Pair adjacent half values into a uint32 store, so no intermediate dense
// int32/FP16 tensor or numerical cast is needed. Invalid noise lanes are zero.
__simd_vf__ inline void NoiseCubePack(
    __ubuf__ uint32_t* packed, __ubuf__ int32_t* soa, uint32_t rows, uint32_t firstRow, uint32_t active)
{
    using namespace AscendC::Reg;
    MaskReg mask = CreateMask<uint32_t>();
#pragma nounroll
    for (uint16_t off = 0; off < rows * 64; off += 64) {
        RegTensor<uint32_t> row, k, c, index, poly, parity, lo, hi, zero;
        RegTensor<int32_t> a, b;
        ascend_pqc::NoiseCubeCoordinates(row, k, rows, firstRow, off, mask);
        Duplicate(c, 1U);
        And(parity, row, c, mask);
        ShiftRights(poly, row, int16_t(1), mask);
        ShiftLefts(k, k, int16_t(1), mask);
        Add(k, k, parity, mask);
        ShiftLefts(index, k, int16_t(6), mask);
        Add(index, index, poly, mask);
        Gather(a, soa, index, mask);
        Adds(index, index, 128U, mask);
        Gather(b, soa, index, mask);
        MaskReg valid;
        Compares<uint32_t, CMPMODE::LT>(valid, poly, active, mask);
        Duplicate(zero, 0U);
        Select(a, a, (RegTensor<int32_t>&)zero, valid);
        Select(b, b, (RegTensor<int32_t>&)zero, valid);
        NoiseCubeHalfBits(lo, a, mask);
        NoiseCubeHalfBits(hi, b, mask);
        ShiftLefts(hi, hi, int16_t(16), mask);
        Or(lo, lo, hi, mask);
        StoreAlign(packed + off, lo, mask);
    }
}

__simd_vf__ inline void NoiseCubeInterleave(__ubuf__ int32_t* output, __ubuf__ int32_t* parityRows, uint32_t count)
{
    using namespace AscendC::Reg;
    MaskReg mask = CreateMask<uint32_t>();
#pragma nounroll
    for (uint16_t off = 0; off < count; off += 64) {
        RegTensor<uint32_t> index, linear, poly, parity, k, c;
        RegTensor<int32_t> value;
        Arange((RegTensor<int32_t>&)linear, int32_t(0));
        Adds(linear, linear, uint32_t(off), mask);
        ShiftRights(poly, linear, int16_t(8), mask);
        ShiftLefts(poly, poly, int16_t(8), mask);
        Duplicate(c, 1U);
        And(parity, linear, c, mask);
        ShiftLefts(parity, parity, int16_t(7), mask);
        Duplicate(c, 255U);
        And(k, linear, c, mask);
        ShiftRights(k, k, int16_t(1), mask);
        Add(index, poly, parity, mask);
        Add(index, index, k, mask);
        Gather(value, parityRows, index, mask);
        StoreAlign(output + off, value, mask);
    }
}

// Keep resource and event helpers optimized so AscendC can lower the mixed
// instruction operands; explicit nounroll loops bound the scheduling code.
#pragma clang optimize on
class KemEncapsNoiseCube : public ascend_pqc::NoiseCubeBuffers {
    TBuf<TPosition::VECCALC> stateB, tempB, rcB, seedB, prfB, polyB, packedB, lowB, resultB, outputB;
    PqcMlkemFlowTiling flow;
    PqcCubeSmallTiling cube;
    PqcMlkemEncapsNoiseTiling enc;
    uint32_t peerLow[2]{};

public:
    __aicore__ inline void Init(
        GM_ADDR scratch, GM_ADDR weights, PqcMlkemFlowTiling f, PqcCubeSmallTiling c, PqcMlkemEncapsNoiseTiling e)
    {
        flow = f;
        cube = c;
        enc = e;
        m = c.tile / 2;
        elements = m * 128;
        inputBytes = elements * 2;
        BindExchange(scratch);
        InitBuffers();
        LoadWeights(weights);
        ExchangeAddresses();
    }
    __aicore__ inline void InitBuffers()
    {
        pipe.InitBuffer(a1, 2 * inputBytes * (PQC_NOISE_CUBE_PIPELINE ? 2 : 1));
        pipe.InitBuffer(a2, 2 * inputBytes);
        pipe.InitBuffer(b1, 128 * 128 * 2);
        pipe.InitBuffer(b2, 128 * 128 * 2);
        pipe.InitBuffer(c2, m * 64 * 4);
        pipe.InitBuffer(stateB, 12800);
        pipe.InitBuffer(tempB, PQC_BATCH_TEMP_WORDS * 4);
        pipe.InitBuffer(rcB, 512);
        pipe.InitBuffer(seedB, 1024);
        pipe.InitBuffer(prfB, 12288);
        pipe.InitBuffer(polyB, 65536);
        pipe.InitBuffer(packedB, inputBytes);
        pipe.InitBuffer(lowB, elements * 4 * (PQC_NOISE_CUBE_PIPELINE ? 2 : 1));
        pipe.InitBuffer(resultB, elements * 4);
        pipe.InitBuffer(outputB, elements * 4);
    }
    __aicore__ inline void LoadWeights(GM_ADDR weights)
    {
        if ASCEND_IS_AIC {
            SetMMRowMajor();
            GlobalTensor<half> w;
            // Runtime weights: forward dense, forward NZ, inverse dense, inverse NZ.
            w.SetGlobalBuffer((__gm__ half*)(weights + 128 * 128 * 2));
            DataCopy(b1.Get<half>(), w, 128 * 128);
            Sync<HardEvent::MTE2_MTE1>();
            LoadData2DParamsV2 lb{};
            lb.mStep = 4;
            lb.kStep = 8;
            lb.srcStride = 4;
            lb.dstStride = 4;
            for (uint32_t panel = 0; panel < 2; ++panel)
                LoadData(b2.Get<half>()[panel * 128 * 64], b1.Get<half>()[panel * 128 * 64], lb);
            Sync<HardEvent::MTE1_M>();
        }
        if ASCEND_IS_AIV {
            auto rc = rcB.Get<uint32_t>();
            ascend_pqc::InitBatchRoundConstants(rc);
        }
    }
    __aicore__ inline void ExchangeAddresses()
    {
        GlobalTensor<uint32_t> addr;
        PublishAddresses(addr, lowB);
        SynchronizePeers(addr);
        if ASCEND_IS_AIC {
            peerLow[0] = addr.GetValue(16);
            peerLow[1] = addr.GetValue(32);
        }
        if ASCEND_IS_AIV {
            peerL1 = addr.GetValue(0);
        }
    }

    __aicore__ inline void Noise(GM_ADDR matrix, uint32_t start, uint32_t active, uint32_t per, uint32_t eta)
    {
        auto state = stateB.Get<uint32_t>(), temp = tempB.Get<uint32_t>(), prf = prfB.Get<uint32_t>();
        Duplicate(state, 0U, 3200);
        PipeBarrier<PIPE_ALL>();
        if (!active) {
            Duplicate(polyB.Get<int32_t>(), 0, 16384);
            PipeBarrier<PIPE_ALL>();
            return;
        }
        const uint32_t firstReq = start / per, reqCount = (start % per + active + per - 1) / per;
#pragma nounroll
        for (uint32_t r = 0; r < reqCount; ++r) {
            GlobalTensor<uint32_t> seed;
            seed.SetGlobalBuffer((__gm__ uint32_t*)(matrix + enc.krOffset + uint64_t(firstReq + r) * 64 + 32));
            DataCopy(seedB.Get<uint32_t>()[r * 8], seed, 8);
        }
        PipeBarrier<PIPE_ALL>();
        asc_vf_call<ascend_pqc::EncapsNoiseSeedInit>(
            (__ubuf__ uint32_t*)state.GetPhyAddr(), (__ubuf__ uint32_t*)seedB.Get<uint32_t>().GetPhyAddr(), start % per,
            per, active, 0);
        PipeBarrier<PIPE_ALL>();
        auto* a = (__ubuf__ uint32_t*)state.GetPhyAddr();
        auto* b = (__ubuf__ uint32_t*)temp.GetPhyAddr();
        auto* c = (__ubuf__ uint32_t*)rcB.Get<uint32_t>().GetPhyAddr();
        PqcBatchPermutation(a, b, c);
        PipeBarrier<PIPE_ALL>();
        DataCopy(prf, state, (eta == 2 ? 32 : 34) * 64);
        PipeBarrier<PIPE_ALL>();
        if (eta == 3) {
            PqcBatchPermutation(a, b, c);
            PipeBarrier<PIPE_ALL>();
            DataCopy(prf[34 * 64], state, 14 * 64);
            PipeBarrier<PIPE_ALL>();
        }
        NoiseCubeCbd((__ubuf__ uint32_t*)prf.GetPhyAddr(), (__ubuf__ int32_t*)polyB.Get<int32_t>().GetPhyAddr(), eta);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void PackTile(uint32_t active, uint32_t subtile, uint32_t slot)
    {
        NoiseCubePack(
            (__ubuf__ uint32_t*)packedB.Get<uint32_t>().GetPhyAddr(),
            (__ubuf__ int32_t*)polyB.Get<int32_t>().GetPhyAddr(), m, subtile * m, active);
        PipeBarrier<PIPE_ALL>();
        asc_copy_ub2l1(
            (__cbuf__ void*)(uint64_t(peerL1) + (2 * slot + side) * inputBytes),
            (__ubuf__ void*)packedB.Get<half>().GetPhyAddr(), inputBytes);
        Sync<HardEvent::MTE3_V>();
        CrossCoreSetFlag<4, PIPE_MTE3>(side * 16 + 2 * slot);
    }

    __aicore__ inline void ConsumeTile(GM_ADDR matrix, uint32_t start, uint32_t active, uint32_t subtile, uint32_t slot)
    {
        CrossCoreWaitFlag<4, PIPE_MTE2>(side * 16 + 2 * slot + 1);
        Sync<HardEvent::MTE2_V>();
        Sync<HardEvent::MTE2_S>();
        Cast(resultB.Get<int32_t>(), lowB.Get<float>()[slot * elements], RoundMode::CAST_RINT, elements);
        PipeBarrier<PIPE_ALL>();
        // |sum| <=128*3*1664=638976, so FP32 and the reciprocal reduction
        // are exact. No radix decomposition or Horner pass is necessary.
        SmallReconstruct(
            (__ubuf__ int32_t*)resultB.Get<int32_t>().GetPhyAddr(),
            (__ubuf__ int32_t*)resultB.Get<int32_t>().GetPhyAddr(),
            (__ubuf__ int32_t*)resultB.Get<int32_t>().GetPhyAddr(), elements, 3329);
        PipeBarrier<PIPE_ALL>();
        NoiseCubeInterleave(
            (__ubuf__ int32_t*)outputB.Get<int32_t>().GetPhyAddr(),
            (__ubuf__ int32_t*)resultB.Get<int32_t>().GetPhyAddr(), elements);
        PipeBarrier<PIPE_ALL>();
        const uint32_t first = subtile * (m / 2),
                       valid = active > first ? (active - first < m / 2 ? active - first : m / 2) : 0;
        if (valid) {
            GlobalTensor<int32_t> out;
            out.SetGlobalBuffer((__gm__ int32_t*)(matrix + enc.rhatOffset) + uint64_t(start + first) * 256);
            DataCopy(out, outputB.Get<int32_t>(), valid * 256);
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void CubeTile(uint32_t slot)
    {
        CrossCoreWaitFlag<4, PIPE_MTE1>(2 * slot);
        CrossCoreWaitFlag<4, PIPE_MTE1>(16 + 2 * slot);
        LoadData2DParamsV2 la{};
        la.mStep = m / 16;
        la.kStep = 8;
        la.srcStride = m / 16;
        la.dstStride = m / 16;
        for (uint32_t s = 0; s < 2; ++s)
            LoadData(a2.Get<half>()[s * elements], a1.Get<half>()[(2 * slot + s) * elements], la);
        Sync<HardEvent::MTE1_M>();
        for (uint32_t panel = 0; panel < 2; ++panel)
            for (uint32_t s = 0; s < 2; ++s) {
                MmadParams mm{};
                mm.m = m;
                mm.n = 64;
                mm.k = 128;
                mm.cmatrixInitVal = true;
                Mmad(c2.Get<float>(), a2.Get<half>()[s * elements], b2.Get<half>()[panel * 128 * 64], mm);
                Sync<HardEvent::M_MTE1>();
                Sync<HardEvent::M_FIX>();
                LocalTensor<float> dst(TPosition::VECCALC, peerLow[s] + (slot * elements + panel * 64) * 4, elements);
                FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fix{};
                fix.mSize = m;
                fix.nSize = 64;
                fix.srcStride = m;
                fix.dstStride = 128;
                fix.params.ndNum = 1;
                fix.subBlockId = s;
                fix.dualDstCtl = 0;
                Fixpipe<float, float, NoiseCubeToUb>(dst, c2.Get<float>(), fix);
                Sync<HardEvent::FIX_M>();
            }
        CrossCoreSetFlag<4, PIPE_FIX>(2 * slot + 1);
        CrossCoreSetFlag<4, PIPE_FIX>(17 + 2 * slot);
    }

    __aicore__ inline void Erase()
    {
        if ASCEND_IS_AIV {
            Duplicate(packedB.Get<uint16_t>(), uint16_t(0), elements);
            PipeBarrier<PIPE_ALL>();
            for (uint32_t slot = 0; slot < (PQC_NOISE_CUBE_PIPELINE ? 2 : 1); ++slot)
                asc_copy_ub2l1(
                    (__cbuf__ void*)(uint64_t(peerL1) + (2 * slot + side) * inputBytes),
                    (__ubuf__ void*)packedB.Get<half>().GetPhyAddr(), inputBytes);
            Sync<HardEvent::MTE3_V>();
            CrossCoreSetFlag<4, PIPE_MTE3>(side * 16);
            CrossCoreWaitFlag<4, PIPE_MTE2>(side * 16 + 1);
            Sync<HardEvent::MTE2_V>();
            Duplicate(stateB.Get<uint32_t>(), 0U, 3200);
            Duplicate(tempB.Get<uint32_t>(), 0U, PQC_BATCH_TEMP_WORDS);
            Duplicate(seedB.Get<uint32_t>(), 0U, 256);
            Duplicate(rcB.Get<uint32_t>(), 0U, 128);
            Duplicate(prfB.Get<uint32_t>(), 0U, 3072);
            Duplicate(polyB.Get<int32_t>(), 0, 16384);
            Duplicate(lowB.Get<int32_t>(), 0, elements * (PQC_NOISE_CUBE_PIPELINE ? 2 : 1));
            Duplicate(resultB.Get<int32_t>(), 0, elements);
            Duplicate(outputB.Get<int32_t>(), 0, elements);
            PipeBarrier<PIPE_ALL>();
        }
        if ASCEND_IS_AIC {
            EraseCube();
        }
    }
    __aicore__ inline void EraseCube()
    {
        LoadClearedTiles(8);
        Sync<HardEvent::MTE1_M>();
        MmadParams mm{};
        mm.m = m;
        mm.n = 64;
        mm.k = 128;
        mm.cmatrixInitVal = true;
        Mmad(c2.Get<float>(), a2.Get<half>(), b2.Get<half>(), mm);
        Sync<HardEvent::M_S>();
        ClearExchange();
    }

    __aicore__ inline void Run(GM_ADDR matrix)
    {
        const uint32_t k = flow.parameterSet == 512 ? 2 : flow.parameterSet == 768 ? 3 : 4;
        const uint32_t per = k, eta = k == 2 ? 3 : 2, tasks = uint32_t(flow.batch) * per;
        const uint32_t noiseGroups = (tasks + 127) / 128;
        // Both sides execute every subtile, including an entirely invalid
        // tail side. Zero operands maintain exactly matching flag counts.
        for (uint32_t batchGroup = group; batchGroup < noiseGroups; batchGroup += cube.groups) {
            uint32_t start = batchGroup * 128 + side * 64;
            uint32_t active = tasks > start ? (tasks - start < 64 ? tasks - start : 64) : 0;
            if ASCEND_IS_AIV {
                Noise(matrix, start, active, per, eta);
            }
            if (PQC_NOISE_CUBE_PIPELINE) {
                if ASCEND_IS_AIV {
                    PackTile(active, 0, 0);
                    for (uint32_t subtile = 1; subtile < 128 / m; ++subtile) {
                        PackTile(active, subtile, subtile & 1);
                        ConsumeTile(matrix, start, active, subtile - 1, (subtile - 1) & 1);
                    }
                    ConsumeTile(matrix, start, active, 128 / m - 1, (128 / m - 1) & 1);
                }
                if ASCEND_IS_AIC {
                    for (uint32_t subtile = 0; subtile < 128 / m; ++subtile)
                        CubeTile(subtile & 1);
                }
            } else
                for (uint32_t subtile = 0; subtile < 128 / m; ++subtile) {
                    if ASCEND_IS_AIV {
                        PackTile(active, subtile, 0);
                        ConsumeTile(matrix, start, active, subtile, 0);
                    }
                    if ASCEND_IS_AIC {
                        CubeTile(0);
                    }
                }
        }
        Erase();
    }
};
} // namespace
#endif

#pragma clang optimize on
extern "C" __global__ __aicore__ void mlkem_encaps_noise_cube(
    GM_ADDR matrix, GM_ADDR scratch, GM_ADDR weights, PqcMlkemFlowTiling flow, PqcCubeSmallTiling cube,
    PqcMlkemEncapsNoiseTiling enc)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    if (!pqc_mlkem_encnoise::Valid(enc) || enc.mode != 4 || enc.batch != uint32_t(flow.batch) ||
        enc.parameter != uint32_t(flow.parameterSet) || cube.count != enc.batch * enc.k * 2 ||
        cube.groups > (enc.batch * enc.k + 127) / 128 || cube.q != 3329 || cube.n != 128 || cube.planes != 1 ||
        cube.groups == 0 || (cube.tile != 32 && cube.tile != 64) || cube.inverse != 0 || flow.batch < 1 ||
        (flow.parameterSet != 512 && flow.parameterSet != 768 && flow.parameterSet != 1024))
        return;
    KemEncapsNoiseCube op;
    op.Init(scratch, weights, flow, cube, enc);
    op.Run(matrix);
#endif
}
