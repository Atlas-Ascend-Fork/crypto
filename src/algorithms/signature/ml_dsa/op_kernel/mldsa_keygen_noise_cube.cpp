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
 * ML-DSA KeyGen secret-sampling Cube batch kernel (eta noise / CBD-style).
 * Samples s1/s2 for each request in the batch and writes HBM.
 */
#include "mldsa_ascend950_batch_math_constants.hpp"
#include "kernel_operator.h"
#include "c_api/asc_simd.h"
#include "mldsa_batch_tiling.hpp"
#include "mldsa_cube_small_tiling.hpp"
#include "pqc_sha3_tiling.hpp"
// This entry preserves the selected 64-state noise permutation schedule.
#include "mldsa_ascend950_batch_keccak_permutation.hpp"
#include "pqc_matrix_seed_init.hpp"
#include "mldsa_ascend950_batch_cube_mod_vf.hpp"
#include "mldsa_noise_eta17.hpp"

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace {
using namespace AscendC;
constexpr FixpipeConfig DsaNoiseCubeToUb{CO2Layout::ROW_MAJOR, true};

// 把 packed UB 直接写入对端 L1。本机 CANN 9.0 没有 asc_copy_ub2l1；dav-3510 直达搬运是 copy_ubuf_to_cbuf，blockLen 以 32 字节为单位。
__aicore__ inline void CopyUbToPeerL1(__cbuf__ void* dst, __ubuf__ void* src, uint32_t bytes)
{
    copy_ubuf_to_cbuf(dst, src, 0, 1, static_cast<uint16_t>(bytes / 32U), 0, 0);
}

// ML-DSA eta values are integers in [-4,4]. Form exact IEEE half bits with
// integer selects, avoiding both a dense transpose and a float conversion.
__simd_callee__ inline void DsaNoiseCubeHalfBits(
    AscendC::Reg::RegTensor<uint32_t>& bits, AscendC::Reg::RegTensor<int32_t>& value, AscendC::Reg::MaskReg& mask)
{
    using namespace AscendC::Reg;
    RegTensor<int32_t> sign, absolute;
    RegTensor<uint32_t> c, a, z, second, third, fourth;
    ShiftRights(sign, value, int16_t(31), mask);
    Xor(absolute, value, sign, mask);
    Sub(absolute, absolute, sign, mask);
    a = (RegTensor<uint32_t>&)absolute;
    Duplicate(bits, 0x3c00U);
    Duplicate(second, 0x4000U);
    Duplicate(third, 0x4200U);
    Duplicate(fourth, 0x4400U);
    MaskReg useSecond, useThird, useFourth, isZero;
    Compares<uint32_t, CMPMODE::GE>(useSecond, a, 2U, mask);
    Compares<uint32_t, CMPMODE::EQ>(useThird, a, 3U, mask);
    Compares<uint32_t, CMPMODE::EQ>(useFourth, a, 4U, mask);
    Compares<uint32_t, CMPMODE::EQ>(isZero, a, 0U, mask);
    Select(bits, second, bits, useSecond);
    Select(bits, third, bits, useThird);
    Select(bits, fourth, bits, useFourth);
    Duplicate(z, 0U);
    Select(bits, z, bits, isZero);
    Duplicate(c, 0x8000U);
    And(c, c, (RegTensor<uint32_t>&)sign, mask);
    Or(bits, bits, c, mask);
}

/** NZ 下标：linear -> (k,row) -> SoA index。 */
__simd_callee__ inline void DsaNoiseCubeNzIndex(
    AscendC::Reg::RegTensor<uint32_t>& linear, AscendC::Reg::RegTensor<uint32_t>& row,
    AscendC::Reg::RegTensor<uint32_t>& k, AscendC::Reg::RegTensor<uint32_t>& inner, AscendC::Reg::RegTensor<uint32_t>& c,
    AscendC::Reg::RegTensor<uint32_t>& index, uint16_t off, uint32_t rows, uint32_t firstRow, AscendC::Reg::MaskReg& mask)
{
    using namespace AscendC::Reg;
    Arange((RegTensor<int32_t>&)linear, int32_t(0));
    Adds(linear, linear, uint32_t(off), mask);
    ShiftLefts(linear, linear, int16_t(1), mask);
    ShiftRights(row, linear, int16_t(4), mask);
    ShiftRights(k, linear, int16_t(rows == 32 ? 9 : 8), mask);
    ShiftLefts(k, k, int16_t(4), mask);
    Duplicate(c, rows - 1);
    And(row, row, c, mask);
    Adds(row, row, firstRow, mask);
    Duplicate(c, 15U);
    And(inner, linear, c, mask);
    Add(k, k, inner, mask);
    ShiftLefts(index, k, int16_t(6), mask);
    Add(index, index, row, mask);
}

/** 从 SoA 取一对系数并写成 half bit。 */
__simd_callee__ inline void DsaNoiseCubePackHalfPair(
    __ubuf__ uint32_t* packed, __ubuf__ int32_t* soa, AscendC::Reg::RegTensor<uint32_t>& index, AscendC::Reg::MaskReg& valid,
    AscendC::Reg::MaskReg& mask)
{
    using namespace AscendC::Reg;
    RegTensor<int32_t> a, b;
    RegTensor<uint32_t> lo, hi;
    Duplicate(a, int32_t(0));
    Duplicate(b, int32_t(0));
    Gather(a, soa, index, valid);
    Adds(index, index, 64U, mask);
    Gather(b, soa, index, valid);
    DsaNoiseCubeHalfBits(lo, a, mask);
    DsaNoiseCubeHalfBits(hi, b, mask);
    ShiftLefts(hi, hi, int16_t(16), mask);
    Or(lo, lo, hi, mask);
    StoreAlign(packed, lo, mask);
}

// NZ is [K/16][M][16 K]. Integer half-bit pairs avoid dense transpose,
// raw S1 GM storage and a second GM load in the forward Cube kernel.
__simd_vf__ inline void DsaNoiseCubePack(
    __ubuf__ uint32_t* packed, __ubuf__ int32_t* soa, uint32_t rows, uint32_t firstRow, uint32_t active)
{
    using namespace AscendC::Reg;
    MaskReg mask = CreateMask<uint32_t>();
#pragma nounroll
    for (uint16_t off = 0; off < rows * 128; off += 64) {
        RegTensor<uint32_t> linear, row, k, inner, c, index, lo, hi;
        RegTensor<int32_t> a, b;
        DsaNoiseCubeNzIndex(linear, row, k, inner, c, index, off, rows, firstRow, mask);
        MaskReg valid;
        Compares<uint32_t, CMPMODE::LT>(valid, row, active, mask);
        DsaNoiseCubePackHalfPair(packed + off, soa, index, valid, mask);
    }
}

// Compact the public S1 lane pattern after sampling all S1/S2 streams.
// valid is computed before reading the public lane map, so tail map entries
// and inactive eta lanes may remain uninitialized.
__simd_vf__ inline void DsaNoiseCubePackMapped(
    __ubuf__ uint32_t* packed, __ubuf__ int32_t* soa, __ubuf__ uint32_t* laneMap, uint32_t rows, uint32_t firstRow,
    uint32_t active)
{
    using namespace AscendC::Reg;
    MaskReg mask = CreateMask<uint32_t>();
#pragma nounroll
    for (uint16_t off = 0; off < rows * 128; off += 64) {
        RegTensor<uint32_t> linear, row, k, inner, c, index, sourceRow, lo, hi;
        RegTensor<int32_t> a, b;
        DsaNoiseCubeNzIndex(linear, row, k, inner, c, index, off, rows, firstRow, mask);
        MaskReg valid;
        Compares<uint32_t, CMPMODE::LT>(valid, row, active, mask);
        Duplicate(sourceRow, 0U);
        Gather(sourceRow, laneMap, row, valid);
        ShiftLefts(index, k, int16_t(6), mask);
        Add(index, index, sourceRow, mask);
        DsaNoiseCubePackHalfPair(packed + off, soa, index, valid, mask);
    }
}

// Keep resource and event helpers optimized so AscendC can lower the mixed
// instruction operands; explicit nounroll loops bound the scheduling code.
#pragma clang optimize on
class DsaNoiseCube {
    TPipe pipe;
    TBuf<TPosition::A1> a1;
    TBuf<TPosition::A2> a2;
    TBuf<TPosition::B1> b1;
    TBuf<TPosition::B2> b2;
    TBuf<TPosition::CO1> c2;
    TBuf<TPosition::VECCALC> stateB, tempB, rcB, seedB, polyB, packedB, lowB, highB, countB, skB, previousMapB,
        s2DenseB;
    PqcMldsaKeygenTiling flow;
    PqcCubeSmallTiling cube;
    bool pipeline = false, allNoise = false, groupPipeline = false, usePreviousMap = false, packAll = false,
         packS2All = false;
    uint32_t activeS1 = 0;
    GM_ADDR exchange;
    uint32_t group, side, m, elements, inputBytes, peerL1 = 0, peer[2][2]{};
    template <HardEvent event>
    __aicore__ inline void Sync()
    {
        auto id = pipe.FetchEventID(event);
        SetFlag<event>(id);
        WaitFlag<event>(id);
    }

public:
    __aicore__ inline void InitFlags(PqcMldsaKeygenTiling f, PqcCubeSmallTiling c)
    {
        flow = f;
        cube = c;
        pipeline = (c.bufferDigits & 1) != 0;
        allNoise = (c.bufferDigits & 2) != 0;
        groupPipeline = (c.bufferDigits & 4) != 0;
        packAll = (c.bufferDigits & 8) != 0;
        packS2All = (c.bufferDigits & 16) != 0;
        m = c.tile / 2;
        elements = m * 256;
        inputBytes = elements * 2;
        group = GetBlockIdx();
        side = 0;
        if ASCEND_IS_AIV {
            group /= 2;
            side = GetSubBlockIdx();
        }
    }

    __aicore__ inline void InitBuffers()
    {
        pipe.InitBuffer(a1, 2 * inputBytes * (pipeline ? 2 : 1));
        pipe.InitBuffer(a2, 2 * inputBytes);
        pipe.InitBuffer(b1, 2 * 256 * 256 * 2);
        pipe.InitBuffer(b2, 256 * 64 * 2);
        pipe.InitBuffer(c2, m * 64 * 4);
        pipe.InitBuffer(stateB, 12800);
        pipe.InitBuffer(tempB, 3840 * 4);
        pipe.InitBuffer(rcB, 512);
        pipe.InitBuffer(seedB, 1088);
        pipe.InitBuffer(polyB, 65536);
        pipe.InitBuffer(countB, 256);
        pipe.InitBuffer(skB, 128);
        pipe.InitBuffer(previousMapB, groupPipeline ? 256 : 32);
        pipe.InitBuffer(s2DenseB, packS2All ? 36864 : 32);
        pipe.InitBuffer(packedB, inputBytes);
        pipe.InitBuffer(lowB, elements * 4 * (pipeline ? 2 : 1));
        pipe.InitBuffer(highB, elements * 4 * (pipeline ? 2 : 1));
    }

    __aicore__ inline void InitWeightsAndTables(GM_ADDR weights)
    {
        if ASCEND_IS_AIC {
            SetMMRowMajor();
            GlobalTensor<half> w;
            w.SetGlobalBuffer((__gm__ half*)(weights + 2 * 256 * 256 * 2));
            DataCopy(b1.Get<half>(), w, 2 * 256 * 256);
            Sync<HardEvent::MTE2_MTE1>();
        }
        if ASCEND_IS_AIV {
            auto rc = rcB.Get<uint32_t>();
#pragma nounroll
            for (uint32_t r = 0; r < 24; ++r) {
            rc.SetValue(2 * r + 1, uint32_t(ascend_pqc::sha3::RoundConstants[r] >> 32));
            rc.SetValue(2 * r, uint32_t(ascend_pqc::sha3::RoundConstants[r]));
            }
        }
    }

    __aicore__ inline void InitExchange()
    {
        GlobalTensor<uint32_t> addr;
        addr.SetGlobalBuffer((__gm__ uint32_t*)exchange);
        if ASCEND_IS_AIC {
            addr.SetValue(0, uint32_t((uintptr_t)a1.Get<half>().GetPhyAddr()));
        }
        if ASCEND_IS_AIV {
            addr.SetValue(16 + side * 16, uint32_t((uintptr_t)lowB.Get<float>().GetPhyAddr()));
            addr.SetValue(17 + side * 16, uint32_t((uintptr_t)highB.Get<float>().GetPhyAddr()));
        }
        DataCacheCleanAndInvalid<uint32_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(addr);
        PipeBarrier<PIPE_ALL>();
        if ASCEND_IS_AIC {
            CrossCoreSetFlag<4, PIPE_S>(6);
            CrossCoreSetFlag<4, PIPE_S>(22);
            PipeBarrier<PIPE_ALL>();
            CrossCoreWaitFlag<4, PIPE_S>(7);
            CrossCoreWaitFlag<4, PIPE_S>(23);
        }
        if ASCEND_IS_AIV {
            CrossCoreSetFlag<4, PIPE_S>(7);
            CrossCoreWaitFlag<4, PIPE_S>(6);
        }
        DataCacheCleanAndInvalid<uint32_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(addr);
        if ASCEND_IS_AIC {
            for (uint32_t v = 0; v < 2; ++v)
                for (uint32_t p = 0; p < 2; ++p)
                    peer[v][p] = addr.GetValue(16 + v * 16 + p);
        }
        if ASCEND_IS_AIV {
            peerL1 = addr.GetValue(0);
        }
    }

    __aicore__ inline void Init(GM_ADDR scratch, GM_ADDR weights, PqcMldsaKeygenTiling f, PqcCubeSmallTiling c)
    {
        InitFlags(f, c);
        exchange = scratch + uint64_t(group) * 256;
        InitBuffers();
        InitWeightsAndTables(weights);
        InitExchange();
    }

    __aicore__ inline void NoisePackAll(
        GM_ADDR workspace, GM_ADDR secretKey, uint32_t start, uint32_t active, uint32_t per)
    {
        auto cursors = countB.Get<uint32_t>();
        EtaPackAll(
            (__ubuf__ uint32_t*)packedB.Get<uint32_t>().GetPhyAddr(),
            (__ubuf__ int32_t*)polyB.Get<int32_t>().GetPhyAddr(), active, flow.eta);
        PipeBarrier<PIPE_ALL>();
        uint32_t first = 0;
        while (first < active) {
            const uint32_t req = (start + first) / per, nonce = (start + first) % per;
            const uint32_t available = per - nonce, take = active - first < available ? active - first : available;
            GlobalTensor<uint32_t> sk;
            sk.SetGlobalBuffer((__gm__ uint32_t*)(secretKey + uint64_t(req) * flow.secretKeyBytes + 128 +
                                                  nonce * flow.etaPackedBytes));
            DataCopy(sk, packedB.Get<uint32_t>()[first * (flow.etaPackedBytes / 4)], take * (flow.etaPackedBytes / 4));
            PipeBarrier<PIPE_ALL>();
            first += take;
        }
        if (packS2All)
            NoiseStoreS2Mapped(workspace, start, active, per, cursors);
        else
            NoiseStoreS2Serial(workspace, start, active, per);
    }

    __aicore__ inline void NoiseStoreS2Mapped(
        GM_ADDR workspace, uint32_t start, uint32_t active, uint32_t per, AscendC::LocalTensor<uint32_t> cursors)
    {
        uint32_t rows = 0;
#pragma nounroll
        for (uint32_t v = 0; v < active; ++v)
            if ((start + v) % per >= uint32_t(flow.l))
                cursors.SetValue(rows++, v);
        PipeBarrier<PIPE_ALL>();
        EtaGatherMappedRows(
            (__ubuf__ int32_t*)s2DenseB.Get<int32_t>().GetPhyAddr(),
            (__ubuf__ int32_t*)polyB.Get<int32_t>().GetPhyAddr(), (__ubuf__ uint32_t*)cursors.GetPhyAddr(), rows);
        PipeBarrier<PIPE_ALL>();
        uint32_t first = 0, packedAt = 0;
        while (first < active) {
            const uint32_t req = (start + first) / per, nonce = (start + first) % per;
            const uint32_t available = per - nonce, take = active - first < available ? active - first : available;
            const uint32_t before = nonce < uint32_t(flow.l) ? uint32_t(flow.l) - nonce : 0,
                           skip = take < before ? take : before, s2take = take - skip;
            if (s2take) {
                GlobalTensor<int32_t> s2;
                s2.SetGlobalBuffer(
                    (__gm__ int32_t*)(workspace + uint64_t(req) * ascend_pqc::kMldsaKeygenWorkspaceBytes +
                                      ascend_pqc::kMldsaKeygenS2Offset) +
                    (nonce + skip - flow.l) * 256);
                DataCopy(s2, s2DenseB.Get<int32_t>()[packedAt * 256], s2take * 256);
                PipeBarrier<PIPE_ALL>();
                packedAt += s2take;
            }
            first += take;
        }
    }

    __aicore__ inline void NoiseWriteS2(GM_ADDR workspace, uint32_t req, uint32_t row)
    {
        GlobalTensor<int32_t> s2;
        s2.SetGlobalBuffer(
            (__gm__ int32_t*)(workspace + uint64_t(req) * ascend_pqc::kMldsaKeygenWorkspaceBytes +
                              ascend_pqc::kMldsaKeygenS2Offset) +
            row * 256);
        DataCopy(s2, packedB.Get<int32_t>(), 256);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void NoiseStoreS2Serial(GM_ADDR workspace, uint32_t start, uint32_t active, uint32_t per)
    {
#pragma nounroll
        for (uint32_t v = 0; v < active; ++v) {
            const uint32_t nonce = (start + v) % per;
            if (nonce >= uint32_t(flow.l)) {
                const uint32_t req = (start + v) / per;
                EtaGatherPolynomial(
                    (__ubuf__ int32_t*)packedB.Get<int32_t>().GetPhyAddr(),
                    (__ubuf__ int32_t*)polyB.Get<int32_t>().GetPhyAddr(), v);
                PipeBarrier<PIPE_ALL>();
                NoiseWriteS2(workspace, req, nonce - flow.l);
            }
        }
    }

    __aicore__ inline void NoisePackSerial(
        GM_ADDR workspace, GM_ADDR secretKey, uint32_t start, uint32_t active, uint32_t per)
    {
#pragma nounroll
        for (uint32_t v = 0; v < active; ++v) {
            EtaGatherPolynomial(
                (__ubuf__ int32_t*)packedB.Get<int32_t>().GetPhyAddr(),
                (__ubuf__ int32_t*)polyB.Get<int32_t>().GetPhyAddr(), v);
            PipeBarrier<PIPE_ALL>();
            EtaPack(
                (__ubuf__ uint32_t*)skB.Get<uint32_t>().GetPhyAddr(),
                (__ubuf__ int32_t*)packedB.Get<int32_t>().GetPhyAddr(), flow.eta);
            PipeBarrier<PIPE_ALL>();
            const uint32_t req = (start + v) / per, nonce = (start + v) % per;
            GlobalTensor<uint32_t> sk;
            sk.SetGlobalBuffer((__gm__ uint32_t*)(secretKey + uint64_t(req) * flow.secretKeyBytes + 128 +
                                                  nonce * flow.etaPackedBytes));
            DataCopy(sk, skB.Get<uint32_t>(), flow.etaPackedBytes / 4);
            PipeBarrier<PIPE_ALL>();
            if (allNoise && nonce >= uint32_t(flow.l)) {
                NoiseWriteS2(workspace, req, nonce - flow.l);
            }
        }
    }

    __aicore__ inline void NoiseReject(uint32_t active)
    {
        auto cursors = countB.Get<uint32_t>();
        uint32_t remaining = active;
        auto* a = (__ubuf__ uint32_t*)stateB.Get<uint32_t>().GetPhyAddr();
        auto* b = (__ubuf__ uint32_t*)tempB.Get<uint32_t>().GetPhyAddr();
        auto* c = (__ubuf__ uint32_t*)rcB.Get<uint32_t>().GetPhyAddr();
        while (remaining) {
            PqcBatchPermutation(a, b, c);
            EtaReject(
                a, (__ubuf__ int32_t*)polyB.Get<int32_t>().GetPhyAddr(), (__ubuf__ uint32_t*)cursors.GetPhyAddr(),
                active, flow.eta, nullptr);
            PipeBarrier<PIPE_ALL>();
            remaining = 0;
#pragma nounroll
            for (uint32_t v = 0; v < active; ++v)
                if (cursors.GetValue(v) < 256)
                    ++remaining;
        }
    }

    __aicore__ inline void Noise(GM_ADDR workspace, GM_ADDR secretKey, uint32_t start, uint32_t active)
    {
        auto state = stateB.Get<uint32_t>(), temp = tempB.Get<uint32_t>(), cursors = countB.Get<uint32_t>();
        Duplicate(state, 0U, 3200);
        Duplicate(cursors, 0U, 64);
        PipeBarrier<PIPE_ALL>();
        // Direct NZ packing uses a masked Gather for active rows only and
        // explicitly emits zero for invalid rows; inactive SoA is never read.
        activeS1 = 0;
        if (!active)
            return;
        const uint32_t per = allNoise ? flow.k + flow.l : flow.l, firstReq = start / per,
                       reqCount = (start % per + active + per - 1) / per;
#pragma nounroll
        for (uint32_t r = 0; r < reqCount; ++r) {
            GlobalTensor<uint32_t> seed;
            seed.SetGlobalBuffer((__gm__ uint32_t*)(workspace +
                                                    uint64_t(firstReq + r) * ascend_pqc::kMldsaKeygenWorkspaceBytes +
                                                    ascend_pqc::kMldsaKeygenSeedOffset + 32));
            DataCopy(seedB.Get<uint32_t>()[r * 16], seed, 16);
        }
        PipeBarrier<PIPE_ALL>();
        asc_vf_call<ascend_pqc::PqcNoiseSeedInit>(
            (__ubuf__ uint32_t*)state.GetPhyAddr(), (__ubuf__ uint32_t*)seedB.Get<uint32_t>().GetPhyAddr(), start % per,
            per, active, true);
        PipeBarrier<PIPE_ALL>();
        NoiseReject(active);
        if (packAll)
            NoisePackAll(workspace, secretKey, start, active, per);
        else
            NoisePackSerial(workspace, secretKey, start, active, per);
        if (allNoise) {
            // Public nonce arithmetic only: no sample value controls compaction.
            // Counts were consumed by the rejection loop and can now hold the map.
#pragma nounroll
            for (uint32_t v = 0; v < active; ++v)
                if ((start + v) % per < uint32_t(flow.l))
                    cursors.SetValue(activeS1++, v);
            PipeBarrier<PIPE_ALL>();
        } else
            activeS1 = active;
    }

    __aicore__ inline void PackTile(uint32_t active, uint32_t subtile, uint32_t slot)
    {
        if (allNoise)
            DsaNoiseCubePackMapped(
                (__ubuf__ uint32_t*)packedB.Get<uint32_t>().GetPhyAddr(),
                (__ubuf__ int32_t*)polyB.Get<int32_t>().GetPhyAddr(),
                (__ubuf__ uint32_t*)countB.Get<uint32_t>().GetPhyAddr(), m, subtile * m, active);
        else
            DsaNoiseCubePack(
                (__ubuf__ uint32_t*)packedB.Get<uint32_t>().GetPhyAddr(),
                (__ubuf__ int32_t*)polyB.Get<int32_t>().GetPhyAddr(), m, subtile * m, active);
        PipeBarrier<PIPE_ALL>();
        CopyUbToPeerL1(
            (__cbuf__ void*)(uint64_t(peerL1) + (2 * slot + side) * inputBytes),
            (__ubuf__ void*)packedB.Get<half>().GetPhyAddr(), inputBytes);
        Sync<HardEvent::MTE3_V>();
        CrossCoreSetFlag<4, PIPE_MTE3>(side * 16 + 2 * slot);
    }

    __aicore__ inline void ConsumeTile(
        GM_ADDR workspace, uint32_t start, uint32_t active, uint32_t subtile, uint32_t slot)
    {
        CrossCoreWaitFlag<4, PIPE_MTE2>(side * 16 + 2 * slot + 1);
        Sync<HardEvent::MTE2_V>();
        Sync<HardEvent::MTE2_S>();
        auto low = lowB.Get<int32_t>()[slot * elements], high = highB.Get<int32_t>()[slot * elements];
        Cast(low, lowB.Get<float>()[slot * elements], RoundMode::CAST_RINT, elements);
        Cast(high, highB.Get<float>()[slot * elements], RoundMode::CAST_RINT, elements);
        PipeBarrier<PIPE_ALL>();
        // Each FP32 sum is exact: 256*4*2048 <= 2^21. Existing q=2^23-8191
        // reconstruction folds high*4096 without signed int32 overflow.
        SmallReconstruct(
            (__ubuf__ int32_t*)low.GetPhyAddr(), (__ubuf__ int32_t*)low.GetPhyAddr(),
            (__ubuf__ int32_t*)high.GetPhyAddr(), elements, kMlDsaModulus);
        PipeBarrier<PIPE_ALL>();
        const uint32_t first = subtile * m, valid = active > first ? (active - first < m ? active - first : m) : 0;
#pragma nounroll
        for (uint32_t row = 0; row < valid; ++row) {
            uint32_t per = allNoise ? flow.k + flow.l : flow.l,
                     p = start + (allNoise ? (usePreviousMap ? previousMapB.Get<uint32_t>().GetValue(first + row) :
                                                               countB.Get<uint32_t>().GetValue(first + row)) :
                                             first + row);
            GlobalTensor<int32_t> out;
            out.SetGlobalBuffer(
                (__gm__ int32_t*)(workspace + uint64_t(p / per) * ascend_pqc::kMldsaKeygenWorkspaceBytes +
                                  ascend_pqc::kMldsaKeygenS1Offset) +
                (p % per) * 256);
            DataCopy(out, low[row * 256], 256);
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void CubePanel(uint32_t slot, uint32_t panel, uint32_t plane, LoadData2DParamsV2 lb)
    {
        LoadData(b2.Get<half>(), b1.Get<half>()[(plane * 4 + panel) * 256 * 64], lb);
        Sync<HardEvent::MTE1_M>();
        for (uint32_t v = 0; v < 2; ++v) {
            MmadParams mm{};
            mm.m = m;
            mm.n = 64;
            mm.k = 256;
            mm.cmatrixInitVal = true;
            Mmad(c2.Get<float>(), a2.Get<half>()[v * elements], b2.Get<half>(), mm);
            Sync<HardEvent::M_MTE1>();
            Sync<HardEvent::M_FIX>();
            LocalTensor<float> dst(TPosition::VECCALC, peer[v][plane] + (slot * elements + panel * 64) * 4, elements);
            FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fix{};
            fix.mSize = m;
            fix.nSize = 64;
            fix.srcStride = m;
            fix.dstStride = 256;
            fix.params.ndNum = 1;
            fix.subBlockId = v;
            fix.dualDstCtl = 0;
            Fixpipe<float, float, DsaNoiseCubeToUb>(dst, c2.Get<float>(), fix);
            Sync<HardEvent::FIX_M>();
        }
    }

    __aicore__ inline void CubeTile(uint32_t slot)
    {
        CrossCoreWaitFlag<4, PIPE_MTE1>(2 * slot);
        CrossCoreWaitFlag<4, PIPE_MTE1>(16 + 2 * slot);
        LoadData2DParamsV2 la{};
        la.mStep = m / 16;
        la.kStep = 16;
        la.srcStride = m / 16;
        la.dstStride = m / 16;
        LoadData2DParamsV2 lb{};
        lb.mStep = 4;
        lb.kStep = 16;
        lb.srcStride = 4;
        lb.dstStride = 4;
        for (uint32_t v = 0; v < 2; ++v)
            LoadData(a2.Get<half>()[v * elements], a1.Get<half>()[(2 * slot + v) * elements], la);
        Sync<HardEvent::MTE1_M>();
        for (uint32_t panel = 0; panel < 4; ++panel)
            for (uint32_t plane = 0; plane < 2; ++plane)
                CubePanel(slot, panel, plane, lb);
        CrossCoreSetFlag<4, PIPE_FIX>(2 * slot + 1);
        CrossCoreSetFlag<4, PIPE_FIX>(17 + 2 * slot);
    }

    __aicore__ inline void EraseAiv()
    {
        Duplicate(packedB.Get<uint16_t>(), uint16_t(0), elements);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t slot = 0; slot < (pipeline ? 2 : 1); ++slot)
            CopyUbToPeerL1(
                (__cbuf__ void*)(uint64_t(peerL1) + (2 * slot + side) * inputBytes),
                (__ubuf__ void*)packedB.Get<half>().GetPhyAddr(), inputBytes);
        Sync<HardEvent::MTE3_V>();
        CrossCoreSetFlag<4, PIPE_MTE3>(side * 16);
        CrossCoreWaitFlag<4, PIPE_MTE2>(side * 16 + 1);
        Sync<HardEvent::MTE2_V>();
        Duplicate(stateB.Get<uint32_t>(), 0U, 3200);
        Duplicate(tempB.Get<uint32_t>(), 0U, 3840);
        Duplicate(seedB.Get<uint32_t>(), 0U, 272);
        Duplicate(countB.Get<uint32_t>(), 0U, 64);
        Duplicate(skB.Get<uint32_t>(), 0U, 32);
        Duplicate(previousMapB.Get<uint32_t>(), 0U, groupPipeline ? 64 : 8);
        Duplicate(s2DenseB.Get<int32_t>(), 0, packS2All ? 9216 : 8);
        Duplicate(polyB.Get<int32_t>(), 0, 16384);
        Duplicate(lowB.Get<int32_t>(), 0, elements * (pipeline ? 2 : 1));
        Duplicate(highB.Get<int32_t>(), 0, elements * (pipeline ? 2 : 1));
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void EraseAic()
    {
        CrossCoreWaitFlag<4, PIPE_MTE1>(0);
        CrossCoreWaitFlag<4, PIPE_MTE1>(16);
        LoadData2DParamsV2 la{};
        la.mStep = m / 16;
        la.kStep = 16;
        la.srcStride = m / 16;
        la.dstStride = m / 16;
        for (uint32_t s = 0; s < 2; ++s)
            LoadData(a2.Get<half>()[s * elements], a1.Get<half>()[s * elements], la);
        LoadData2DParamsV2 lb{};
        lb.mStep = 4;
        lb.kStep = 16;
        lb.srcStride = 4;
        lb.dstStride = 4;
        LoadData(b2.Get<half>(), b1.Get<half>(), lb);
        Sync<HardEvent::MTE1_M>();
        MmadParams mm{};
        mm.m = m;
        mm.n = 64;
        mm.k = 256;
        mm.cmatrixInitVal = true;
        Mmad(c2.Get<float>(), a2.Get<half>(), b2.Get<half>(), mm);
        Sync<HardEvent::M_S>();
        CrossCoreSetFlag<4, PIPE_M>(17);
        CrossCoreSetFlag<4, PIPE_M>(1);
        GlobalTensor<uint32_t> addr;
        addr.SetGlobalBuffer((__gm__ uint32_t*)exchange);
        DataCacheCleanAndInvalid<uint32_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(addr);
#pragma nounroll
        for (uint32_t i = 0; i < 64; ++i)
            addr.SetValue(i, 0);
        DataCacheCleanAndInvalid<uint32_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(addr);
    }

    __aicore__ inline void Erase()
    {
        PipeBarrier<PIPE_ALL>();
        if ASCEND_IS_AIV {
            EraseAiv();
        }
        if ASCEND_IS_AIC {
            EraseAic();
        }
    }

    // Both input banks have been copied to L1 before this returns. In the
    // single-bank mode subtiles==1; in two-bank mode subtiles==2. Cube reads
    // A1/A2, while the next Noise group only touches disjoint UB and SK/S2 GM.
    __aicore__ inline void PublishGroup(uint32_t subtiles)
    {
        for (uint32_t subtile = 0; subtile < subtiles; ++subtile)
            PackTile(activeS1, subtile, pipeline ? subtile & 1 : 0);
    }
    __aicore__ inline void ConsumeGroup(GM_ADDR matrix, uint32_t start, uint32_t active, uint32_t subtiles)
    {
        for (uint32_t subtile = 0; subtile < subtiles; ++subtile)
            ConsumeTile(matrix, start, active, subtile, pipeline ? subtile & 1 : 0);
    }
    __aicore__ inline void RunGroupPipeline(GM_ADDR matrix, GM_ADDR secretKey, uint32_t tasks, uint32_t subtiles,
                                            uint32_t noiseGroups)
    {
        if ASCEND_IS_AIC {
            for (uint32_t batchGroup = group; batchGroup < noiseGroups; batchGroup += cube.groups)
                for (uint32_t subtile = 0; subtile < subtiles; ++subtile)
                    CubeTile(pipeline ? subtile & 1 : 0);
        }
        if ASCEND_IS_AIV {
            if (group < noiseGroups) {
                uint32_t currentGroup = group, currentStart = currentGroup * 128 + side * 64;
                uint32_t active = tasks > currentStart ? (tasks - currentStart < 64 ? tasks - currentStart : 64) : 0;
                Noise(matrix, secretKey, currentStart, active);
                PublishGroup(subtiles);
                uint32_t currentActive = activeS1;
                for (uint32_t nextGroup = currentGroup + cube.groups; nextGroup < noiseGroups;
                     nextGroup += cube.groups) {
                    DataCopy(previousMapB.Get<uint32_t>(), countB.Get<uint32_t>(), 64);
                    PipeBarrier<PIPE_ALL>();
                    const uint32_t nextStart = nextGroup * 128 + side * 64;
                    active = tasks > nextStart ? (tasks - nextStart < 64 ? tasks - nextStart : 64) : 0;
                    Noise(matrix, secretKey, nextStart, active);
                    usePreviousMap = true;
                    ConsumeGroup(matrix, currentStart, currentActive, subtiles);
                    usePreviousMap = false;
                    PublishGroup(subtiles);
                    currentStart = nextStart;
                    currentActive = activeS1;
                }
                ConsumeGroup(matrix, currentStart, currentActive, subtiles);
            }
        }
    }

    __aicore__ inline void RunSerialGroups(GM_ADDR matrix, GM_ADDR secretKey, uint32_t tasks, uint32_t subtiles,
                                           uint32_t noiseGroups)
    {
        for (uint32_t batchGroup = group; batchGroup < noiseGroups; batchGroup += cube.groups) {
            uint32_t start = batchGroup * 128 + side * 64;
            uint32_t active = tasks > start ? (tasks - start < 64 ? tasks - start : 64) : 0;
            if ASCEND_IS_AIV {
                Noise(matrix, secretKey, start, active);
            }
            if (pipeline) {
                if ASCEND_IS_AIV {
                    PackTile(activeS1, 0, 0);
                    for (uint32_t subtile = 1; subtile < subtiles; ++subtile) {
                        PackTile(activeS1, subtile, subtile & 1);
                        ConsumeTile(matrix, start, activeS1, subtile - 1, (subtile - 1) & 1);
                    }
                    ConsumeTile(matrix, start, activeS1, subtiles - 1, (subtiles - 1) & 1);
                }
                if ASCEND_IS_AIC {
                    for (uint32_t subtile = 0; subtile < subtiles; ++subtile)
                        CubeTile(subtile & 1);
                }
            } else
                for (uint32_t subtile = 0; subtile < subtiles; ++subtile) {
                    if ASCEND_IS_AIV {
                        PackTile(activeS1, subtile, 0);
                        ConsumeTile(matrix, start, activeS1, subtile, 0);
                    }
                    if ASCEND_IS_AIC {
                        CubeTile(0);
                    }
                }
        }
    }

    __aicore__ inline void Run(GM_ADDR matrix, GM_ADDR secretKey)
    {
        const uint32_t tasks = uint32_t(flow.batch) * (allNoise ? flow.k + flow.l : flow.l),
                       subtiles = (allNoise ? 32 : 64) / m;
        const uint32_t noiseGroups = (tasks + 127) / 128;
        if (groupPipeline)
            RunGroupPipeline(matrix, secretKey, tasks, subtiles, noiseGroups);
        else
            RunSerialGroups(matrix, secretKey, tasks, subtiles, noiseGroups);
        Erase();
    }
};
} // namespace
#endif

#pragma clang optimize on
/** Cube 形状是否合法。 */
__aicore__ inline bool NoiseCubeShapeOk(PqcCubeSmallTiling cube)
{
    if (cube.q != kMlDsaModulus)
        return false;
    if (cube.n != 256 || cube.planes != 2)
        return false;
    if (cube.groups == 0 || cube.inverse)
        return false;
    return cube.tile == 32 || cube.tile == 64;
}

/** 参数集是否为受支持的 ML-DSA 组合。 */
__aicore__ inline bool NoiseCubeParamSetOk(PqcMldsaKeygenTiling flow)
{
    if (flow.parameterSet == 44)
        return flow.k == 4 && flow.l == 4 && flow.eta == 2;
    if (flow.parameterSet == 65)
        return flow.k == 6 && flow.l == 5 && flow.eta == 4;
    if (flow.parameterSet == 87)
        return flow.k == 8 && flow.l == 7 && flow.eta == 2;
    return false;
}

/** bufferDigits 组合是否合法。 */
__aicore__ inline bool NoiseCubeBufferOk(PqcCubeSmallTiling cube)
{
    if ((cube.bufferDigits & 16) && !(cube.bufferDigits & 8))
        return false;
    if ((cube.bufferDigits & 8) && !(cube.bufferDigits & 2))
        return false;
    if ((cube.bufferDigits & 4) && ((cube.tile == 32) != bool(cube.bufferDigits & 1)))
        return false;
    if ((cube.bufferDigits & 4) && !(cube.bufferDigits & 2))
        return false;
    if ((cube.bufferDigits & 1) && cube.tile != 32)
        return false;
    return true;
}

/** Cube KeyGen 入口参数检查。 */
__aicore__ inline bool NoiseCubeParamsOk(PqcMldsaKeygenTiling flow, PqcCubeSmallTiling cube)
{
    if (!NoiseCubeShapeOk(cube) || flow.batch < 1)
        return false;
    if (!NoiseCubeParamSetOk(flow))
        return false;
    return NoiseCubeBufferOk(cube);
}

// Device entry: mldsa_keygen_noise_cube; core mapping and parameters are in the file header and tiling.
extern "C" __global__ __aicore__ void mldsa_keygen_noise_cube(
    GM_ADDR workspace, GM_ADDR secretKey, GM_ADDR scratch, GM_ADDR weights, PqcMldsaKeygenTiling flow,
    PqcCubeSmallTiling cube)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    if (!NoiseCubeParamsOk(flow, cube))
        return;
    DsaNoiseCube op;
    op.Init(scratch, weights, flow, cube);
    op.Run(workspace, secretKey);
#endif
}
