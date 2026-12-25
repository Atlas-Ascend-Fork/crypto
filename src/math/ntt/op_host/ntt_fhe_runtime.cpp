/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ntt_fhe_ops.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#ifndef CANN_CRYPTO_NTT_FHE_HOST_SIM
#include <acl/acl.h>

#include "bat_tiling.h"
#include "npu_platform.h"
#include "ntt_middle_policy.h"
#include "ntt_representation_config.h"
#include "ntt_tile_config.h"

#ifdef CANN_CRYPTO_NTT_FHE_USE_ASC
extern "C" {
aclError NttFheLaunchScalarStage(
    uint32_t blockDim, void* stream, void* data, void* primes, void* mu, void* roots, uint64_t batch, uint64_t limbs,
    uint64_t n, uint64_t h, uint64_t inverse);
aclError NttFheLaunchLocal6(
    uint32_t blockDim, void* stream, void* input, void* output, void* primes, void* roots, void* shoups, uint64_t polys,
    uint64_t limbs, uint64_t n, uint64_t inputLimbs, uint64_t inputStart, uint64_t primeStart, uint64_t inverse);
aclError NttFheLaunchStages(
    uint32_t blockDim, void* stream, void* data, void* primes, void* roots, void* shoups, uint64_t totalPoly,
    uint64_t limbs, uint64_t n, uint64_t primeStart, uint64_t m, uint64_t t, uint64_t stages, uint64_t mode,
    uint64_t curr, uint64_t l, uint64_t beta, uint64_t alpha, uint64_t sizeP);
aclError NttFheLaunchPrepareRoots(
    uint32_t blockDim, void* stream, void* roots, void* primes, void* w1, void* w3, void* twiddle, void* twiddleShoup,
    uint64_t limbs, uint64_t inverse);
aclError NttFheLaunchPackRhsNz(
    uint32_t blockDim, void* stream, void* weights, void* moduli, void* packedNz, void* colSums, uint64_t limbs,
    uint64_t dim);
aclError NttFheLaunchPackStrided(
    uint32_t blockDim, void* stream, void* input, void* packed, void* rowSums, void* moduli, uint64_t totalPoly,
    uint64_t limbs, uint64_t sourceDim, uint64_t otherDim, uint64_t transpose, uint64_t inputLimbs);
aclError NttFheLaunchMiddlePack(
    uint32_t blockDim, void* stream, void* cube, void* rowSums, void* colSums, void* twiddle, void* twiddleShoup,
    void* moduli, void* ratio, void* packed, void* partialSums, uint64_t totalPoly, uint64_t limbs, uint64_t other);
aclError NttFheLaunchMiddleRowSums(
    uint32_t blockDim, void* stream, void* partialSums, void* rowSums, uint64_t totalPoly, uint64_t limbs);
aclError NttFheLaunchEpilogueVector(
    uint32_t blockDim, void* stream, void* cube, void* rowSums, void* colSums, void* twiddle, void* twiddleShoup,
    void* moduli, void* ratio, void* output, uint64_t totalPoly, uint64_t limbs, uint64_t dim, uint64_t other,
    uint64_t middle);
aclError NttFheLaunchTransposeVector(
    uint32_t blockDim, void* stream, void* input, void* output, uint64_t matrices, uint64_t rows, uint64_t cols);
aclError NttFheLaunchBatMatmulBatchInt8(
    uint32_t blockDim, void* stream, void* a, void* b, void* c, uint64_t batch, void* workspace, void* tiling);
aclError NttFheLaunchMatmulLimbGridInt8(
    uint32_t blockDim, void* stream, void* a, void* b, void* c, uint64_t batch, void* workspace, void* tiling);
aclError NttFheLaunchMatmulMiddleRing(
    uint32_t blockDim, void* stream, void* packed, void* weights, void* output, void* slots, void* moduli, void* ratios,
    void* twiddle, void* shoup, uint64_t batch, uint64_t limbs, uint64_t groups, uint64_t overlap, void* workspace,
    void* tiling);
aclError NttFheLaunchMatmulFinishRing(
    uint32_t blockDim, void* stream, void* packed, void* weights, void* output, void* slots, void* moduli, void* ratios,
    void* original, void* inverses, uint64_t batch, uint64_t limbs, uint64_t originalLimbs, uint64_t groups,
    uint64_t overlap, void* workspace, void* tiling);
}
#else
#include "aclrtlaunch_ef_mat_middle_pack_u32.h"
#include "aclrtlaunch_ef_mat_middle_rowsums_u32.h"
#include "aclrtlaunch_ef_mat_pack_strided_u32.h"
#include "aclrtlaunch_ef_matmul_finish_ring.h"
#include "aclrtlaunch_ef_matmul_middle_ring.h"
#include "aclrtlaunch_ef_ntt_stage_kernel.h"
#include "aclrtlaunch_fhe_bat_mat_ntt_pack_rhs_nz_u32_custom.h"
#include "aclrtlaunch_fhe_bat_matmul_batch_int8_custom.h"
#include "aclrtlaunch_fhe_mat_epilogue_vector_u32_custom.h"
#include "aclrtlaunch_fhe_mat_prepare_roots_u32_custom.h"
#include "aclrtlaunch_fhe_mat_transpose_vector_u32_custom.h"
#include "aclrtlaunch_fhe_ntt_local6_vector_u32_custom.h"
#include "aclrtlaunch_fhe_ntt_stages_vector_u32_custom.h"
#include "aclrtlaunch_tf_matmul_limb_grid_int8.h"
#endif

#ifdef CANN_CRYPTO_NTT_FHE_USE_ASC
#define NTT_FHE_CALL_SCALAR_STAGE NttFheLaunchScalarStage
#define NTT_FHE_CALL_LOCAL6 NttFheLaunchLocal6
#define NTT_FHE_CALL_STAGES NttFheLaunchStages
#define NTT_FHE_CALL_PREPARE_ROOTS NttFheLaunchPrepareRoots
#define NTT_FHE_CALL_PACK_RHS_NZ NttFheLaunchPackRhsNz
#define NTT_FHE_CALL_PACK_STRIDED NttFheLaunchPackStrided
#define NTT_FHE_CALL_MIDDLE_PACK NttFheLaunchMiddlePack
#define NTT_FHE_CALL_MIDDLE_ROWSUMS NttFheLaunchMiddleRowSums
#define NTT_FHE_CALL_EPILOGUE_VECTOR NttFheLaunchEpilogueVector
#define NTT_FHE_CALL_TRANSPOSE_VECTOR NttFheLaunchTransposeVector
#define NTT_FHE_CALL_BAT_MATMUL NttFheLaunchBatMatmulBatchInt8
#define NTT_FHE_CALL_LIMB_MATMUL NttFheLaunchMatmulLimbGridInt8
#define NTT_FHE_CALL_MIDDLE_RING NttFheLaunchMatmulMiddleRing
#define NTT_FHE_CALL_FINISH_RING NttFheLaunchMatmulFinishRing
#else
#define NTT_FHE_CALL_SCALAR_STAGE ACLRT_LAUNCH_KERNEL(ef_ntt_stage_kernel)
#define NTT_FHE_CALL_LOCAL6 ACLRT_LAUNCH_KERNEL(fhe_ntt_local6_vector_u32_custom)
#define NTT_FHE_CALL_STAGES ACLRT_LAUNCH_KERNEL(fhe_ntt_stages_vector_u32_custom)
#define NTT_FHE_CALL_PREPARE_ROOTS ACLRT_LAUNCH_KERNEL(fhe_mat_prepare_roots_u32_custom)
#define NTT_FHE_CALL_PACK_RHS_NZ ACLRT_LAUNCH_KERNEL(fhe_bat_mat_ntt_pack_rhs_nz_u32_custom)
#define NTT_FHE_CALL_PACK_STRIDED ACLRT_LAUNCH_KERNEL(ef_mat_pack_strided_u32)
#define NTT_FHE_CALL_MIDDLE_PACK ACLRT_LAUNCH_KERNEL(ef_mat_middle_pack_u32)
#define NTT_FHE_CALL_MIDDLE_ROWSUMS ACLRT_LAUNCH_KERNEL(ef_mat_middle_rowsums_u32)
#define NTT_FHE_CALL_EPILOGUE_VECTOR ACLRT_LAUNCH_KERNEL(fhe_mat_epilogue_vector_u32_custom)
#define NTT_FHE_CALL_TRANSPOSE_VECTOR ACLRT_LAUNCH_KERNEL(fhe_mat_transpose_vector_u32_custom)
#define NTT_FHE_CALL_BAT_MATMUL ACLRT_LAUNCH_KERNEL(fhe_bat_matmul_batch_int8_custom)
#define NTT_FHE_CALL_LIMB_MATMUL ACLRT_LAUNCH_KERNEL(tf_matmul_limb_grid_int8)
#define NTT_FHE_CALL_MIDDLE_RING ACLRT_LAUNCH_KERNEL(ef_matmul_middle_ring)
#define NTT_FHE_CALL_FINISH_RING ACLRT_LAUNCH_KERNEL(ef_matmul_finish_ring)
#endif
#endif

namespace {

thread_local std::string g_last_error;
std::recursive_mutex g_mutex;

void require(bool condition, const char* message)
{
    if (!condition) {
        throw std::invalid_argument(message);
    }
}

void copy_bytes_safe(void* dst, const void* src, size_t bytes)
{
    if (dst == src || bytes == 0U) {
        return;
    }
    auto* out_bytes = static_cast<uint8_t*>(dst);
    const auto* in_bytes = static_cast<const uint8_t*>(src);
    if (std::less<const uint8_t*>{}(out_bytes, in_bytes)) {
        std::copy(in_bytes, in_bytes + bytes, out_bytes);
    } else {
        std::copy_backward(in_bytes, in_bytes + bytes, out_bytes + bytes);
    }
}

template <class Fn>
int guarded(Fn&& fn)
{
    std::lock_guard<std::recursive_mutex> lock(g_mutex);
    try {
        fn();
        g_last_error.clear();
        return 0;
    } catch (const std::exception& e) {
        g_last_error = e.what();
        return -1;
    } catch (...) {
        g_last_error = "unknown Ascend NTT runtime failure";
        return -1;
    }
}

#ifndef CANN_CRYPTO_NTT_FHE_HOST_SIM

int g_device_id = 0;
aclrtContext g_context = nullptr;
aclrtStream g_stream = nullptr;

void check_acl(int code)
{
    if (code != 0) {
        throw std::runtime_error("CANN ACL error " + std::to_string(code));
    }
}

void ensure_init(int device_id = 0)
{
    if (!g_context) {
        int rc = aclInit(nullptr);
        if (rc != ACL_ERROR_REPEAT_INITIALIZE) {
            check_acl(rc);
        }
        check_acl(aclrtSetDevice(device_id));
        aclrtContext ctx = nullptr;
        aclrtStream stream = nullptr;
        check_acl(aclrtCreateContext(&ctx, device_id));
        int s_rc = aclrtCreateStream(&stream);
        if (s_rc != 0) {
            aclrtDestroyContext(ctx);
            check_acl(s_rc);
        }
        g_device_id = device_id;
        g_context = ctx;
        g_stream = stream;
    }
    check_acl(aclrtSetCurrentContext(g_context));
}

struct DeviceBuffer {
    void* ptr = nullptr;
    size_t capacity = 0;
    DeviceBuffer() = default;
    explicit DeviceBuffer(size_t bytes) { ensure(bytes); }
    void ensure(size_t bytes)
    {
        if (bytes == 0 || bytes <= capacity) {
            return;
        }
        if (ptr) {
            aclrtFree(ptr);
            ptr = nullptr;
            capacity = 0;
        }
        size_t aligned = (bytes + 511U) / 512U * 512U;
        check_acl(aclrtMalloc(&ptr, aligned, ACL_MEM_MALLOC_HUGE_FIRST));
        capacity = aligned;
    }
    ~DeviceBuffer()
    {
        if (ptr) {
            aclrtFree(ptr);
        }
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

struct MatrixPlan {
    uint64_t limbs;
    uint64_t inverse;
    const uint32_t* qs;
    const uint64_t* mu;
    DeviceBuffer rhs1;
    DeviceBuffer rhs3;
    DeviceBuffer sums1;
    DeviceBuffer sums3;
    DeviceBuffer twiddle;
    DeviceBuffer shoup;
    DeviceBuffer scratch_packed;
    DeviceBuffer scratch_sums;
    DeviceBuffer scratch_cube;
    DeviceBuffer scratch_middle;
    DeviceBuffer scratch_workspace;
    DeviceBuffer scratch_next_packed;
    DeviceBuffer scratch_ring_mid;
    DeviceBuffer scratch_ring_fin;

    MatrixPlan(uint64_t l, uint64_t inv, const uint32_t* q, const uint64_t* m)
        : limbs(l),
          inverse(inv),
          qs(q),
          mu(m),
          rhs1(l * 1024ULL * 1024ULL),
          rhs3(l * 1024ULL * 1024ULL),
          sums1(l * 1024ULL * 4ULL),
          sums3(l * 1024ULL * 4ULL),
          twiddle(l * 65536ULL * 4ULL),
          shoup(l * 65536ULL * 4ULL)
    {}
};

struct MatrixTiling {
    litefhe_npu::BatTiling host;
    DeviceBuffer device;
    bool limb_grid;

    MatrixTiling(uint64_t batch, uint64_t cores, uint64_t strategy, uint64_t columns = 256)
        : host(litefhe_npu::make_bat_tiling(
              static_cast<int32_t>(batch * 256), 1024, 1024, static_cast<int32_t>(columns), static_cast<int32_t>(cores),
              static_cast<int32_t>(strategy))),
          device(host.bytes.size()),
          limb_grid(cores != 0)
    {
        check_acl(aclrtMemcpy(
            device.ptr, host.bytes.size(), host.bytes.data(), host.bytes.size(), ACL_MEMCPY_HOST_TO_DEVICE));
    }
};

std::map<std::tuple<uint64_t, uint64_t, uint64_t>, std::unique_ptr<MatrixTiling>> g_matrix_tilings;
std::map<std::tuple<uint64_t, uint64_t, uint64_t>, std::unique_ptr<MatrixTiling>> g_full_plane_tilings;
std::map<uint64_t, std::unique_ptr<MatrixTiling>> g_batch1_owner64_tilings;

int read_env_int(const char* name, int fallback)
{
    const char* v = std::getenv(name);
    if (!v || !*v) {
        return fallback;
    }
    return std::atoi(v);
}

uint64_t read_ntt_max_stages()
{
    const char* stage_opt = std::getenv("TURBOFHE_NPU_NTT_STAGES");
    if (!stage_opt) {
        return 4ULL;
    }
    require(stage_opt[0] >= '1' && stage_opt[0] <= '4' && !stage_opt[1], "TURBOFHE_NPU_NTT_STAGES must be 1..4");
    return static_cast<uint64_t>(stage_opt[0] - '0');
}

uint64_t ntt_handoff_policy(bool overlap, bool middle)
{
    const bool early_release = read_env_int("TURBOFHE_NPU_NTT_EARLY_RELEASE", 1) != 0;
    const uint64_t layout =
        static_cast<uint64_t>(read_env_int(middle ? "TURBOFHE_NPU_NTT_MIDDLE_UB" : "TURBOFHE_NPU_NTT_FINISH_UB", 2));
    uint64_t raw_pack = 0;
    uint64_t compact_mode = 0;
    if (middle) {
        raw_pack = static_cast<uint64_t>(read_env_int("TURBOFHE_NPU_MIDDLE_RAW_PACK", 1) != 0);
        const int c = read_env_int("TURBOFHE_NPU_NTT_MIDDLE_COMPACT", 2);
        if (c == 2 && layout == 2 && overlap && early_release) {
            compact_mode = uint64_t(2) << turbofhe_npu::ntt_middle_mode_shift;
        }
    }
    return uint64_t(overlap) | (uint64_t(early_release) << 1) | (layout << 8) | (raw_pack << 10) | compact_mode;
}

uint64_t matrix_limb_cores(uint64_t limbs)
{
    const char* value = std::getenv("TURBOFHE_NPU_MATRIX_LIMB_CORES");
    if (!value || std::strcmp(value, "auto") == 0) {
        return limbs < 8 ? 0 : 8;
    }
    for (uint64_t cores : {0ULL, 4ULL, 8ULL, 16ULL, 40ULL}) {
        if (std::to_string(cores) == value) {
            return cores;
        }
    }
    throw std::invalid_argument("TURBOFHE_NPU_MATRIX_LIMB_CORES must be auto, 0, 4, 8, 16 or 40");
}

void launch_matrix_cube(MatrixTiling& t, void* a, void* b, void* c, uint64_t limbs, void* workspace)
{
    if (t.limb_grid) {
        check_acl(NTT_FHE_CALL_LIMB_MATMUL(t.host.aic, g_stream, a, b, c, limbs, workspace, t.device.ptr));
    } else {
        check_acl(NTT_FHE_CALL_BAT_MATMUL(t.host.blocks, g_stream, a, b, c, limbs, workspace, t.device.ptr));
    }
}

void launch_vector_ntt_stages(
    uint32_t blocks, uint32_t* data, uint32_t* q, uint32_t* r, uint32_t* s, uint64_t batch, uint64_t limbs, uint64_t n,
    uint64_t max_stages, bool inverse)
{
    uint64_t m = inverse ? (n / 128ULL) : 1ULL;
    uint64_t t = inverse ? 64ULL : (n / 2ULL);
    while (inverse ? (m > 0ULL) : (t >= 64ULL)) {
        uint64_t k = 1ULL;
        while (k < max_stages && (inverse ? ((m >> k) > 0ULL) : ((t >> k) >= 64ULL))) {
            ++k;
        }
        check_acl(NTT_FHE_CALL_STAGES(
            blocks, g_stream, data, q, r, s, batch, limbs, n, uint64_t(0), m, t, k, static_cast<uint64_t>(inverse),
            uint64_t(0), uint64_t(0), uint64_t(0), uint64_t(0), uint64_t(0)));
        m = inverse ? (m >> k) : (m << k);
        t = inverse ? (t << k) : (t >> k);
    }
}

void launch_vector_ntt_device(
    uint32_t blocks, uint32_t* data, uint32_t* q, uint32_t* r, uint32_t* s, uint64_t batch, uint64_t limbs, uint64_t n,
    bool inverse)
{
    const uint64_t max_stages = read_ntt_max_stages();
    if (inverse) {
        check_acl(NTT_FHE_CALL_LOCAL6(
            blocks, g_stream, data, data, q, r, s, batch, limbs, n, limbs, uint64_t(0), uint64_t(0), uint64_t(1)));
    }
    launch_vector_ntt_stages(blocks, data, q, r, s, batch, limbs, n, max_stages, inverse);
    if (!inverse) {
        check_acl(NTT_FHE_CALL_LOCAL6(
            blocks, g_stream, data, data, q, r, s, batch, limbs, n, limbs, uint64_t(0), uint64_t(0), uint64_t(0)));
    }
}

void launch_scalar_ntt_device(
    uint32_t blocks, uint32_t* data, uint32_t* q, uint64_t* mu, uint32_t* r, uint64_t batch, uint64_t limbs, uint64_t n,
    bool inverse)
{
    for (uint64_t h = inverse ? 1ULL : (n / 2ULL); h > 0ULL && h < n; h = inverse ? (h * 2ULL) : (h / 2ULL)) {
        check_acl(NTT_FHE_CALL_SCALAR_STAGE(
            blocks, g_stream, data, q, mu, r, batch, limbs, n, h, static_cast<uint64_t>(inverse)));
    }
}

struct MatrixExecPolicy {
    int middle_mode;
    int finish_mode;
    MatrixTiling* base;
    MatrixTiling* first;
    MatrixTiling* last;
};

MatrixTiling* get_or_create_tiling(
    std::map<std::tuple<uint64_t, uint64_t, uint64_t>, std::unique_ptr<MatrixTiling>>& cache, uint64_t batch,
    uint64_t core_limit, uint64_t columns)
{
    auto& entry = cache[{batch, core_limit, 0ULL}];
    if (!entry) {
        entry = std::make_unique<MatrixTiling>(batch, core_limit, 0ULL, columns);
    }
    return entry.get();
}

int resolve_handoff_mode(int requested, int b1_override, bool eligible)
{
    if (b1_override != 0) {
        return b1_override;
    }
    if (requested == 4) {
        return eligible ? 3 : 0;
    }
    return requested;
}

MatrixTiling* select_ring_tiling(MatrixTiling* base, uint64_t batch, uint64_t core_limit, int mode, int b1_override)
{
    if (b1_override != 0) {
        auto& b1 = g_batch1_owner64_tilings[0ULL];
        if (!b1) {
            b1 = std::make_unique<MatrixTiling>(1ULL, 4ULL, 0ULL, 1024ULL);
        }
        return b1.get();
    }
    if (mode >= 2) {
        return get_or_create_tiling(g_full_plane_tilings, batch, core_limit, 1024ULL);
    }
    return base;
}

MatrixExecPolicy resolve_matrix_policy(uint64_t batch, uint64_t limbs)
{
    const uint64_t core_limit = matrix_limb_cores(limbs);
    MatrixTiling* base = get_or_create_tiling(g_matrix_tilings, batch, core_limit, 256ULL);
    const int req_mid = read_env_int("TURBOFHE_NPU_MIDDLE_HANDOFF", 4);
    const int req_fin = read_env_int("TURBOFHE_NPU_FULL_PLANE_OWNER", 4);
    const int b1_mid64 = (batch == 1ULL) ? read_env_int("TURBOFHE_NPU_BATCH1_MIDDLE64", 3) : 0;
    const int b1_fin64 = (batch == 1ULL) ? read_env_int("TURBOFHE_NPU_BATCH1_OWNER64", 3) : 0;
    const bool elig_mid = (batch >= 2ULL && limbs >= 4ULL);
    const bool elig_fin = (batch == 2ULL && limbs >= 39ULL) || (batch >= 3ULL && batch <= 4ULL && limbs >= 12ULL);
    const int mid_mode = resolve_handoff_mode(req_mid, b1_mid64, elig_mid);
    const int fin_mode = resolve_handoff_mode(req_fin, b1_fin64, elig_fin);
    MatrixTiling* first = select_ring_tiling(base, batch, core_limit, mid_mode, b1_mid64);
    MatrixTiling* last = select_ring_tiling(base, batch, core_limit, fin_mode, b1_fin64);
    return {mid_mode, fin_mode, base, first, last};
}

void prepare_matrix_scratch(MatrixPlan& plan, const MatrixExecPolicy& pol, uint64_t batch, uint64_t m)
{
    const uint64_t limbs = plan.limbs;
    const size_t ws_size =
        std::max({pol.base->host.workspace_size, pol.first->host.workspace_size, pol.last->host.workspace_size});
    plan.scratch_packed.ensure(limbs * 1024ULL * m);
    plan.scratch_sums.ensure(limbs * m * 4ULL);
    if (pol.middle_mode < 2 || pol.finish_mode < 2) {
        plan.scratch_cube.ensure(limbs * m * 1024ULL * 4ULL);
    }
    plan.scratch_middle.ensure(batch * limbs * (plan.inverse ? 65536ULL : 64ULL * 256ULL) * 4ULL);
    plan.scratch_workspace.ensure(ws_size);
    if (pol.middle_mode >= 2) {
        plan.scratch_next_packed.ensure(limbs * 1024ULL * m);
    }
}

void run_matrix_middle_device(
    MatrixPlan& plan, const MatrixExecPolicy& pol, uint32_t blocks, uint64_t batch, void* next_packed_ptr)
{
    auto* q = const_cast<uint32_t*>(plan.qs);
    auto* mu = const_cast<uint64_t*>(plan.mu);
    if (pol.middle_mode >= 2) {
        plan.scratch_ring_mid.ensure(
            pol.first->host.aic * 2ULL * static_cast<uint64_t>(pol.first->host.single_m) * 1024ULL * 4ULL);
        const uint64_t policy = ntt_handoff_policy(pol.middle_mode == 3, true);
        check_acl(NTT_FHE_CALL_MIDDLE_RING(
            pol.first->host.aic, g_stream, plan.scratch_packed.ptr, plan.rhs1.ptr, next_packed_ptr,
            plan.scratch_ring_mid.ptr, q, mu, plan.twiddle.ptr, plan.shoup.ptr, batch, plan.limbs,
            static_cast<uint64_t>(pol.first->host.aic), policy, plan.scratch_workspace.ptr, pol.first->device.ptr));
        return;
    }
    launch_matrix_cube(
        *pol.first, plan.scratch_packed.ptr, plan.rhs1.ptr, plan.scratch_cube.ptr, plan.limbs,
        plan.scratch_workspace.ptr);
    check_acl(NTT_FHE_CALL_MIDDLE_PACK(
        blocks, g_stream, plan.scratch_cube.ptr, plan.scratch_sums.ptr, plan.sums1.ptr, plan.twiddle.ptr,
        plan.shoup.ptr, q, mu, next_packed_ptr, plan.scratch_middle.ptr, batch, plan.limbs, uint64_t(256)));
    if constexpr (!turbofhe_npu::ntt_signed_digits) {
        check_acl(NTT_FHE_CALL_MIDDLE_ROWSUMS(
            blocks, g_stream, plan.scratch_middle.ptr, plan.scratch_sums.ptr, batch, plan.limbs));
    }
}

void run_matrix_finish_device(
    MatrixPlan& plan, const MatrixExecPolicy& pol, uint32_t blocks, uint64_t batch, void* next_packed_ptr,
    uint32_t* output)
{
    auto* q = const_cast<uint32_t*>(plan.qs);
    auto* mu = const_cast<uint64_t*>(plan.mu);
    void* finish_dst = plan.inverse ? plan.scratch_middle.ptr : static_cast<void*>(output);
    if (pol.finish_mode >= 2) {
        plan.scratch_ring_fin.ensure(
            pol.last->host.aic * 2ULL * static_cast<uint64_t>(pol.last->host.single_m) * 1024ULL * 4ULL);
        const uint64_t policy = ntt_handoff_policy(pol.finish_mode == 3, false);
        check_acl(NTT_FHE_CALL_FINISH_RING(
            pol.last->host.aic, g_stream, next_packed_ptr, plan.rhs3.ptr, finish_dst, plan.scratch_ring_fin.ptr, q, mu,
            nullptr, nullptr, batch, plan.limbs, uint64_t(0), static_cast<uint64_t>(pol.last->host.aic), policy,
            plan.scratch_workspace.ptr, pol.last->device.ptr));
        return;
    }
    launch_matrix_cube(
        *pol.last, next_packed_ptr, plan.rhs3.ptr, plan.scratch_cube.ptr, plan.limbs, plan.scratch_workspace.ptr);
    check_acl(NTT_FHE_CALL_EPILOGUE_VECTOR(
        blocks, g_stream, plan.scratch_cube.ptr, plan.scratch_sums.ptr, plan.sums3.ptr, plan.twiddle.ptr,
        plan.shoup.ptr, q, mu, finish_dst, batch, plan.limbs, uint64_t(256), uint64_t(256), uint64_t(0)));
}

void run_matrix_device(MatrixPlan& plan, const uint32_t* input, uint32_t* output, uint64_t batch, uint64_t input_limbs)
{
    ensure_init(g_device_id);
    const MatrixExecPolicy pol = resolve_matrix_policy(batch, plan.limbs);
    prepare_matrix_scratch(plan, pol, batch, batch * 256ULL);
    void* next_packed_ptr = pol.middle_mode >= 2 ? plan.scratch_next_packed.ptr : plan.scratch_packed.ptr;
    const uint32_t blocks = turbofhe_npu::platform::vector_blocks();
    auto* q = const_cast<uint32_t*>(plan.qs);
    check_acl(NTT_FHE_CALL_PACK_STRIDED(
        blocks, g_stream, const_cast<uint32_t*>(input), plan.scratch_packed.ptr, plan.scratch_sums.ptr, q, batch,
        plan.limbs, uint64_t(256), uint64_t(256), plan.inverse, input_limbs));
    run_matrix_middle_device(plan, pol, blocks, batch, next_packed_ptr);
    run_matrix_finish_device(plan, pol, blocks, batch, next_packed_ptr, output);
    if (plan.inverse) {
        check_acl(NTT_FHE_CALL_TRANSPOSE_VECTOR(
            blocks, g_stream, plan.scratch_middle.ptr, output, batch * plan.limbs, uint64_t(256), uint64_t(256)));
    }
    check_acl(aclrtSynchronizeStream(g_stream));
}

#else // CANN_CRYPTO_NTT_FHE_HOST_SIM

inline uint32_t sim_mul_mod(uint32_t a, uint32_t b, uint32_t q)
{
    if (q == 0U) {
        return 0U;
    }
    return static_cast<uint32_t>((static_cast<uint64_t>(a) * b) % q);
}

inline uint32_t sim_bitrev(uint32_t x, uint32_t bits)
{
    uint32_t y = 0;
    for (uint32_t b = 0; b < bits; ++b) {
        y = (y << 1U) | (x & 1U);
        x >>= 1U;
    }
    return y;
}

inline uint32_t sim_mat_root(const uint32_t* roots, uint64_t limb, uint32_t exponent, uint32_t q, bool inverse)
{
    if (q == 0U) {
        return 0U;
    }
    exponent &= 131071U;
    const bool negative = exponent >= 65536U;
    exponent &= 65535U;
    uint32_t value = 1U;
    if (exponent != 0U) {
        value = roots[limb * 65536ULL + sim_bitrev(exponent, 16U)];
        if (inverse) {
            value = static_cast<uint32_t>((static_cast<uint64_t>(value) * 2ULL) % q);
        }
    }
    return negative ? (q - value) : value;
}

inline int8_t sim_balanced_byte(uint32_t value, uint32_t byte, uint32_t q)
{
    const int64_t centered = (value > q / 2U) ? (static_cast<int64_t>(value) - q) : static_cast<int64_t>(value);
    const uint32_t biased = static_cast<uint32_t>(centered + static_cast<int64_t>(0x80808080U));
    return static_cast<int8_t>(static_cast<int32_t>((biased >> (byte * 8U)) & 0xffU) - 128);
}

inline uint32_t sim_clz32(uint32_t v)
{
    uint32_t n = 0;
    for (int bit = 31; bit >= 0; --bit) {
        if ((v & (1U << bit)) != 0U) {
            break;
        }
        ++n;
    }
    return n;
}

inline uint32_t sim_reconstruct_signed_barrett(const int32_t cols[4], uint32_t q, uint64_t mu)
{
    uint32_t biased[4];
    const uint32_t byte_bias = 1U << 24;
    const uint32_t prime_bias_high = q - 65793U;
    for (uint32_t b = 0; b < 3; ++b) {
        biased[b] = static_cast<uint32_t>(cols[b]) + byte_bias;
    }
    biased[3] = static_cast<uint32_t>(cols[3]) + prime_bias_high;

    uint32_t words[4];
    words[0] = biased[0];
    for (uint32_t b = 1; b < 4; ++b) {
        words[b] = biased[b] + (words[b - 1] >> 8);
    }
    const uint32_t lo =
        (words[0] & 0xffU) | ((words[1] & 0xffU) << 8) | ((words[2] & 0xffU) << 16) | ((words[3] & 0xffU) << 24);
    const uint32_t hi = words[3] >> 8;

    const uint32_t shift = 30U - sim_clz32(q);
    const uint32_t inv_shift = (32U - shift) & 31U;
    const uint32_t reciprocal = static_cast<uint32_t>(mu >> (32U - shift));
    const uint32_t z = (lo >> shift) + (hi << inv_shift);
    const uint32_t quotient = static_cast<uint32_t>((static_cast<uint64_t>(z) * reciprocal) >> 32);
    uint32_t rem = lo - quotient * q;
    if (rem >= q) {
        rem -= q;
    }
    return rem;
}

inline uint32_t sim_mul_shoup(uint32_t a, uint32_t w, uint32_t w_shoup, uint32_t q)
{
    const uint32_t quot = static_cast<uint32_t>((static_cast<uint64_t>(a) * w_shoup) >> 32);
    uint32_t r = a * w - quot * q;
    if (r >= q) {
        r -= q;
    }
    return r;
}

uint32_t sim_inv_256(uint32_t q)
{
    uint32_t inv = 1U;
    for (uint32_t k = 0; k < 8U; ++k) {
        inv = static_cast<uint32_t>((static_cast<uint64_t>(inv) + ((inv & 1U) ? q : 0ULL)) / 2ULL);
    }
    return inv;
}

void sim_fill_limb_weights(
    const uint32_t* roots, uint64_t limb, uint32_t q, bool inverse, std::vector<uint32_t>& w1,
    std::vector<uint32_t>& w3, uint32_t* tw_out, uint32_t* shoup_out)
{
    if (q == 0U) {
        return;
    }
    constexpr uint32_t T = 256U;
    const uint32_t inv_dim = inverse ? sim_inv_256(q) : 1U;
    for (uint32_t i = 0U; i < T; ++i) {
        const uint32_t rev_i = sim_bitrev(i, 8U);
        for (uint32_t j = 0U; j < T; ++j) {
            const uint32_t rev_j = sim_bitrev(j, 8U);
            uint32_t v1 = 0U;
            uint32_t v3 = 0U;
            uint32_t tw = 0U;
            if (!inverse) {
                v1 = sim_mat_root(roots, limb, T * (2U * rev_i + 1U) * j, q, false);
                v3 = sim_mat_root(roots, limb, 2U * T * rev_i * j, q, false);
                tw = sim_mat_root(roots, limb, (2U * rev_j + 1U) * i, q, false);
            } else {
                v1 = sim_mat_root(roots, limb, 2U * T * rev_j * i, q, true);
                v3 = sim_mul_mod(sim_mat_root(roots, limb, T * i * (2U * rev_j + 1U), q, true), inv_dim, q);
                tw = sim_mul_mod(sim_mat_root(roots, limb, (2U * rev_i + 1U) * j, q, true), inv_dim, q);
            }
            w1[i * T + j] = v1;
            w3[i * T + j] = v3;
            tw_out[i * T + j] = tw;
            shoup_out[i * T + j] = static_cast<uint32_t>((static_cast<uint64_t>(tw) << 32) / q);
        }
    }
}

void sim_pack_rhs_col(const std::vector<uint32_t>& w, uint32_t output, uint32_t byte_out, uint32_t q, int8_t* col_dst)
{
    if (q == 0U) {
        return;
    }
    constexpr uint32_t T = 256U;
    for (uint32_t source = 0U; source < T; ++source) {
        const uint32_t weight = w[output * T + source];
        for (uint32_t byte_in = 0U; byte_in < 4U; ++byte_in) {
            const uint32_t shifted = static_cast<uint32_t>((static_cast<uint64_t>(weight) << (byte_in * 8U)) % q);
            col_dst[source * 4U + byte_in] = sim_balanced_byte(shifted, byte_out, q);
        }
    }
}

void sim_pack_rhs_limb(const std::vector<uint32_t>& w, uint32_t q, int8_t* dst)
{
    constexpr uint32_t T = 256U;
    for (uint32_t output = 0U; output < T; ++output) {
        for (uint32_t byte_out = 0U; byte_out < 4U; ++byte_out) {
            sim_pack_rhs_col(w, output, byte_out, q, dst + (output * 4ULL + byte_out) * 1024ULL);
        }
    }
}

struct MatrixPlan {
    uint64_t limbs;
    bool inverse;
    std::vector<uint32_t> qs;
    std::vector<uint64_t> mu;
    std::vector<int8_t> rhs1;
    std::vector<int8_t> rhs3;
    std::vector<uint32_t> twiddle;
    std::vector<uint32_t> shoup;

    MatrixPlan(uint64_t l, bool inv, const uint32_t* q_ptr, const uint64_t* mu_ptr, const uint32_t* roots)
        : limbs(l),
          inverse(inv),
          qs(q_ptr, q_ptr + l),
          mu(mu_ptr, mu_ptr + l),
          rhs1(l * 1024ULL * 1024ULL),
          rhs3(l * 1024ULL * 1024ULL),
          twiddle(l * 65536ULL),
          shoup(l * 65536ULL)
    {
        std::vector<uint32_t> w1(65536ULL);
        std::vector<uint32_t> w3(65536ULL);
        for (uint64_t limb = 0; limb < limbs; ++limb) {
            const uint32_t q = qs[limb];
            require(q > 1U && q < 0x80000000U && (q & 1U) == 1U, "signed matrix NTT requires odd 1 < q < 2^31");
            sim_fill_limb_weights(
                roots, limb, q, inverse, w1, w3, twiddle.data() + limb * 65536ULL, shoup.data() + limb * 65536ULL);
            sim_pack_rhs_limb(w1, q, rhs1.data() + limb * 1024ULL * 1024ULL);
            sim_pack_rhs_limb(w3, q, rhs3.data() + limb * 1024ULL * 1024ULL);
        }
    }
};

void sim_butterfly_group(uint32_t* poly, uint32_t q, uint32_t w, uint64_t base, uint64_t h, bool inverse)
{
    if (q == 0U) {
        return;
    }
    for (uint64_t j = 0; j < h; ++j) {
        const uint64_t idx = base + j;
        const uint32_t a = poly[idx];
        const uint32_t z = poly[idx + h];
        if (inverse) {
            const uint32_t sum = static_cast<uint32_t>((static_cast<uint64_t>(a) + z) % q);
            poly[idx] = static_cast<uint32_t>((static_cast<uint64_t>(sum) + ((sum & 1U) ? q : 0ULL)) / 2ULL);
            poly[idx + h] = sim_mul_mod(static_cast<uint32_t>((static_cast<uint64_t>(a) + q - z) % q), w, q);
        } else {
            const uint32_t t = sim_mul_mod(z, w, q);
            poly[idx] = static_cast<uint32_t>((static_cast<uint64_t>(a) + t) % q);
            poly[idx + h] = static_cast<uint32_t>((static_cast<uint64_t>(a) + q - t) % q);
        }
    }
}

void sim_butterfly_poly(uint32_t* poly, uint32_t q, const uint32_t* limb_roots, uint64_t n, uint64_t h, bool inverse)
{
    if (h == 0ULL) {
        return;
    }
    const uint64_t m = n / (2ULL * h);
    for (uint64_t g = 0; g < m; ++g) {
        sim_butterfly_group(poly, q, limb_roots[m + g], g * 2ULL * h, h, inverse);
    }
}

void sim_butterfly_ntt(
    uint32_t* data, const uint32_t* qs, const uint32_t* roots, uint64_t batch, uint64_t limbs, uint64_t n, bool inverse)
{
    for (uint64_t h = inverse ? 1ULL : (n / 2ULL); h > 0ULL && h < n; h = inverse ? (h * 2ULL) : (h / 2ULL)) {
        for (uint64_t b = 0; b < batch; ++b) {
            for (uint64_t l = 0; l < limbs; ++l) {
                sim_butterfly_poly(data + (b * limbs + l) * n, qs[l], roots + l * n, n, h, inverse);
            }
        }
    }
}

void sim_pack_matrix_a(const uint32_t* src, uint32_t q, bool row_major, std::vector<int8_t>& packed_a)
{
    if (q == 0U) {
        return;
    }
    constexpr uint32_t D = 256U;
    for (uint32_t other = 0U; other < D; ++other) {
        int8_t* row_dst = packed_a.data() + other * 1024ULL;
        for (uint32_t source = 0U; source < D; ++source) {
            const uint32_t val = row_major ? src[other * D + source] : src[source * D + other];
            const uint32_t canon = val % q;
            for (uint32_t byte = 0U; byte < 4U; ++byte) {
                row_dst[source * 4U + byte] = sim_balanced_byte(canon, byte, q);
            }
        }
    }
}

void sim_cube_dot4(const int8_t* a_row, const int8_t* rhs, uint32_t col, int32_t partial[4])
{
    for (uint32_t byte_out = 0U; byte_out < 4U; ++byte_out) {
        const int8_t* b_col = rhs + (col * 4ULL + byte_out) * 1024ULL;
        int32_t acc = 0;
        for (uint32_t k = 0U; k < 1024U; ++k) {
            acc += static_cast<int32_t>(a_row[k]) * static_cast<int32_t>(b_col[k]);
        }
        partial[byte_out] = acc;
    }
}

void sim_matrix_round1(
    const std::vector<int8_t>& packed_a, const int8_t* rhs1, const uint32_t* tw, const uint32_t* tw_shoup, uint32_t q,
    uint64_t mu, std::vector<uint32_t>& middle)
{
    constexpr uint32_t D = 256U;
    for (uint32_t row = 0U; row < D; ++row) {
        const int8_t* a_row = packed_a.data() + row * 1024ULL;
        for (uint32_t col = 0U; col < D; ++col) {
            int32_t partial[4];
            sim_cube_dot4(a_row, rhs1, col, partial);
            const uint32_t reduced = sim_reconstruct_signed_barrett(partial, q, mu);
            const uint32_t idx = row * D + col;
            middle[idx] = sim_mul_shoup(reduced, tw[idx], tw_shoup[idx], q);
        }
    }
}

void sim_matrix_round2(
    const std::vector<int8_t>& packed_a, const int8_t* rhs3, uint32_t q, uint64_t mu, uint32_t* write_target)
{
    constexpr uint32_t D = 256U;
    for (uint32_t row = 0U; row < D; ++row) {
        const int8_t* a_row = packed_a.data() + row * 1024ULL;
        for (uint32_t col = 0U; col < D; ++col) {
            int32_t partial[4];
            sim_cube_dot4(a_row, rhs3, col, partial);
            write_target[row * D + col] = sim_reconstruct_signed_barrett(partial, q, mu);
        }
    }
}

void sim_transpose_256(const uint32_t* src, uint32_t* dst)
{
    constexpr uint32_t D = 256U;
    for (uint32_t i = 0U; i < D; ++i) {
        for (uint32_t j = 0U; j < D; ++j) {
            dst[j * D + i] = src[i * D + j];
        }
    }
}

void sim_matrix_run(
    const MatrixPlan& plan, const uint32_t* input, uint32_t* output, uint64_t batch, uint64_t input_limbs)
{
    std::vector<int8_t> packed_a(256ULL * 1024ULL);
    std::vector<uint32_t> middle(65536ULL);
    std::vector<uint32_t> stage2_out(65536ULL);
    for (uint64_t b = 0; b < batch; ++b) {
        for (uint64_t l = 0; l < plan.limbs; ++l) {
            const uint32_t q = plan.qs[l];
            const uint64_t mu = plan.mu[l];
            const uint32_t* src = input + (b * input_limbs + l) * 65536ULL;
            uint32_t* dst = output + (b * plan.limbs + l) * 65536ULL;
            sim_pack_matrix_a(src, q, plan.inverse, packed_a);
            sim_matrix_round1(
                packed_a, plan.rhs1.data() + l * 1024ULL * 1024ULL, plan.twiddle.data() + l * 65536ULL,
                plan.shoup.data() + l * 65536ULL, q, mu, middle);
            sim_pack_matrix_a(middle.data(), q, false, packed_a);
            sim_matrix_round2(
                packed_a, plan.rhs3.data() + l * 1024ULL * 1024ULL, q, mu, plan.inverse ? stage2_out.data() : dst);
            if (plan.inverse) {
                sim_transpose_256(stage2_out.data(), dst);
            }
        }
    }
}

#endif

} // namespace

extern "C" {

int ascend_ntt_init(int device_id)
{
    return guarded([&] {
        require(device_id >= 0, "device_id must be nonnegative");
#ifndef CANN_CRYPTO_NTT_FHE_HOST_SIM
        ensure_init(device_id);
#endif
    });
}

int ascend_ntt_synchronize(void)
{
    return guarded([&] {
#ifndef CANN_CRYPTO_NTT_FHE_HOST_SIM
        ensure_init(g_device_id);
        check_acl(aclrtSynchronizeStream(g_stream));
#endif
    });
}

int ascend_ntt_is_simulation(void)
{
#ifdef CANN_CRYPTO_NTT_FHE_HOST_SIM
    return 1;
#else
    return 0;
#endif
}

const char* ascend_ntt_last_error(void) { return g_last_error.c_str(); }

int ascend_ntt_alloc(void** ptr, size_t bytes)
{
    return guarded([&] {
        require(ptr != nullptr, "null pointer output");
        size_t alloc_bytes = bytes > 0 ? bytes : 1;
#ifdef CANN_CRYPTO_NTT_FHE_HOST_SIM
        *ptr = std::malloc(alloc_bytes);
        if (!*ptr) {
            throw std::bad_alloc();
        }
#else
        ensure_init(g_device_id);
        alloc_bytes = (alloc_bytes + 511U) / 512U * 512U;
        check_acl(aclrtMalloc(ptr, alloc_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
#endif
    });
}

int ascend_ntt_free(void* ptr)
{
    return guarded([&] {
        if (!ptr) {
            return;
        }
#ifdef CANN_CRYPTO_NTT_FHE_HOST_SIM
        std::free(ptr);
#else
        ensure_init(g_device_id);
        check_acl(aclrtFree(ptr));
#endif
    });
}

int ascend_ntt_copy(void* dst, const void* src, size_t bytes, int kind)
{
    return guarded([&] {
        require(kind >= 0 && kind <= 3, "copy kind must be 0..3");
        if (bytes == 0) {
            return;
        }
        require(dst != nullptr && src != nullptr, "null copy pointer");
#ifdef CANN_CRYPTO_NTT_FHE_HOST_SIM
        copy_bytes_safe(dst, src, bytes);
#else
        ensure_init(g_device_id);
        if (kind == 0) {
            copy_bytes_safe(dst, src, bytes);
        } else {
            check_acl(aclrtSynchronizeStream(g_stream));
            aclrtMemcpyKind acl_kind = kind == 1 ?
                                           ACL_MEMCPY_HOST_TO_DEVICE :
                                           (kind == 2 ? ACL_MEMCPY_DEVICE_TO_HOST : ACL_MEMCPY_DEVICE_TO_DEVICE);
            check_acl(aclrtMemcpy(dst, bytes, src, bytes, acl_kind));
        }
#endif
    });
}

int ascend_ntt_u32(
    uint32_t* data, const uint32_t* primes, const uint64_t* mu, const uint32_t* roots, const uint32_t* shoup,
    uint64_t batch, uint64_t limbs, uint64_t n, int inverse, int optimized)
{
    return guarded([&] {
        require(
            data && primes && mu && roots && shoup && batch && limbs && n >= 32ULL && !(n & (n - 1ULL)),
            "invalid NTT buffers or power-of-two shape (N >= 32)");
        require(inverse == 0 || inverse == 1, "inverse must be 0 or 1");
#ifdef CANN_CRYPTO_NTT_FHE_HOST_SIM
        (void)mu;
        (void)shoup;
        (void)optimized;
        sim_butterfly_ntt(data, primes, roots, batch, limbs, n, inverse != 0);
#else
        ensure_init(g_device_id);
        auto* q = const_cast<uint32_t*>(primes);
        auto* r = const_cast<uint32_t*>(roots);
        auto* s = const_cast<uint32_t*>(shoup);
        const uint32_t blocks = turbofhe_npu::platform::vector_blocks();
        if (optimized && n >= 256ULL) {
            launch_vector_ntt_device(blocks, data, q, r, s, batch, limbs, n, inverse != 0);
        } else {
            launch_scalar_ntt_device(blocks, data, q, const_cast<uint64_t*>(mu), r, batch, limbs, n, inverse != 0);
        }
        check_acl(aclrtSynchronizeStream(g_stream));
#endif
    });
}

int ascend_intt_from_u32(
    const uint32_t* input, uint32_t* output, const uint32_t* primes, const uint64_t* mu, const uint32_t* roots,
    const uint32_t* shoup, uint64_t batch, uint64_t limbs, uint64_t n, uint64_t input_limbs)
{
    return guarded([&] {
        require(
            input && output && primes && mu && roots && shoup && batch && limbs && n >= 256ULL && !(n & (n - 1ULL)) &&
                input_limbs >= limbs,
            "invalid direct INTT buffers or strides");
        require(input != output || input_limbs == limbs, "in-place direct INTT requires input_limbs == limbs");
#ifdef CANN_CRYPTO_NTT_FHE_HOST_SIM
        (void)mu;
        (void)shoup;
        for (uint64_t b = 0; b < batch; ++b) {
            copy_bytes_safe(output + b * limbs * n, input + b * input_limbs * n, limbs * n * sizeof(uint32_t));
        }
        sim_butterfly_ntt(output, primes, roots, batch, limbs, n, true);
#else
        ensure_init(g_device_id);
        const uint64_t max_stages = read_ntt_max_stages();
        auto* q = const_cast<uint32_t*>(primes);
        auto* r = const_cast<uint32_t*>(roots);
        auto* s = const_cast<uint32_t*>(shoup);
        const uint32_t blocks = turbofhe_npu::platform::vector_blocks();
        check_acl(NTT_FHE_CALL_LOCAL6(
            blocks, g_stream, const_cast<uint32_t*>(input), output, q, r, s, batch, limbs, n, input_limbs, uint64_t(0),
            uint64_t(0), uint64_t(1)));
        launch_vector_ntt_stages(blocks, output, q, r, s, batch, limbs, n, max_stages, true);
        check_acl(aclrtSynchronizeStream(g_stream));
#endif
    });
}

int ascend_matrix_ntt_plan_create(
    void** handle, const uint32_t* primes, const uint64_t* mu, const uint32_t* roots, uint64_t limbs, int inverse)
{
    return guarded([&] {
        require(
            handle && primes && mu && roots && limbs && limbs <= 128ULL && (inverse == 0 || inverse == 1),
            "invalid matrix NTT plan arguments");
#ifdef CANN_CRYPTO_NTT_FHE_HOST_SIM
        auto plan = std::make_unique<MatrixPlan>(limbs, inverse != 0, primes, mu, roots);
        *handle = plan.release();
#else
        ensure_init(g_device_id);
        if constexpr (turbofhe_npu::ntt_signed_digits) {
            std::vector<uint32_t> host_q(limbs);
            check_acl(aclrtMemcpy(
                host_q.data(), limbs * sizeof(uint32_t), primes, limbs * sizeof(uint32_t), ACL_MEMCPY_DEVICE_TO_HOST));
            for (uint32_t q : host_q) {
                require(q > 1U && q < 0x80000000U, "signed matrix NTT requires 1 < q < 2^31");
            }
        }
        auto plan = std::make_unique<MatrixPlan>(limbs, static_cast<uint64_t>(inverse), primes, mu);
        DeviceBuffer w1(limbs * 65536ULL * 4ULL);
        DeviceBuffer w3(limbs * 65536ULL * 4ULL);
        auto* q = const_cast<uint32_t*>(primes);
        const uint32_t blocks = turbofhe_npu::platform::vector_blocks();
        check_acl(NTT_FHE_CALL_PREPARE_ROOTS(
            blocks, g_stream, const_cast<uint32_t*>(roots), q, w1.ptr, w3.ptr, plan->twiddle.ptr, plan->shoup.ptr,
            limbs, static_cast<uint64_t>(inverse)));
        check_acl(NTT_FHE_CALL_PACK_RHS_NZ(
            blocks, g_stream, w1.ptr, q, plan->rhs1.ptr, plan->sums1.ptr, limbs, uint64_t(256)));
        check_acl(NTT_FHE_CALL_PACK_RHS_NZ(
            blocks, g_stream, w3.ptr, q, plan->rhs3.ptr, plan->sums3.ptr, limbs, uint64_t(256)));
        check_acl(aclrtSynchronizeStream(g_stream));
        *handle = plan.release();
#endif
    });
}

int ascend_matrix_ntt_plan_destroy(void* handle)
{
    return guarded([&] { delete static_cast<MatrixPlan*>(handle); });
}

int ascend_matrix_ntt_run(void* handle, const uint32_t* input, uint32_t* output, uint64_t batch, uint64_t input_limbs)
{
    return guarded([&] {
        auto* plan = static_cast<MatrixPlan*>(handle);
        require(
            plan && input && output && batch && batch <= 2047ULL && input_limbs >= plan->limbs,
            "invalid matrix NTT transform arguments");
#ifdef CANN_CRYPTO_NTT_FHE_HOST_SIM
        sim_matrix_run(*plan, input, output, batch, input_limbs);
#else
        run_matrix_device(*plan, input, output, batch, input_limbs);
#endif
    });
}

} // extern "C"
