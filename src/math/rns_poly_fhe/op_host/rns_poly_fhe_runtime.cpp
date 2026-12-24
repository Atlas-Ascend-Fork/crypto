/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "rns_poly_fhe_ops.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>

#include "rns_poly_fhe_internal.h"

#ifndef CANN_CRYPTO_RNS_POLY_FHE_HOST_SIM
#include <acl/acl.h>

#include "rns_poly_fhe_platform.h"

#ifdef CANN_CRYPTO_RNS_POLY_FHE_USE_ASC
extern "C" {
aclError RnsPolyFheLaunchBinaryScalar(
    uint32_t blockDim, void* stream, void* a, void* b, void* out, void* primes, void* mu, uint64_t batch,
    uint64_t limbs, uint64_t n, uint64_t aBatch, uint64_t bBatch, uint64_t bN, uint64_t op);
aclError RnsPolyFheLaunchBinaryVector(
    uint32_t blockDim, void* stream, void* a, void* b, void* out, void* primes, void* mu, uint64_t batch,
    uint64_t limbs, uint64_t n, uint64_t aBatch, uint64_t bBatch, uint64_t bN, uint64_t op);
aclError RnsPolyFheLaunchCtMulScalar(
    uint32_t blockDim, void* stream, void* a0, void* a1, void* b0, void* b1, void* o0, void* o1, void* o2, void* primes,
    void* mu, uint64_t batch, uint64_t limbs, uint64_t n);
aclError RnsPolyFheLaunchCtMulVector(
    uint32_t blockDim, void* stream, void* a0, void* a1, void* b0, void* b1, void* o0, void* o1, void* o2, void* primes,
    void* mu, uint64_t batch, uint64_t limbs, uint64_t n);
aclError RnsPolyFheLaunchCtSquareVector(
    uint32_t blockDim, void* stream, void* a0, void* a1, void* o0, void* o1, void* o2, void* primes, void* mu,
    uint64_t batch, uint64_t limbs, uint64_t n);
aclError RnsPolyFheLaunchMacScalar(
    uint32_t blockDim, void* stream, void* x, void* p, void* out, void* primes, void* mu, uint64_t terms,
    uint64_t limbs, uint64_t n);
aclError RnsPolyFheLaunchMacVector(
    uint32_t blockDim, void* stream, void* x, void* p, void* out, void* primes, void* mu, uint64_t terms,
    uint64_t limbs, uint64_t n);
aclError RnsPolyFheLaunchKsIpScalar(
    uint32_t blockDim, void* stream, void* x, void* key0, void* key1, void* out, void* primes, void* mu, void* orig0,
    void* orig1, void* factors, uint64_t batch, uint64_t limbs, uint64_t n, uint64_t digits, uint64_t keyLimbs,
    uint64_t currentLimbs, uint64_t specialOffset, uint64_t originalLimbs, uint64_t hasAffine);
aclError RnsPolyFheLaunchKsIpVector(
    uint32_t blockDim, void* stream, void* x, void* key0, void* key1, void* out, void* primes, void* mu, void* orig0,
    void* orig1, void* factors, uint64_t batch, uint64_t limbs, uint64_t n, uint64_t digits, uint64_t keyLimbs,
    uint64_t currentLimbs, uint64_t specialOffset, uint64_t originalLimbs, uint64_t hasAffine);
}
#define RNS_CALL_BINARY_SCALAR RnsPolyFheLaunchBinaryScalar
#define RNS_CALL_BINARY_VECTOR RnsPolyFheLaunchBinaryVector
#define RNS_CALL_CT_MUL_SCALAR RnsPolyFheLaunchCtMulScalar
#define RNS_CALL_CT_MUL_VECTOR RnsPolyFheLaunchCtMulVector
#define RNS_CALL_CT_SQUARE_VECTOR RnsPolyFheLaunchCtSquareVector
#define RNS_CALL_MAC_SCALAR RnsPolyFheLaunchMacScalar
#define RNS_CALL_MAC_VECTOR RnsPolyFheLaunchMacVector
#define RNS_CALL_KS_IP_SCALAR RnsPolyFheLaunchKsIpScalar
#define RNS_CALL_KS_IP_VECTOR RnsPolyFheLaunchKsIpVector
#else
#include "aclrtlaunch_rns_poly_binary_scalar_u32.h"
#include "aclrtlaunch_rns_poly_binary_vector_u32.h"
#include "aclrtlaunch_rns_poly_ct_mul_scalar_u32.h"
#include "aclrtlaunch_rns_poly_ct_mul_vector_u32.h"
#include "aclrtlaunch_rns_poly_ct_square_vector_u32.h"
#include "aclrtlaunch_rns_poly_ks_ip_scalar_u32.h"
#include "aclrtlaunch_rns_poly_ks_ip_vector_u32.h"
#include "aclrtlaunch_rns_poly_mac_scalar_u32.h"
#include "aclrtlaunch_rns_poly_mac_vector_u32.h"
#define RNS_CALL_BINARY_SCALAR ACLRT_LAUNCH_KERNEL(rns_poly_binary_scalar_u32)
#define RNS_CALL_BINARY_VECTOR ACLRT_LAUNCH_KERNEL(rns_poly_binary_vector_u32)
#define RNS_CALL_CT_MUL_SCALAR ACLRT_LAUNCH_KERNEL(rns_poly_ct_mul_scalar_u32)
#define RNS_CALL_CT_MUL_VECTOR ACLRT_LAUNCH_KERNEL(rns_poly_ct_mul_vector_u32)
#define RNS_CALL_CT_SQUARE_VECTOR ACLRT_LAUNCH_KERNEL(rns_poly_ct_square_vector_u32)
#define RNS_CALL_MAC_SCALAR ACLRT_LAUNCH_KERNEL(rns_poly_mac_scalar_u32)
#define RNS_CALL_MAC_VECTOR ACLRT_LAUNCH_KERNEL(rns_poly_mac_vector_u32)
#define RNS_CALL_KS_IP_SCALAR ACLRT_LAUNCH_KERNEL(rns_poly_ks_ip_scalar_u32)
#define RNS_CALL_KS_IP_VECTOR ACLRT_LAUNCH_KERNEL(rns_poly_ks_ip_vector_u32)
#endif
#endif

namespace {

thread_local std::string g_last_error;
std::recursive_mutex g_mutex;

#ifndef CANN_CRYPTO_RNS_POLY_FHE_HOST_SIM
bool g_initialized = false;
int g_device_id = 0;
aclrtStream g_stream = nullptr;
#endif

void Require(bool condition, const char* message)
{
    if (!condition) {
        throw std::invalid_argument(message);
    }
}

void CopyBytesSafe(void* dst, const void* src, size_t bytes)
{
    auto* d = static_cast<uint8_t*>(dst);
    const auto* s = static_cast<const uint8_t*>(src);
    std::less<const uint8_t*> ptr_less;
    if (ptr_less(d, s)) {
        std::copy(s, s + bytes, d);
    } else if (ptr_less(s, d)) {
        std::copy_backward(s, s + bytes, d + bytes);
    }
}

template <class Fn>
int Guarded(Fn&& fn)
{
    std::lock_guard<std::recursive_mutex> lock(g_mutex);
    try {
        fn();
        g_last_error.clear();
        return 0;
    } catch (const std::exception& ex) {
        g_last_error = ex.what();
        return 1;
    } catch (...) {
        g_last_error = "unknown rns_poly_fhe runtime error";
        return 1;
    }
}

void ValidateBinaryDesc(const AscendRnsBinaryDesc* desc)
{
    Require(desc != nullptr, "binary descriptor is null");
    Require(
        desc->a != nullptr && desc->b != nullptr && desc->out != nullptr && desc->primes != nullptr &&
            desc->mu != nullptr,
        "binary buffer pointers must be non-null");
    const char* err = nullptr;
    cann_crypto::rns_poly_fhe::BinaryPlan plan{};
    auto st = cann_crypto::rns_poly_fhe::PrepareBinaryPlan(
        desc->batch, desc->limbs, desc->n, desc->a_batch, desc->b_batch, desc->b_n, desc->op, plan, &err);
    Require(st == cann_crypto::rns_poly_fhe::Status::Success, err != nullptr ? err : "invalid binary descriptor");
}

void ValidateCtDesc(const AscendRnsCiphertextBinaryDesc* desc, bool needOut2)
{
    Require(desc != nullptr, "ciphertext descriptor is null");
    Require(
        desc->a0 != nullptr && desc->a1 != nullptr && desc->b0 != nullptr && desc->b1 != nullptr &&
            desc->out0 != nullptr && desc->out1 != nullptr && desc->primes != nullptr && desc->mu != nullptr,
        "ciphertext buffer pointers must be non-null");
    Require(desc->out0 != desc->out1, "ciphertext output buffers must be distinct");
    if (needOut2) {
        Require(desc->out2 != nullptr, "out2 must be non-null for ciphertext multiplication");
        Require(desc->out0 != desc->out2 && desc->out1 != desc->out2, "ciphertext output buffers must be distinct");
    }
    const char* err = nullptr;
    cann_crypto::rns_poly_fhe::CiphertextMulPlan plan{};
    auto st = cann_crypto::rns_poly_fhe::PrepareCiphertextMulPlan(
        desc->batch, desc->limbs, desc->n, desc->a0 == desc->b0 && desc->a1 == desc->b1, plan, &err);
    Require(st == cann_crypto::rns_poly_fhe::Status::Success, err != nullptr ? err : "invalid ciphertext descriptor");
}

bool ValidateKsIpDesc(const AscendRnsKeySwitchIpDesc* desc)
{
    Require(desc != nullptr, "keyswitch inner product descriptor is null");
    Require(
        desc->x != nullptr && desc->key0 != nullptr && desc->key1 != nullptr && desc->out != nullptr &&
            desc->primes != nullptr && desc->mu != nullptr,
        "keyswitch inner product pointers must be non-null");
    const bool any_aff = desc->original0 != nullptr || desc->original1 != nullptr || desc->factors != nullptr;
    const bool all_aff = desc->original0 != nullptr && desc->original1 != nullptr && desc->factors != nullptr;
    Require(!any_aff || all_aff, "original0, original1, and factors must be either all null or all non-null");
    const char* err = nullptr;
    cann_crypto::rns_poly_fhe::MacPlan plan{};
    std::vector<uint32_t> empty_primes;
    auto st = cann_crypto::rns_poly_fhe::PrepareKeySwitchIpPlan(
        desc->batch, desc->limbs, desc->n, desc->digits, desc->key_limbs, desc->current_limbs, desc->special_offset,
        all_aff, desc->original_limbs, empty_primes, plan, &err);
    Require(st == cann_crypto::rns_poly_fhe::Status::Success, err != nullptr ? err : "invalid keyswitch descriptor");
    return all_aff;
}

#ifdef CANN_CRYPTO_RNS_POLY_FHE_HOST_SIM

uint32_t HostModAdd(uint32_t a, uint32_t b, uint32_t q)
{
    if (q == 0U) {
        return 0U;
    }
    return static_cast<uint32_t>((static_cast<uint64_t>(a) + static_cast<uint64_t>(b)) % q);
}

uint32_t HostModSub(uint32_t a, uint32_t b, uint32_t q)
{
    if (q == 0U) {
        return 0U;
    }
    return static_cast<uint32_t>((static_cast<uint64_t>(a) + q - (b % q)) % q);
}

uint32_t HostModMul(uint32_t a, uint32_t b, uint32_t q)
{
    if (q == 0U) {
        return 0U;
    }
    return static_cast<uint32_t>((static_cast<uint64_t>(a) * static_cast<uint64_t>(b)) % q);
}

void CheckHostModuli(const uint32_t* primes, uint64_t limbs)
{
    for (uint64_t l = 0ULL; l < limbs; ++l) {
        Require(cann_crypto::rns_poly_fhe::IsValidRnsModulus(primes[l]), "invalid RNS modulus in host simulation");
    }
}

void RunSimBinary(const AscendRnsBinaryDesc& d)
{
    CheckHostModuli(d.primes, d.limbs);
    for (uint64_t k = 0ULL; k < d.batch; ++k) {
        for (uint64_t l = 0ULL; l < d.limbs; ++l) {
            const uint32_t q = d.primes[l];
            const uint64_t a_row = (d.a_batch == 1ULL ? 0ULL : k) * d.limbs + l;
            const uint64_t b_row = (d.b_batch == 1ULL ? 0ULL : k) * d.limbs + l;
            for (uint64_t i = 0ULL; i < d.n; ++i) {
                const uint32_t xv = d.a[a_row * d.n + i];
                const uint32_t yv = d.b[b_row * d.b_n + (d.b_n == 1ULL ? 0ULL : i)];
                uint32_t res = 0U;
                if (d.op == ASCEND_RNS_POLY_OP_ADD) {
                    res = HostModAdd(xv, yv, q);
                } else if (d.op == ASCEND_RNS_POLY_OP_SUB) {
                    res = HostModSub(xv, yv, q);
                } else {
                    res = HostModMul(xv, yv, q);
                }
                d.out[(k * d.limbs + l) * d.n + i] = res;
            }
        }
    }
}

void RunSimCtMul(const AscendRnsCiphertextBinaryDesc& d)
{
    CheckHostModuli(d.primes, d.limbs);
    for (uint64_t k = 0ULL; k < d.batch; ++k) {
        for (uint64_t l = 0ULL; l < d.limbs; ++l) {
            const uint32_t q = d.primes[l];
            const uint64_t base = (k * d.limbs + l) * d.n;
            for (uint64_t i = 0ULL; i < d.n; ++i) {
                const uint32_t u0 = d.a0[base + i];
                const uint32_t u1 = d.a1[base + i];
                const uint32_t v0 = d.b0[base + i];
                const uint32_t v1 = d.b1[base + i];
                d.out0[base + i] = HostModMul(u0, v0, q);
                d.out1[base + i] = HostModAdd(HostModMul(u0, v1, q), HostModMul(u1, v0, q), q);
                d.out2[base + i] = HostModMul(u1, v1, q);
            }
        }
    }
}

void RunSimMac(
    const uint32_t* x, const uint32_t* p, uint32_t* out, const uint32_t* primes, uint64_t terms, uint64_t limbs,
    uint64_t n)
{
    CheckHostModuli(primes, limbs);
    for (uint64_t cv = 0ULL; cv < 2ULL; ++cv) {
        for (uint64_t l = 0ULL; l < limbs; ++l) {
            const uint32_t q = primes[l];
            for (uint64_t i = 0ULL; i < n; ++i) {
                uint32_t acc = 0U;
                for (uint64_t t = 0ULL; t < terms; ++t) {
                    const uint32_t xv = x[((t * 2ULL + cv) * limbs + l) * n + i];
                    const uint32_t pv = p[(t * limbs + l) * n + i];
                    acc = HostModAdd(acc, HostModMul(xv, pv, q), q);
                }
                out[(cv * limbs + l) * n + i] = acc;
            }
        }
    }
}

uint32_t EvalSimKsIpElem(
    const AscendRnsKeySwitchIpDesc& d, const uint32_t* key, const uint32_t* orig, bool hasAffine, uint64_t b,
    uint64_t l, uint64_t kl, uint64_t i)
{
    const uint32_t q = d.primes[l];
    uint32_t acc = 0U;
    for (uint64_t dig = 0ULL; dig < d.digits; ++dig) {
        const uint32_t xv = d.x[((b * d.digits + dig) * d.limbs + l) * d.n + i];
        const uint32_t kv = key[(dig * d.key_limbs + kl) * d.n + i];
        acc = HostModAdd(acc, HostModMul(xv, kv, q), q);
    }
    if (hasAffine && l < d.current_limbs) {
        const uint32_t ov = orig[(b * d.original_limbs + l) * d.n + i];
        acc = HostModAdd(acc, HostModMul(ov, d.factors[l], q), q);
    }
    return acc;
}

void RunSimKsIp(const AscendRnsKeySwitchIpDesc& d, bool hasAffine)
{
    CheckHostModuli(d.primes, d.limbs);
    for (uint64_t c = 0ULL; c < 2ULL; ++c) {
        const uint32_t* key = c == 0ULL ? d.key0 : d.key1;
        const uint32_t* orig = c == 0ULL ? d.original0 : d.original1;
        for (uint64_t b = 0ULL; b < d.batch; ++b) {
            for (uint64_t l = 0ULL; l < d.limbs; ++l) {
                const uint64_t kl = l < d.current_limbs ? l : (l + d.special_offset - d.current_limbs);
                for (uint64_t i = 0ULL; i < d.n; ++i) {
                    d.out[((c * d.batch + b) * d.limbs + l) * d.n + i] =
                        EvalSimKsIpElem(d, key, orig, hasAffine, b, l, kl, i);
                }
            }
        }
    }
}

#else

void CheckAcl(aclError err, const char* context)
{
    if (err != ACL_SUCCESS) {
        throw std::runtime_error(std::string(context) + " failed with ACL error " + std::to_string(err));
    }
}

void EnsureDeviceReady()
{
    if (g_initialized) {
        CheckAcl(aclrtSetDevice(g_device_id), "aclrtSetDevice");
        return;
    }
    aclError init_err = aclInit(nullptr);
    if (init_err != ACL_SUCCESS && init_err != ACL_ERROR_REPEAT_INITIALIZE) {
        CheckAcl(init_err, "aclInit");
    }
    CheckAcl(aclrtSetDevice(g_device_id), "aclrtSetDevice");
    CheckAcl(aclrtCreateStream(&g_stream), "aclrtCreateStream");
    g_initialized = true;
}

bool UseVectorFastPath()
{
    const char* env = std::getenv("CANN_RNS_POLY_FHE_OPTIMIZED");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

aclrtMemcpyKind ToAclCopyKind(int kind)
{
    if (kind == 0) {
        return ACL_MEMCPY_HOST_TO_HOST;
    }
    if (kind == 1) {
        return ACL_MEMCPY_HOST_TO_DEVICE;
    }
    if (kind == 2) {
        return ACL_MEMCPY_DEVICE_TO_HOST;
    }
    if (kind == 3) {
        return ACL_MEMCPY_DEVICE_TO_DEVICE;
    }
    throw std::invalid_argument("copy kind must be 0(H2H), 1(H2D), 2(D2H), or 3(D2D)");
}

void LaunchDeviceBinary(const AscendRnsBinaryDesc& d)
{
    EnsureDeviceReady();
    const uint32_t blocks = cann_crypto::rns_poly_fhe::platform::VectorBlocks();
    const bool use_vec = UseVectorFastPath() && ((d.n % cann_crypto::rns_poly_fhe::kTileSmall) == 0ULL);
    if (use_vec) {
        CheckAcl(
            RNS_CALL_BINARY_VECTOR(
                blocks, g_stream, const_cast<uint32_t*>(d.a), const_cast<uint32_t*>(d.b), d.out,
                const_cast<uint32_t*>(d.primes), const_cast<uint64_t*>(d.mu), d.batch, d.limbs, d.n, d.a_batch,
                d.b_batch, d.b_n, static_cast<uint64_t>(d.op)),
            "rns_poly_binary_vector_u32");
    } else {
        CheckAcl(
            RNS_CALL_BINARY_SCALAR(
                blocks, g_stream, const_cast<uint32_t*>(d.a), const_cast<uint32_t*>(d.b), d.out,
                const_cast<uint32_t*>(d.primes), const_cast<uint64_t*>(d.mu), d.batch, d.limbs, d.n, d.a_batch,
                d.b_batch, d.b_n, static_cast<uint64_t>(d.op)),
            "rns_poly_binary_scalar_u32");
    }
    CheckAcl(aclrtSynchronizeStream(g_stream), "aclrtSynchronizeStream");
}

void LaunchDeviceCtMul(const AscendRnsCiphertextBinaryDesc& d)
{
    EnsureDeviceReady();
    const uint32_t blocks = cann_crypto::rns_poly_fhe::platform::VectorBlocks();
    const bool use_vec = UseVectorFastPath() && ((d.n % cann_crypto::rns_poly_fhe::kTileSmall) == 0ULL);
    const bool is_square = (d.a0 == d.b0 && d.a1 == d.b1);
    if (use_vec && is_square) {
        CheckAcl(
            RNS_CALL_CT_SQUARE_VECTOR(
                blocks, g_stream, const_cast<uint32_t*>(d.a0), const_cast<uint32_t*>(d.a1), d.out0, d.out1, d.out2,
                const_cast<uint32_t*>(d.primes), const_cast<uint64_t*>(d.mu), d.batch, d.limbs, d.n),
            "rns_poly_ct_square_vector_u32");
    } else if (use_vec) {
        CheckAcl(
            RNS_CALL_CT_MUL_VECTOR(
                blocks, g_stream, const_cast<uint32_t*>(d.a0), const_cast<uint32_t*>(d.a1), const_cast<uint32_t*>(d.b0),
                const_cast<uint32_t*>(d.b1), d.out0, d.out1, d.out2, const_cast<uint32_t*>(d.primes),
                const_cast<uint64_t*>(d.mu), d.batch, d.limbs, d.n),
            "rns_poly_ct_mul_vector_u32");
    } else {
        CheckAcl(
            RNS_CALL_CT_MUL_SCALAR(
                blocks, g_stream, const_cast<uint32_t*>(d.a0), const_cast<uint32_t*>(d.a1), const_cast<uint32_t*>(d.b0),
                const_cast<uint32_t*>(d.b1), d.out0, d.out1, d.out2, const_cast<uint32_t*>(d.primes),
                const_cast<uint64_t*>(d.mu), d.batch, d.limbs, d.n),
            "rns_poly_ct_mul_scalar_u32");
    }
    CheckAcl(aclrtSynchronizeStream(g_stream), "aclrtSynchronizeStream");
}

void LaunchDeviceMac(
    const uint32_t* x, const uint32_t* p, uint32_t* out, const uint32_t* primes, const uint64_t* mu, uint64_t terms,
    uint64_t limbs, uint64_t n)
{
    EnsureDeviceReady();
    const uint32_t blocks = cann_crypto::rns_poly_fhe::platform::VectorBlocks();
    const bool use_vec = UseVectorFastPath() && ((n % cann_crypto::rns_poly_fhe::kTileSmall) == 0ULL);
    if (use_vec) {
        CheckAcl(
            RNS_CALL_MAC_VECTOR(
                blocks, g_stream, const_cast<uint32_t*>(x), const_cast<uint32_t*>(p), out,
                const_cast<uint32_t*>(primes), const_cast<uint64_t*>(mu), terms, limbs, n),
            "rns_poly_mac_vector_u32");
    } else {
        CheckAcl(
            RNS_CALL_MAC_SCALAR(
                blocks, g_stream, const_cast<uint32_t*>(x), const_cast<uint32_t*>(p), out,
                const_cast<uint32_t*>(primes), const_cast<uint64_t*>(mu), terms, limbs, n),
            "rns_poly_mac_scalar_u32");
    }
    CheckAcl(aclrtSynchronizeStream(g_stream), "aclrtSynchronizeStream");
}

void LaunchDeviceKsIp(const AscendRnsKeySwitchIpDesc& d, bool hasAffine)
{
    EnsureDeviceReady();
    const uint32_t blocks = cann_crypto::rns_poly_fhe::platform::VectorBlocks();
    const bool use_vec = UseVectorFastPath() && ((d.n % cann_crypto::rns_poly_fhe::kTileSmall) == 0ULL);
    const uint64_t aff_flag = hasAffine ? 1ULL : 0ULL;
    auto* orig0 = const_cast<uint32_t*>(hasAffine ? d.original0 : d.x);
    auto* orig1 = const_cast<uint32_t*>(hasAffine ? d.original1 : d.x);
    auto* factors = const_cast<uint32_t*>(hasAffine ? d.factors : d.primes);
    if (use_vec) {
        CheckAcl(
            RNS_CALL_KS_IP_VECTOR(
                blocks, g_stream, const_cast<uint32_t*>(d.x), const_cast<uint32_t*>(d.key0),
                const_cast<uint32_t*>(d.key1), d.out, const_cast<uint32_t*>(d.primes), const_cast<uint64_t*>(d.mu),
                orig0, orig1, factors, d.batch, d.limbs, d.n, d.digits, d.key_limbs, d.current_limbs, d.special_offset,
                d.original_limbs, aff_flag),
            "rns_poly_ks_ip_vector_u32");
    } else {
        CheckAcl(
            RNS_CALL_KS_IP_SCALAR(
                blocks, g_stream, const_cast<uint32_t*>(d.x), const_cast<uint32_t*>(d.key0),
                const_cast<uint32_t*>(d.key1), d.out, const_cast<uint32_t*>(d.primes), const_cast<uint64_t*>(d.mu),
                orig0, orig1, factors, d.batch, d.limbs, d.n, d.digits, d.key_limbs, d.current_limbs, d.special_offset,
                d.original_limbs, aff_flag),
            "rns_poly_ks_ip_scalar_u32");
    }
    CheckAcl(aclrtSynchronizeStream(g_stream), "aclrtSynchronizeStream");
}

#endif

int RunCtAddSub(const AscendRnsCiphertextBinaryDesc* desc, int32_t op)
{
    return Guarded([&] {
        ValidateCtDesc(desc, false);
        AscendRnsBinaryDesc d0{desc->a0,    desc->b0, desc->out0,  desc->primes, desc->mu, desc->batch,
                               desc->limbs, desc->n,  desc->batch, desc->batch,  desc->n,  op};
        AscendRnsBinaryDesc d1{desc->a1,    desc->b1, desc->out1,  desc->primes, desc->mu, desc->batch,
                               desc->limbs, desc->n,  desc->batch, desc->batch,  desc->n,  op};
#ifdef CANN_CRYPTO_RNS_POLY_FHE_HOST_SIM
        RunSimBinary(d0);
        RunSimBinary(d1);
#else
        LaunchDeviceBinary(d0);
        LaunchDeviceBinary(d1);
#endif
    });
}

} // namespace

extern "C" {

int ascend_rns_poly_init(int device_id)
{
    return Guarded([&] {
        Require(device_id >= 0, "device_id must be non-negative");
#ifdef CANN_CRYPTO_RNS_POLY_FHE_HOST_SIM
        (void)device_id;
#else
        if (g_initialized) {
            Require(device_id == g_device_id, "rns_poly_fhe runtime already initialized on another device");
            CheckAcl(aclrtSetDevice(g_device_id), "aclrtSetDevice");
            return;
        }
        g_device_id = device_id;
        EnsureDeviceReady();
#endif
    });
}

int ascend_rns_poly_synchronize(void)
{
    return Guarded([&] {
#ifndef CANN_CRYPTO_RNS_POLY_FHE_HOST_SIM
        if (g_initialized) {
            CheckAcl(aclrtSynchronizeStream(g_stream), "aclrtSynchronizeStream");
        }
#endif
    });
}

int ascend_rns_poly_is_simulation(void)
{
#ifdef CANN_CRYPTO_RNS_POLY_FHE_HOST_SIM
    return 1;
#else
    return 0;
#endif
}

const char* ascend_rns_poly_last_error(void) { return g_last_error.c_str(); }

int ascend_rns_poly_alloc(void** ptr, size_t bytes)
{
    return Guarded([&] {
        Require(ptr != nullptr, "allocation output pointer is null");
        *ptr = nullptr;
        const size_t alloc_bytes = bytes == 0U ? 4U : bytes;
#ifdef CANN_CRYPTO_RNS_POLY_FHE_HOST_SIM
        void* mem = ::operator new(alloc_bytes);
        *ptr = mem;
#else
        EnsureDeviceReady();
        CheckAcl(aclrtMalloc(ptr, alloc_bytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc");
#endif
    });
}

int ascend_rns_poly_free(void* ptr)
{
    return Guarded([&] {
        if (ptr == nullptr) {
            return;
        }
#ifdef CANN_CRYPTO_RNS_POLY_FHE_HOST_SIM
        ::operator delete(ptr);
#else
        CheckAcl(aclrtFree(ptr), "aclrtFree");
#endif
    });
}

int ascend_rns_poly_copy(void* dst, const void* src, size_t bytes, int kind)
{
    return Guarded([&] {
        Require(kind >= 0 && kind <= 3, "copy kind must be in [0, 3]");
        if (bytes == 0U) {
            return;
        }
        Require(dst != nullptr && src != nullptr, "copy pointers must be non-null");
#ifdef CANN_CRYPTO_RNS_POLY_FHE_HOST_SIM
        CopyBytesSafe(dst, src, bytes);
#else
        EnsureDeviceReady();
        CheckAcl(aclrtMemcpy(dst, bytes, src, bytes, ToAclCopyKind(kind)), "aclrtMemcpy");
#endif
    });
}

int ascend_rns_poly_binary_u32(const AscendRnsBinaryDesc* desc)
{
    return Guarded([&] {
        ValidateBinaryDesc(desc);
#ifdef CANN_CRYPTO_RNS_POLY_FHE_HOST_SIM
        RunSimBinary(*desc);
#else
        LaunchDeviceBinary(*desc);
#endif
    });
}

int ascend_rns_poly_add_u32(
    const uint32_t* a, const uint32_t* b, uint32_t* out, const uint32_t* primes, const uint64_t* mu, uint64_t batch,
    uint64_t limbs, uint64_t n)
{
    AscendRnsBinaryDesc desc{a, b, out, primes, mu, batch, limbs, n, batch, batch, n, ASCEND_RNS_POLY_OP_ADD};
    return ascend_rns_poly_binary_u32(&desc);
}

int ascend_rns_poly_sub_u32(
    const uint32_t* a, const uint32_t* b, uint32_t* out, const uint32_t* primes, const uint64_t* mu, uint64_t batch,
    uint64_t limbs, uint64_t n)
{
    AscendRnsBinaryDesc desc{a, b, out, primes, mu, batch, limbs, n, batch, batch, n, ASCEND_RNS_POLY_OP_SUB};
    return ascend_rns_poly_binary_u32(&desc);
}

int ascend_rns_poly_mul_u32(
    const uint32_t* a, const uint32_t* b, uint32_t* out, const uint32_t* primes, const uint64_t* mu, uint64_t batch,
    uint64_t limbs, uint64_t n)
{
    AscendRnsBinaryDesc desc{a, b, out, primes, mu, batch, limbs, n, batch, batch, n, ASCEND_RNS_POLY_OP_MUL};
    return ascend_rns_poly_binary_u32(&desc);
}

int ascend_rns_poly_mul_scalar_u32(
    const uint32_t* a, const uint32_t* scalars, uint32_t* out, const uint32_t* primes, const uint64_t* mu,
    uint64_t batch, uint64_t limbs, uint64_t n, uint64_t scalar_batch)
{
    AscendRnsBinaryDesc desc{a,     scalars, out,   primes,       mu,   batch,
                             limbs, n,       batch, scalar_batch, 1ULL, ASCEND_RNS_POLY_OP_MUL};
    return ascend_rns_poly_binary_u32(&desc);
}

int ascend_rns_ct_add_u32(const AscendRnsCiphertextBinaryDesc* desc)
{
    return RunCtAddSub(desc, ASCEND_RNS_POLY_OP_ADD);
}

int ascend_rns_ct_sub_u32(const AscendRnsCiphertextBinaryDesc* desc)
{
    return RunCtAddSub(desc, ASCEND_RNS_POLY_OP_SUB);
}

int ascend_rns_ct_mul_no_relin_u32(const AscendRnsCiphertextBinaryDesc* desc)
{
    return Guarded([&] {
        ValidateCtDesc(desc, true);
#ifdef CANN_CRYPTO_RNS_POLY_FHE_HOST_SIM
        RunSimCtMul(*desc);
#else
        LaunchDeviceCtMul(*desc);
#endif
    });
}

int ascend_rns_poly_mac_u32(
    const uint32_t* x, const uint32_t* p, uint32_t* out, const uint32_t* primes, const uint64_t* mu, uint64_t terms,
    uint64_t limbs, uint64_t n)
{
    return Guarded([&] {
        Require(
            x != nullptr && p != nullptr && out != nullptr && primes != nullptr && mu != nullptr,
            "MAC buffer pointers must be non-null");
        const char* err = nullptr;
        cann_crypto::rns_poly_fhe::MacPlan plan{};
        std::vector<uint32_t> empty_primes;
        auto st = cann_crypto::rns_poly_fhe::PrepareMacPlan(terms, limbs, n, empty_primes, plan, &err);
        Require(st == cann_crypto::rns_poly_fhe::Status::Success, err != nullptr ? err : "invalid MAC shape");
#ifdef CANN_CRYPTO_RNS_POLY_FHE_HOST_SIM
        RunSimMac(x, p, out, primes, terms, limbs, n);
#else
        LaunchDeviceMac(x, p, out, primes, mu, terms, limbs, n);
#endif
    });
}

int ascend_rns_keyswitch_inner_product_u32(const AscendRnsKeySwitchIpDesc* desc)
{
    return Guarded([&] {
        const bool has_affine = ValidateKsIpDesc(desc);
#ifdef CANN_CRYPTO_RNS_POLY_FHE_HOST_SIM
        RunSimKsIp(*desc, has_affine);
#else
        LaunchDeviceKsIp(*desc, has_affine);
#endif
    });
}

} // extern "C"
