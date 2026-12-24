/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_RNS_POLY_FHE_COMMON_U32_H
#define CANN_CRYPTO_RNS_POLY_FHE_COMMON_U32_H

#include "kernel_operator.h"

namespace cann_crypto_rns_u32 {

__aicore__ inline void writeback_gm_cache(GM_ADDR address)
{
#if defined(__DAV_C310__)
    dcci((__gm__ uint64_t*)address, cache_line_t::ENTIRE_DATA_CACHE, dcci_dst_t::CACHELINE_OUT);
#else
    (void)address;
#endif
}

__aicore__ inline uint64_t block_begin(uint64_t total)
{
    uint64_t block_count = AscendC::GetBlockNum();
    if (block_count == 0ULL) {
        return 0ULL;
    }
    uint64_t block_index = AscendC::GetBlockIdx();
    uint64_t chunk = (total + block_count - 1ULL) / block_count;
    uint64_t begin = block_index * chunk;
    return begin < total ? begin : total;
}

__aicore__ inline uint64_t block_end(uint64_t total)
{
    uint64_t block_count = AscendC::GetBlockNum();
    if (block_count == 0ULL) {
        return 0ULL;
    }
    uint64_t block_index = AscendC::GetBlockIdx();
    uint64_t chunk = (total + block_count - 1ULL) / block_count;
    uint64_t end = (block_index + 1ULL) * chunk;
    return end < total ? end : total;
}

// Scalar GM writes own complete 64-byte cache lines (16 uint32 elements) to avoid false sharing.
__aicore__ inline uint64_t aligned_begin(uint64_t total) { return block_begin((total + 15ULL) / 16ULL) * 16ULL; }

__aicore__ inline uint64_t aligned_end(uint64_t total)
{
    uint64_t end = block_end((total + 15ULL) / 16ULL) * 16ULL;
    return end < total ? end : total;
}

__aicore__ inline uint32_t add_mod_u32(uint32_t a, uint32_t b, uint32_t q)
{
    uint32_t sum = a + b;
    if (sum >= q || sum < a) {
        sum -= q;
    }
    return sum;
}

__aicore__ inline uint32_t sub_mod_u32(uint32_t a, uint32_t b, uint32_t q) { return a >= b ? (a - b) : (a + (q - b)); }

__aicore__ inline uint64_t mul_hi_u64(uint64_t a, uint64_t b)
{
    uint64_t a_lo = static_cast<uint32_t>(a);
    uint64_t a_hi = a >> 32U;
    uint64_t b_lo = static_cast<uint32_t>(b);
    uint64_t b_hi = b >> 32U;
    uint64_t p00 = a_lo * b_lo;
    uint64_t p01 = a_lo * b_hi;
    uint64_t p10 = a_hi * b_lo;
    uint64_t p11 = a_hi * b_hi;
    uint64_t mid = (p00 >> 32U) + static_cast<uint32_t>(p01) + static_cast<uint32_t>(p10);
    return p11 + (p01 >> 32U) + (p10 >> 32U) + (mid >> 32U);
}

__aicore__ inline uint32_t reduce_u64_barrett(uint64_t value, uint32_t q, uint64_t mu)
{
    if (q == 0U || q == 1U) {
        return 0U;
    }
    if (mu == 0ULL) {
        return static_cast<uint32_t>(value % q);
    }
    uint64_t quotient = mul_hi_u64(value, mu);
    uint64_t rem = value - quotient * static_cast<uint64_t>(q);
    if (rem >= q) {
        rem -= q;
    }
    if (rem >= q) {
        rem -= q;
    }
    return static_cast<uint32_t>(rem);
}

__aicore__ inline uint32_t mul_mod_u32(uint32_t a, uint32_t b, uint32_t q, uint64_t mu)
{
    uint64_t prod = static_cast<uint64_t>(a) * static_cast<uint64_t>(b);
    return reduce_u64_barrett(prod, q, mu);
}

__aicore__ inline uint32_t shoup_from_const_u32(uint32_t coeff, uint32_t q)
{
    if (q == 0U) {
        return 0U;
    }
    return static_cast<uint32_t>((static_cast<uint64_t>(coeff) << 32U) / q);
}

__aicore__ inline uint32_t lazy_chunk_limit_u32(uint32_t q)
{
    uint32_t limit = 4U;
    if (q <= 0x10000000U) {
        limit = 256U;
    } else if (q <= 0x20000000U) {
        limit = 64U;
    } else if (q <= 0x40000000U) {
        limit = 16U;
    }
    return limit;
}

__aicore__ inline bool all_small_mac_primes(GM_ADDR primes, uint64_t limbs)
{
    AscendC::GlobalTensor<uint32_t> q;
    q.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(primes));
    for (uint64_t i = 0ULL; i < limbs; ++i) {
        uint32_t mod = q.GetValue(i);
        if (mod <= 1U || mod > 0x20000000U) {
            return false;
        }
    }
    return true;
}

} // namespace cann_crypto_rns_u32

#endif // CANN_CRYPTO_RNS_POLY_FHE_COMMON_U32_H
