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

#include "kernel_operator.h"

namespace {

// C310 does not make a kernel's scalar GM writes visible to later commands on
// its own; without this writeback the Ascend950 bring-up observed large-scale
// invisible writes, and scalar plus Cube NTT passed exactly once it was added.
// The form is the one validated there, recorded in
// docs/measurements/ascend950-20260928/cann9-compatibility.patch. Compiled out
// on every other core, so no other target's generated or compiled code changes.
__aicore__ inline void writeback_gm_cache(GM_ADDR address)
{
#if defined(__DAV_C310__)
    auto* gm_ptr = reinterpret_cast<__gm__ uint64_t*>(address);
    dcci(gm_ptr, cache_line_t::ENTIRE_DATA_CACHE, dcci_dst_t::CACHELINE_OUT);
#else
    (void)address;
#endif
}

__aicore__ inline uint64_t block_chunk(uint64_t total, uint64_t blocks)
{
    return blocks == 0ULL ? 0ULL : ((total + blocks - 1ULL) / blocks);
}

__aicore__ inline uint64_t block_begin(uint64_t total)
{
    uint64_t tf_block_count = AscendC::GetBlockNum();
    uint64_t begin = AscendC::GetBlockIdx() * block_chunk(total, tf_block_count);
    return begin < total ? begin : total;
}

__aicore__ inline uint64_t block_end(uint64_t total)
{
    uint64_t tf_block_count = AscendC::GetBlockNum();
    uint64_t end = (AscendC::GetBlockIdx() + 1ULL) * block_chunk(total, tf_block_count);
    return end < total ? end : total;
}

__aicore__ inline uint32_t mul_shoup_scalar(uint32_t a, uint32_t w, uint32_t w_shoup, uint32_t q)
{
    uint32_t quotient = static_cast<uint32_t>((static_cast<uint64_t>(a) * w_shoup) >> 32);
    uint32_t r = a * w - quotient * q;
    if (r >= q) {
        r -= q;
    }
    return r;
}

__aicore__ inline uint32_t add_mod_scalar(uint32_t a, uint32_t b, uint32_t q)
{
    uint32_t s = a + b;
    return (s >= q || s < a) ? (s - q) : s;
}

__aicore__ inline uint64_t pack_barrett_mu_u32(uint32_t mu0, uint32_t mu1)
{
    return (static_cast<uint64_t>(mu1) << 32) | mu0;
}

__aicore__ inline uint64_t mul_hi_u64_from_u32_partials(uint64_t a, uint64_t b)
{
    uint32_t a0 = static_cast<uint32_t>(a);
    uint32_t a1 = static_cast<uint32_t>(a >> 32);
    uint32_t b0 = static_cast<uint32_t>(b);
    uint32_t b1 = static_cast<uint32_t>(b >> 32);

    uint64_t p00 = static_cast<uint64_t>(a0) * static_cast<uint64_t>(b0);
    uint64_t p01 = static_cast<uint64_t>(a0) * static_cast<uint64_t>(b1);
    uint64_t p10 = static_cast<uint64_t>(a1) * static_cast<uint64_t>(b0);
    uint64_t p11 = static_cast<uint64_t>(a1) * static_cast<uint64_t>(b1);
    uint64_t mid = (p00 >> 32) + static_cast<uint32_t>(p01) + static_cast<uint32_t>(p10);
    return p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
}

__aicore__ inline uint32_t reduce_u32_fast(uint64_t value, uint32_t q, uint64_t mu)
{
    uint64_t quotient = mul_hi_u64_from_u32_partials(value, mu);
    uint64_t r = value - static_cast<uint64_t>(static_cast<uint32_t>(quotient)) * q;
    if (r >= q) {
        r -= q;
    }
    if (r >= q) {
        r -= q;
    }
    return static_cast<uint32_t>(r);
}

__aicore__ inline uint32_t mul_mod_u32_fast(uint32_t a, uint32_t b, uint32_t q, uint64_t mu)
{
    if (q == 0U) {
        return 0U;
    }
    uint64_t prod = static_cast<uint64_t>(a) * static_cast<uint64_t>(b);
    if (mu == 0U) {
        return static_cast<uint32_t>(prod % q);
    }
    return reduce_u32_fast(prod, q, mu);
}

__aicore__ inline void butt_intt_scalar(uint32_t& x, uint32_t& y, uint32_t w, uint32_t w_shoup, uint32_t p)
{
    uint32_t two_p = p << 1;
    uint32_t t = (x >= y) ? (x - y) : (x + (two_p - y));
    uint32_t new_x = x + y;
    if (new_x < x || new_x >= two_p) {
        new_x -= two_p;
    }
    x = new_x >> 1;
    if ((t & 1) != 0) {
        x += (p >> 1) + (new_x & 1);
    }
    y = mul_shoup_scalar(t, w, w_shoup, p);
    if (y >= p) {
        y -= p;
    }
}

__aicore__ inline void butt_ntt_scalar(uint32_t& a, uint32_t& b, uint32_t w, uint32_t w_shoup, uint32_t p)
{
    uint32_t two_p = p << 1;
    uint32_t u = mul_shoup_scalar(b, w, w_shoup, p);
    if (a >= two_p) {
        a -= two_p;
    }
    b = (a >= u) ? (a - u) : (a + (two_p - u));
    uint32_t sum = a + u;
    a = (sum < a || sum >= two_p) ? (sum - two_p) : sum;
}

} // namespace
