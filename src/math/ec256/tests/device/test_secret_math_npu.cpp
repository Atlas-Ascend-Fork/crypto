/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#define CANN_CRYPTO_DEVICE_MODEL 1
#include "sm2_secret_point.h"
#include <acl/acl.h>
#include <openssl/bn.h>
#include <openssl/ec.h>
#include <openssl/obj_mac.h>
#include <array>
#include <vector>
#include <random>
#include <iostream>
#include <stdexcept>
namespace q = cann_crypto::math::sm2_secret;
extern "C" int RandomMathLaunch(void*, void*, uint32_t, void*);
void Check(bool condition, const char* text)
{
    if (!condition)
        throw std::runtime_error(text);
}
BIGNUM* Bn(const uint32_t* x, unsigned words = 8)
{
    std::vector<uint8_t> bytes(words * 4);
    for (unsigned j = 0; j < words * 4; ++j)
        bytes[j] = x[(words * 4 - 1 - j) / 4] >> (8 * ((words * 4 - 1 - j) % 4));
    return BN_bin2bn(bytes.data(), bytes.size(), nullptr);
}
void Match(const uint32_t* words, const BIGNUM* expected, unsigned row, unsigned field, unsigned count = 8)
{
    BIGNUM* actual = Bn(words, count);
    if (BN_cmp(actual, expected)) {
        char* a = BN_bn2hex(actual);
        char* b = BN_bn2hex(expected);
        std::cerr << "row " << row << " field " << field << " actual=" << a << " expected=" << b << '\n';
        OPENSSL_free(a);
        OPENSSL_free(b);
        BN_free(actual);
        throw std::runtime_error("device differential mismatch");
    }
    BN_free(actual);
}
namespace {
using MathRecord = std::array<uint32_t, 24>;
using MathResult = std::array<uint32_t, 80>;

void PrepareRecords(std::vector<MathRecord>& records)
{
    std::mt19937_64 generator(0x534d325345435245ULL);
    for (unsigned row = 0; row < records.size(); ++row) {
        auto& record = records[row];
        const auto m = row < 256 ? q::Prime() : q::Order();
        for (unsigned j = 0; j < 16; ++j)
            record[j] = generator();
        record[16] = m.order;
        record[17] = row % 256 < 32;
        record[18] = row < 24;
        if (row % 256 == 0)
            for (unsigned j = 0; j < 16; ++j)
                record[j] = 0;
        if (row % 256 == 1) {
            const auto value = q::Value(m);
            for (unsigned j = 0; j < 8; ++j)
                record[j] = record[j + 8] = value[j];
            --record[0];
            --record[8];
        }
        if (row % 256 == 2)
            for (unsigned j = 0; j < 16; ++j)
                record[j] = ~0U;
        if (row == 3) {
            auto value = q::Value(q::Order());
            for (unsigned j = 0; j < 8; ++j)
                record[j] = value[j];
        }
        if (row == 4) {
            for (unsigned j = 0; j < 8; ++j)
                record[j] = 0;
            record[0] = 1;
        }
    }
}

void CompareArithmetic(const MathRecord& r, const MathResult& output, unsigned row, BIGNUM* expected, BN_CTX* ctx)
{
    Check(output[57] == 0, "device volatile-word cleanup");
    const auto modulus = q::Value(q::Modulus{r[16]});
    BIGNUM* m = Bn(modulus.limbs);
    BIGNUM* a = Bn(r.data());
    BIGNUM* b = Bn(r.data() + 8);
    BN_mul(expected, a, b, ctx);
    Match(output.data() + 64, expected, row, 8, 16);
    BN_nnmod(a, a, m, ctx);
    BN_nnmod(b, b, m, ctx);
    Match(output.data(), a, row, 0);
    BN_mod_mul(expected, a, b, m, ctx);
    Match(output.data() + 8, expected, row, 1);
    BN_mod_add(expected, a, b, m, ctx);
    Match(output.data() + 16, expected, row, 2);
    BN_mod_sub(expected, a, b, m, ctx);
    Match(output.data() + 24, expected, row, 3);
    if (r[17] && !BN_is_zero(a)) {
        Check(BN_mod_inverse(expected, a, m, ctx) != nullptr, "inverse");
        Match(output.data() + 32, expected, row, 4);
    }

    BN_free(a);
    BN_free(b);
    BN_free(m);
}

void CompareResults(const std::vector<MathRecord>& records, const std::vector<MathResult>& results)
{
    BN_CTX* ctx = BN_CTX_new();
    BIGNUM* expected = BN_new();
    EC_GROUP* group = EC_GROUP_new_by_curve_name(NID_sm2);
    EC_POINT* point = EC_POINT_new(group);
    BIGNUM* x = BN_new();
    BIGNUM* y = BN_new();
    for (unsigned row = 0; row < records.size(); ++row) {
        CompareArithmetic(records[row], results[row], row, expected, ctx);
    }
    std::cout << "NPU_ARITHMETIC 512 BN cases PASS\n";
    for (unsigned row = 0; row < 24; ++row) {
        const auto& r = records[row];
        const auto& output = results[row];
        Check(output[57] == 0, "device volatile-word cleanup");
        BIGNUM* scalar = Bn(r.data());
        Check(EC_POINT_mul(group, point, scalar, nullptr, nullptr, ctx) == 1, "point");
        const bool infinity = EC_POINT_is_at_infinity(group, point);
        Check(output[56] == uint32_t(infinity), "infinity differential");
        if (!infinity) {
            Check(EC_POINT_get_affine_coordinates(group, point, x, y, ctx) == 1, "affine");
            Match(output.data() + 40, x, row, 5);
            Match(output.data() + 48, y, row, 6);
        }
        BN_free(scalar);
    }
    std::cout << "NPU_SECRET_MATH 512 BN cases, 62 inverses, 24 EC scalars PASS\n";
    BN_free(expected);
    BN_free(x);
    BN_free(y);
    EC_POINT_free(point);
    EC_GROUP_free(group);
    BN_CTX_free(ctx);
}
} // namespace

int main()
{
    try {
        constexpr unsigned count = 512;
        std::vector<MathRecord> records(count);
        std::vector<MathResult> results(count);
        PrepareRecords(records);
        Check(aclInit(nullptr) == 0, "init");
        Check(aclrtSetDevice(0) == 0, "device");
        aclrtStream stream;
        Check(aclrtCreateStream(&stream) == 0, "stream");
        void* in;
        void* out;
        Check(aclrtMalloc(&in, records.size() * sizeof(records[0]), ACL_MEM_MALLOC_NORMAL_ONLY) == 0, "malloc in");
        Check(aclrtMalloc(&out, results.size() * sizeof(results[0]), ACL_MEM_MALLOC_NORMAL_ONLY) == 0, "malloc out");
        Check(
            aclrtMemcpy(
                in, records.size() * sizeof(records[0]), records.data(), records.size() * sizeof(records[0]),
                ACL_MEMCPY_HOST_TO_DEVICE) == 0,
            "h2d");
        Check(RandomMathLaunch(in, out, count, stream) == 0, "kernel");
        Check(
            aclrtMemcpy(
                results.data(), results.size() * sizeof(results[0]), out, results.size() * sizeof(results[0]),
                ACL_MEMCPY_DEVICE_TO_HOST) == 0,
            "d2h");
        CompareResults(records, results);
        aclrtFree(in);
        aclrtFree(out);
        aclrtDestroyStream(stream);
        aclrtResetDevice(0);
        aclFinalize();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
