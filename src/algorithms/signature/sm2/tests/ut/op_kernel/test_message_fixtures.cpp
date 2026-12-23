/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "../../assets/fixture_helpers.h"
#include <iostream>
int main()
{
    namespace s = cann_crypto::sm2;
    try {
        const auto fixtures = npu_test::LoadFixtures();
        size_t valid = 0;
        for (const auto& f : fixtures) {
            const auto key = s::DecodePublicKey(f.key);
            s::Digest za{}, digest{};
            if (s::ComputeZA(key, f.id.data(), f.id.size(), za) != s::MessageStatus::Success || za != f.za ||
                s::ComputeMessageDigest(key, f.id.data(), f.id.size(), f.message.data(), f.message.size(), digest) !=
                    s::MessageStatus::Success ||
                digest != f.digest ||
                s::VerifyMessage(f.message.data(), f.message.size(), f.id.data(), f.id.size(), f.key, f.signature) !=
                    (f.valid ? s::VerifyStatus::Verified : s::VerifyStatus::InvalidSignature))
                throw std::runtime_error("OpenSSL fixture mismatch");
            valid += f.valid;
        }
        std::cout << "OPENSSL_FIXTURES PASS records=" << fixtures.size() << " valid=" << valid
                  << " invalid=" << (fixtures.size() - valid) << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
