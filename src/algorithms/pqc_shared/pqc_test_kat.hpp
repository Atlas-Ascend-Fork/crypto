/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CRYPTO_PQC_TEST_KAT_HPP
#define CANN_CRYPTO_PQC_TEST_KAT_HPP

#include <cstdint>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

/* ACVP 文本向量：CASE 行给出操作、参数集与用例号，随后是 KEY HEX 字段，END 结束一条。 */
struct PqcTestKatCase {
    std::string op;
    int param = 0;
    int tcId = 0;
    std::map<std::string, std::string> fields;
};

inline int PqcTestHexValue(char c)
{
    if (c >= '0' && c <= '9') {
        return c - '0';
    }
    if (c >= 'A' && c <= 'F') {
        return c - 'A' + 10;
    }
    if (c >= 'a' && c <= 'f') {
        return c - 'a' + 10;
    }
    return -1;
}

inline bool PqcTestParseHex(const std::string& hex, std::vector<uint8_t>& out)
{
    if (hex.size() % 2 != 0) {
        return false;
    }
    out.resize(hex.size() / 2);
    for (size_t i = 0; i < out.size(); ++i) {
        const int hi = PqcTestHexValue(hex[2 * i]);
        const int lo = PqcTestHexValue(hex[2 * i + 1]);
        if (hi < 0 || lo < 0) {
            return false;
        }
        out[i] = static_cast<uint8_t>((hi << 4) | lo);
    }
    return true;
}

/* allowBareKeys：ML-DSA 向量允许无空格的空字段行；ML-KEM 向量要求 KEY 后跟值。 */
inline bool PqcTestKatTakeField(PqcTestKatCase& cur, const std::string& line, bool allowBareKeys)
{
    const auto sp = line.find(' ');
    if (sp != std::string::npos) {
        cur.fields[line.substr(0, sp)] = line.substr(sp + 1);
        return true;
    }
    if (allowBareKeys) {
        cur.fields[line] = "";
        return true;
    }
    return false;
}

inline bool PqcTestKatBeginCase(PqcTestKatCase& cur, const std::string& line)
{
    cur = PqcTestKatCase{};
    std::istringstream fields(line);
    std::string tag;
    std::string op;
    if (!(fields >> tag >> op >> cur.param >> cur.tcId) || tag != "CASE" || op.size() > 31) {
        return false;
    }
    cur.op = op;
    return true;
}

inline std::vector<PqcTestKatCase> PqcTestLoadKatCases(const char* path, bool allowBareKeys)
{
    std::ifstream in(path);
    std::vector<PqcTestKatCase> cases;
    PqcTestKatCase cur;
    bool open = false;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') {
            continue;
        }
        if (line.rfind("CASE ", 0) == 0) {
            open = PqcTestKatBeginCase(cur, line);
            continue;
        }
        if (line == "END") {
            if (open) {
                cases.push_back(cur);
            }
            open = false;
            continue;
        }
        if (open) {
            (void)PqcTestKatTakeField(cur, line, allowBareKeys);
        }
    }
    return cases;
}

#endif /* CANN_CRYPTO_PQC_TEST_KAT_HPP */
