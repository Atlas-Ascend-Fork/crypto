# core — 运行时与平台层

简体中文 | [English](README_en.md)

[byte_ranges.h](byte_ranges.h) 提供与算法无关的校验函数。`MakeRange` 从地址和长度构造半开字节区间，检查空指针和地址溢出。`Overlaps` 检查两个非空区间是否重叠。`AllZero` 检查固定长度的 64 位字数组是否全为零。
