# common —— 跨算法的公共用例

简体中文 | [English](README_en.md)

不属于任何单个算子的测试放在此处：

- **KAT**：NIST ACVP、Wycheproof 与 GM/T 标准向量比对
- **差分测试**：使用各组件 `tests/assets/` 下的独立参考实现
- **ABI 兼容**：公共头文件的结构体大小、字段偏移与导出符号
- **负面用例**：错误 tag、非法长度、count 为 0、offsets 非单调、缓冲区重叠

均不依赖昇腾设备，纳入门禁执行范围。
