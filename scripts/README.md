# 辅助脚本

简体中文 | [English](README_en.md)

仓库级 CI 脚本位于 [.gitcode/scripts](../.gitcode/scripts/)。组件专用脚本放在对应组件的 `scripts/` 目录。

规划中的脚本：

- **测试向量获取**：拉取 NIST ACVP、Wycheproof、GM/T 标准向量并校验哈希，向量文件不入库。
- **分层依赖检查**：确认 `algorithms/`、`primitives/` 没有绕过 `math/` 自行实现数学运算。
- **构建产物依赖检查**：确认核心库未链入适配层的第三方依赖。
