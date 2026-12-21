# math — 数学引擎层

简体中文 | [English](README_en.md)

被所有算法族共享的数学实现。

现有组件：[NTT](ntt/README.md)、[uint256](uint256/README.md)、[ec256](ec256/README.md)、[Gf2Poly](gf2_poly/README.md)。[32 位向量位运算](bitops/u32/README.md)以内部头文件提供。

设计范围（部分尚未实现）：

- 大数与模运算（Montgomery、Barrett）
- NTT / INTT / RNS
- GF(2^k)
- 位平面（bit-plane）转置
- 面向 Cube 单元的限位整数卷积

约束：

- 本目录有单一 owner。
- 不依赖任何具体算法的类型。
- `primitives/` 与 `algorithms/` 不得自行实现本目录已覆盖的运算。
