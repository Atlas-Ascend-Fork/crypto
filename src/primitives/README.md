# primitives — 密码原语层

简体中文 | [English](README_en.md)

[AES](aes/README.md)、[SM4](sm4/README.md) 和 [Keccak-f](keccak/README.md) 提供原生 C 接口。[SM2](sm2/README.md) 和 [SM3](sm3/README.md) 提供上层服务所需的内部实现。

原语共用的数学运算放在 [math](../math/README.md) 中。算法族之间不得通过本目录互相依赖。
