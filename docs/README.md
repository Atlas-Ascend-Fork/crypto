# 文档索引

简体中文 | [English](README_en.md)

- 与代码强关联的说明（算法接口、样例）直接放在对应代码目录下。

## 组件文档

| 组件 | 使用与接口说明 | 测试与样例 |
| --- | --- | --- |
| AES | [组件介绍](../src/primitives/aes/README.md)、[CTR](../src/primitives/aes/docs/ctr/README.md)、[GCM](../src/primitives/aes/docs/gcm/README.md) | [原生样例](../src/primitives/aes/examples/README.md)、[PyTorch 样例](../torch_extension/examples/README.md) |
| AICE | [组件介绍](../src/algorithms/cipher/aice/README.md) | [测试](../src/algorithms/cipher/aice/tests/README.md) |
| Gf2Poly | [组件介绍](../src/math/gf2_poly/README.md) | [测试](../src/math/gf2_poly/tests/) |
| Keccak | [组件介绍](../src/primitives/keccak/README.md)、[编译与运行](../src/primitives/keccak/docs/build.md)、[Kernel 直调接口](../src/primitives/keccak/docs/kernelLaunch.md) | [测试](../src/primitives/keccak/tests/README.md) |
| NTT | [组件介绍](../src/math/ntt/README.md) | [测试](../src/math/ntt/tests/README.md) |
| SHAKE | [组件介绍](../src/algorithms/hash/shake/README.md)、[编译与运行](../src/algorithms/hash/shake/docs/build.md)、[Kernel 直调接口](../src/algorithms/hash/shake/docs/kernelLaunch.md) | [测试](../src/algorithms/hash/shake/tests/README.md) |
| SM2 | [组件介绍](../src/algorithms/signature/sm2/README.md) | [安装后 C 样例](../src/algorithms/signature/sm2/examples/README.md) |
| SM3 | [组件介绍](../src/algorithms/hash/sm3/README.md) | [安装后 C 样例](../src/algorithms/hash/sm3/examples/hash.c)、[纯 C 参考实现](../src/algorithms/hash/sm3/tests/assets/reference/sm3_ref.c) |
| SM4 | [组件介绍](../src/primitives/sm4/README.md) | [测试](../src/primitives/sm4/tests/) |

## 仓库目录说明

- 接口与分层：[公共 C 头文件](../include/cann_crypto/)、[组件组织约定](component_layout.md)、[数学引擎](../src/math/)、[密码原语](../src/primitives/)、[算法服务](../src/algorithms/)。
- 开发与验证：[测试](../tests/README.md)、[基准测试](../benchmarks/README.md)、[辅助脚本](../scripts/README.md)。
