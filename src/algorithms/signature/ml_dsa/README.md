# ML-DSA

简体中文 | [English](README_en.md)

## 产品支持情况

| 产品 | 是否支持 |
| --- | --- |
| Ascend 950PR/Ascend 950DT | √ |
| Atlas A3 训练系列产品/Atlas A3 推理系列产品 | × |
| Atlas A2 训练系列产品/Atlas A2 推理系列产品 | × |

当前实现面向 Ascend 950、`dav-3510`。本组件只实现设备侧等长批处理，不提供单条 Host 软件实现。

## 功能说明

按 FIPS 204 对 ML-DSA-44、ML-DSA-65、ML-DSA-87 做批量 KeyGen、Sign 和 Verify。同一批次内参数集相同，消息长度和 context 长度也必须相同。

公开头文件为 `include/cann_crypto/ml_dsa.h`。调用方持有全部设备缓冲区，并提供 ACL stream。接口在该 stream 上启动 kernel，返回时本次计算已经完成。

| 参数集 | (k, l) | 公钥 | 私钥 | 签名 |
| --- | --- | ---: | ---: | ---: |
| ML-DSA-44 | (4, 4) | 1312 | 2560 | 2420 |
| ML-DSA-65 | (6, 5) | 1952 | 4032 | 3309 |
| ML-DSA-87 | (8, 7) | 2592 | 4896 | 4627 |

长度单位为字节。KeyGen 输入为每条 32 字节 seed。Sign 输入为每条 32 字节 randomness。Verify 为每条请求写一个 `int32` 状态字，`0` 表示接受。

## 参数说明

| 参数 | 描述 |
| --- | --- |
| param | `CANN_CRYPTO_ML_DSA_44`、`65` 或 `87` |
| batch | 请求条数，范围 `[1, 16384]` |
| messages / messageBytes | 设备侧消息缓冲区；同一批次的 `messageBytes` 相同 |
| contexts / contextBytes | 设备侧 context 缓冲区；同一批次的 `contextBytes` 相同。context 为空时，指针可以为空且长度为 0 |
| publicKeys / secretKeys / signatures | 设备侧连续缓冲区，第 i 条从 `i * 单条长度` 开始 |
| seeds / randomness | KeyGen 为 `batch * 32` 字节 seed，Sign 为 `batch * 32` 字节 randomness |
| verifyStatus | Verify 输出，每条一个 `int32` |
| workspace / workspaceBytes | 设备 workspace；长度不得小于 `CannCryptoMlDsaGetWorkspaceSize` 的返回值 |
| stream | ACL stream，不能为空 |

## 约束说明

- 输入、输出缓冲区不得重叠。
- `workspace` 和 `stream` 不能为空。
- 同一批次的消息长度和 context 长度必须一致。
- 本组件不依赖 ML-KEM 组件，也不引用 `src/math/ntt` 或 `src/primitives/keccak` 的公开算子。

## 调用说明

接口原型、缓冲区布局和返回值见 [docs/api.md](docs/api.md)。调用示例见 [examples/ml_dsa_batch_example.cpp](examples/ml_dsa_batch_example.cpp)。

```c
CannCryptoMlDsaGetSizes(param, &sizes);
CannCryptoMlDsaGetWorkspaceSize(param, batch, messageBytes, contextBytes, &workspaceBytes);
CannCryptoMlDsaKeyGen(param, publicKeys, secretKeys, seeds, batch, workspace, workspaceBytes, stream);
CannCryptoMlDsaSign(param, signatures, messages, messageBytes, contexts, contextBytes,
                    secretKeys, randomness, batch, workspace, workspaceBytes, stream);
CannCryptoMlDsaVerify(param, verifyStatus, messages, messageBytes, contexts, contextBytes,
                      publicKeys, signatures, batch, workspace, workspaceBytes, stream);
```

返回值沿用 `include/cann_crypto/cann_crypto.h`。Verify 的逐条接受或拒绝写在 `verifyStatus` 中，不通过返回值区分。

## 目录结构

- `op_host/`：参数校验、workspace 计算、launch 计划和设备运行时。
- `op_kernel/`：ML-DSA 批处理 kernel，以及本组件自用的 NTT、模运算和 Keccak 辅助实现。数学和 Keccak/SHA3 辅助头文件名带 `mldsa_ascend950_batch_` 前缀，只服务本组件。
- `tests/ut/op_host/`：不需要 NPU 的 Host 单元测试。
- `tests/st/`：设备端功能测试、NIST ACVP KAT 和时延对比。
- `docs/constant_time.md`：常数时间审查记录。
- `tests/assets/`：本接口对应的 NIST ACVP 向量。
- `examples/`、`docs/`：调用示例和组件文档。

## 构建与测试

Host 测试和设备构建命令见 [docs/build.md](docs/build.md)。设备测试入口为 `test_ml_dsa_device` 和 `test_ml_dsa_kat`。
