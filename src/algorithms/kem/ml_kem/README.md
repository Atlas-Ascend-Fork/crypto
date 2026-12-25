# ML-KEM

简体中文 | [English](README_en.md)

## 产品支持情况

| 产品 | 是否支持 |
| --- | --- |
| Ascend 950PR/Ascend 950DT | √ |
| Atlas A3 训练系列产品/Atlas A3 推理系列产品 | × |
| Atlas A2 训练系列产品/Atlas A2 推理系列产品 | × |

当前实现面向 Ascend 950、`dav-3510`。本组件只实现设备侧等长批处理，不提供单条 Host 软件实现。

## 功能说明

按 FIPS 203 对 ML-KEM-512、ML-KEM-768、ML-KEM-1024 做批量 KeyGen、Encaps 和 Decaps。同一批次内参数集相同，缓冲区按请求顺序连续存放。

公开头文件为 `include/cann_crypto/ml_kem.h`。调用方持有全部设备缓冲区，并提供 ACL stream。接口在该 stream 上启动 kernel，返回时本次计算已经完成。

| 参数集 | k | 公钥 | 私钥 | 密文 | 共享秘密 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ML-KEM-512 | 2 | 800 | 1632 | 768 | 32 |
| ML-KEM-768 | 3 | 1184 | 2400 | 1088 | 32 |
| ML-KEM-1024 | 4 | 1568 | 3168 | 1568 | 32 |

长度单位为字节。KeyGen 输入为每条 64 字节 coins，Encaps 输入为每条 32 字节 coins。

## 参数说明

| 参数 | 描述 |
| --- | --- |
| param | `CANN_CRYPTO_ML_KEM_512`、`768` 或 `1024` |
| batch | 请求条数，范围 `[1, 65536]` |
| publicKeys / secretKeys / ciphertexts / sharedSecrets | 设备侧连续缓冲区，第 i 条从 `i * 单条长度` 开始 |
| coins | KeyGen 为 `batch * 64` 字节，Encaps 为 `batch * 32` 字节 |
| workspace / workspaceBytes | 设备 workspace；长度不得小于 `CannCryptoMlKemGetWorkspaceSize` 的返回值 |
| stream | ACL stream，不能为空 |

## 约束说明

- 输入、输出缓冲区不得重叠。
- `workspace` 和 `stream` 不能为空。
- Decaps 在密文被改动时仍返回成功，共享秘密改为隐式拒绝值。
- 私钥中的 `H(ek)` 与内嵌公钥不一致时，Decaps 按 FIPS 203 第 7.3 节返回输入检查错误。
- 本组件不依赖 ML-DSA 组件，也不引用 `src/math/ntt` 或 `src/primitives/keccak` 的公开算子。

## 调用说明

接口原型、缓冲区布局和返回值见 [docs/api.md](docs/api.md)。调用示例见 [examples/ml_kem_batch_example.cpp](examples/ml_kem_batch_example.cpp)。

```c
CannCryptoMlKemGetSizes(param, &sizes);
CannCryptoMlKemGetWorkspaceSize(param, batch, &workspaceBytes);
CannCryptoMlKemKeyGen(param, publicKeys, secretKeys, coins, batch, workspace, workspaceBytes, stream);
CannCryptoMlKemEncaps(param, ciphertexts, sharedSecrets, publicKeys, coins, batch, workspace, workspaceBytes, stream);
CannCryptoMlKemDecaps(param, sharedSecrets, secretKeys, ciphertexts, batch, workspace, workspaceBytes, stream);
```

返回值沿用 `include/cann_crypto/cann_crypto.h`：成功为 `0`，参数错误、长度不足、缓冲区重叠和运行失败使用该头文件中的错误码。

## 目录结构

- `op_host/`：参数校验、workspace 计算、launch 计划和设备运行时。
- `op_kernel/`：ML-KEM 批处理 kernel，以及本组件自用的 NTT、模运算和 Keccak 辅助实现。数学和 Keccak/SHA3 辅助头文件名带 `mlkem_ascend950_batch_` 前缀，只服务本组件。
- `tests/ut/op_host/`：不需要 NPU 的 Host 单元测试。
- `tests/st/`：设备端功能测试、NIST ACVP KAT 和时延对比。
- `docs/constant_time.md`：常数时间审查记录。
- `tests/assets/`：本接口对应的 NIST ACVP 向量。
- `examples/`、`docs/`：调用示例和组件文档。

## 构建与测试

Host 测试和设备构建命令见 [docs/build.md](docs/build.md)。设备测试入口为 `test_ml_kem_device` 和 `test_ml_kem_kat`。
