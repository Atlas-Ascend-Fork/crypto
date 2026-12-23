# SM2 统一服务（ABI v3）

简体中文 | [English](README_en.md)

0.3.2 security-v2 的 2026-12-03 历史结果包括 macOS Host 20/20、ASan/UBSan 20/20、独立标量模型 9/9，以及 Ascend 910B3 / CANN 9.0.0 原生组件回归 26/26（含 10 项设备测试）、搬迁安装后的纯 C 消费者 2/2 和 Q16/Q32 各 1/1。原 SM3 公开批处理组件 4/4、安装验证 1/1。这些结果仅对应[验证说明](docs/validation.md)列出的源码树，不代表后续改动已验证，也不包含性能测试。

一个公共头 `cann_crypto/sm2.h`、一个动态库 `libcann_crypto_sm2`、一个安装目标 `CannCrypto::sm2`；包版本 0.3.2，SONAME 3。五个入口保持同一参数顺序和公共结果，使用操作专用紧凑记录：

| 函数 | 输入记录 / 字节数 | 数据位置 | 分工 |
|---|---|---|---|
| CannCryptoSm2VerifyDevice | VerifyInput / 160 | Device | 完整 NPU DIGEST/MESSAGE 验签 |
| CannCryptoSm2VerifyCpuAssisted | 同一个 VerifyInput / 160 | Host | CPU ZA/SM3 → NPU 完整公钥校验/点乘 → CPU 批量逆/判定 |
| CannCryptoSm2SignBatchDevice | SignInput / 64 | Device | 批量 DIGEST/MESSAGE 签名，Host 系统随机源供 nonce |
| CannCryptoSm2EncryptBatchDevice | EncryptInput / 96 | Device | 批量加密 |
| CannCryptoSm2DecryptBatchDevice | DecryptInput / 64 | Device | 批量解密，认证通过后才写明文 |

Blob、Output、Results 三种描述符自身始终在 Host，其 data 所在位置按接口固定。签名/验签显式传 mode；加解密没有 mode，验签没有载荷输出参数。没有初始化/销毁、工作区/密钥句柄、后端旗标或旧 ABI 兼容别名。所有调用同步，调用者拥有 ACL、流和输入输出。字节整数大端、ID 显式、内部 limb 和向量布局不公开。

[接口与 v2 迁移](docs/api.md) · [CPU 辅助边界](docs/dual-api.md) · [构建与复现](docs/build.md) · [安装后 C 示例](examples/README.md)

[`op_host/sm2_api.cpp`](op_host/sm2_api.cpp) 共用容量/对齐/重叠检查，再生成库内的 BatchRequest 快照。这个内部对象不是公共兼容接口，也不把新记录扩成 224 字节 GM 缓冲。`primitives/sm2` 统一 ABI 偏移、状态、私钥调度、签名/KDF/加解密及设备 ZA；整数/曲线层和 SM3 内部核心继续复用。公开验签保持向量路径，秘密标量保持固定循环 Montgomery/点运算；本轮没有改写数学层。

组件入口仍在 signature/sm2，cipher/sm2 仅转接同一组件。原生密钥生成、密钥交换和 Cube+RNS 不在范围。

在本组件目录运行 `python3 scripts/generate_sm2_g8_table.py` 可校验 G4 和 G8 共用的固定基点表。加上 `--write` 可重新生成 `op_host/g8_data/` 下的表文件。
