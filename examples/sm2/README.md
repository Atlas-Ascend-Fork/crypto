# ABI v3 单一 SM2 C 示例

只包含安装的 cann_crypto/sm2.h，只链接 CannCrypto::sm2（包 0.3）。五种操作使用各自紧凑记录，共用 Blob/Output/Results。DeviceCall 是应用自有搬运函数，不安装、不导出。

2026-11-23 本地已编译纯 C 示例并通过五个空调用；搬迁安装前缀后独立消费也通过。本版 --npu 分支也已在 Ascend 910B3 / CANN 9.0.0 上编译并通过安装后互操作检查。启用 SM2_EXAMPLE_NPU 后，示例演示 MESSAGE 签名、两种验签、加密和解密，应用自行管理 ACL 与所有传输。

固定 d=1、P=G 仅为公开演示数据，不能用于实际业务。无参数运行只检查空批契约。构建命令见 [组件文档](../../src/algorithms/signature/sm2/docs/build.md)。
