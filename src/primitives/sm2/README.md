# SM2 共用原语与私钥批处理核心

内部复用 ABI v3 操作专用布局、验签状态映射、随机源、Host 调度、批处理骨架、签名/KDF/加解密及 ZA/SM3。BatchRequest 仅为经过校验的内部调用快照，不是另一个公共 API。公共记录直接解码，不物化旧 224 字节 GM 输入。

三个 ASC kernel 共用 private_core.h；设备消息签名和公开验签复用 sm2_message_hash.h。数学运算来自 math/uint256、math/ec256，设备哈希来自既有 SM3 原语。私钥引擎是内部 OBJECT 目标，不单独安装。

[公共接口及验证状态](../../algorithms/signature/sm2/README.md)：0.3.2 security-v2 的 Host Release、ASan/UBSan、独立标量模型及 910B3 / CANN 9.0.0 原生回归均通过；详细数量和边界见组件验证文档，旧版性能数据不继承。
