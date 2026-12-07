<div align="center">

# crypto

简体中文 | [English](README_en.md)

[![license](https://img.shields.io/badge/license-CANN_Open_2.0-blue.svg)](LICENSE)
[![contributing](https://img.shields.io/badge/贡献指南-teal)](CONTRIBUTING.md)
[![SIG](https://img.shields.io/badge/SIG-crypto-yellow)](https://gitcode.com/cann/community/blob/master/CANN/sigs/crypto/README.md)

</div>

---

## 🔥 Latest News

- [2026/11/02] 合入 `AICE` 流密码算子，支持 256 位密钥、96 位 IV、批量并行及原地加解密。
- [2026/09/15] 合入 `NTT` 实现，覆盖通用 RNS 及 ML-KEM、ML-DSA 的数论变换路径。
- [2026/09/15] 合入 `Keccak-f[1600]`，支持批量 1600 位状态的 24 轮置换。
- [2026/09/15] 合入 `SHAKE128/256`，支持对批量等长消息生成指定长度的输出。
- [2026/09/11] 合入 `AES-CTR` 和 `AES-GCM` 加密实现。
- [2026/07/27] crypto 仓库初始化。

## 🚀概述

crypto 是 [CANN](https://hiascend.com/software/cann)（Compute Architecture for Neural Networks）中面向密码计算的算子与算法库，为昇腾生态提供统一、可复用的密码能力。

项目聚焦两类 CPU 难以覆盖的场景：让已位于 NPU 上的数据不必回到主机即可被保护，以及把 CPU 难以承担的密码计算放到 NPU 上完成。

- 项目规划覆盖国密算法（SM2、SM3、SM4、SM9、ZUC）与国际主流算法（AES、ChaCha20、SHA-2/3、X25519、Ed25519、ML-KEM、ML-DSA）。当前工作树包含 AES、Keccak-f、SHAKE、NTT 和 [SM3](src/algorithms/hash/sm3/README.md) 组件；SM3 提供设备驻留的原生 Kernel 直调入口。各组件的支持范围见对应文档。
- 面向批处理与设备驻留数据设计，Device Kernel 使用 Ascend C 实现。
- [SM2](src/algorithms/signature/sm2/README.md) 提供批量签名、加解密与 Device 和 CPU 辅助两种验签入口。
- 按数学引擎、密码原语、算法服务三层组织，下层能力可被多个算法族复用。
- [SM4](src/primitives/sm4/README.md) 提供 ECB、CBC、CFB128、OFB、CTR 五种模式的设备批量加解密。认证由调用方负责。

## 📌版本配套

当前开发基线统一为 **CANN 9.0.0**，NTT、Keccak、SHAKE、AES 和数学算子使用同一套 SDK。

本项目源码跟随 CANN 软件版本发布。关于 CANN 软件版本与本项目标签的对应关系，请参阅 [release 仓库](https://gitcode.com/cann/release-management)中的相应版本说明。

请注意，为确保源码定制开发顺利进行，请选择配套的 CANN 版本与 GitCode 标签源码，使用 master 分支可能存在版本不匹配的风险。

## 🛠️环境准备

体验本项目能力前，请先完成 NPU 驱动与 CANN 包安装，确保环境正常。原生组件不依赖 PyTorch；使用可选的 [PyTorch 适配层](torch_extension/README.md)时，另按 `torch_extension/requirements.txt` 安装 `torch`、`torch_npu` 等依赖。

在同一终端加载 CANN 9.0.0 后再构建各组件；安装位置不同时，请替换为实际的 9.0.0 路径：

```bash
source /usr/local/Ascend/cann-9.0.0/set_env.sh
export ASCEND_CANN_PACKAGE_PATH="$ASCEND_HOME_PATH"
```

NTT 的 NPU 与仿真模式默认仅探测 9.0.0 安装目录；自定义安装位置可通过 `-i` 或上述环境变量指定。仿真器也需来自同一套 SDK。切换 SDK 后，请使用新的构建目录，避免复用旧版本的 CMake 缓存。

亦可使用社区提供的 [CANNLab 在线环境](https://gitcode.com/org/cann/cannlab/environment)，其中已预置配套的 CANN 环境。

## ⬇️源码下载

```bash
# 通用命令：git clone -b ${tag_version} https://gitcode.com/cann/crypto.git
git clone https://gitcode.com/cann/crypto.git
```

> 说明：若环境中已存在配套分支源码，**可跳过本步骤**。

## 🔨编译与验证

仓库根目录的 `build.sh` 为统一的构建与测试入口。

```bash
# 编译全部组件
bash build.sh --pkg

# 编译指定组件
bash build.sh --components=primitives/aes --pkg

# 运行单元测试
bash build.sh -u --ophost      # op_host 层，无需昇腾设备
bash build.sh -u --opapi       # op_api 层，无需昇腾设备
bash build.sh -u --opkernel    # CPU Kernel UT，需要 CANN 与 ABI 匹配的 GTest
bash build.sh -u               # 全部单元测试层次
bash build.sh --st             # 设备系统测试，需要昇腾设备

# 查看全部选项
bash build.sh -h
```

构建脚本在 `src/` 下递归查找带有 `CMakeLists.txt` 或 `setup.py` 的组件目录，并跳过已归属上层组件的嵌套构建目录；组件可以位于不同深度，例如 `src/algorithms/hash/shake/`。新增组件无需修改构建脚本。可选的 `torch_extension/` 位于 `src/` 之外，按其 [README](torch_extension/README.md) 单独构建 Python wheel。

组件的 Host / Kernel 职责、测试分类及可选框架适配见[组件组织约定](docs/component_layout.md)。

## 📂目录结构

```text
crypto/
├── include/cann_crypto/   # 对外稳定 C ABI，唯一承诺兼容性的接口边界
├── src/
│   ├── api/               # C ABI 实现：边界校验、句柄与 plan 生命周期、算法分发
│   ├── core/              # 运行时：handle / stream / workspace / 分发 / 密钥管理
│   ├── math/              # 数学引擎：大数与模运算、NTT/RNS、GF(2^k)、位平面转置
│   ├── primitives/        # 密码原语：分组密码、流密码和置换等基础实现
│   └── algorithms/        # 算法服务：按散列、加密、签名等用途组织
├── torch_extension/       # 可选 PyTorch 适配层，独立构建，复用原生组件
├── reference/             # 纯 C 参考实现，零 CANN 依赖，差分测试的正确性基准
├── tests/ut/              # 仓库级用例，按 common / op_api / op_host / op_kernel 划分
├── benchmarks/            # 基准测试
├── examples/              # 调用样例
├── scripts/               # 测试向量获取、依赖检查等辅助脚本
├── docs/                  # 设计与接口文档
└── build.sh               # 构建与测试入口
```

分层依赖只能向下：`algorithms/` 与 `primitives/` 不实现数学运算，需要时下沉到 `math/`；算法族之间不互相依赖。各目录下的 `README.md` 说明该层的职责与约束。

## 📖学习教程

- [贡献指南](CONTRIBUTING.md)：贡献流程、代码放置层次、交付件要求与评审规则。
- [文档中心](docs/)：设计文档与接口说明。

## 💬相关信息

- [贡献指南](CONTRIBUTING.md)
- [安全声明](SECURITY.md)
- [许可证](LICENSE)
- [所属 SIG](https://gitcode.com/cann/community/tree/master/CANN/sigs/crypto)
- [committer 列表](https://gitcode.com/cann/community/blob/master/CANN/sigs/crypto/README.md#committer%E5%88%97%E8%A1%A8)

### Crypto SIG 交流群

扫码添加群管理员，申请加入 Crypto SIG 交流群，参与技术交流与社区共建。如有开源贡献、代码评审或 PR 合入方面的问题，也欢迎联系管理员沟通。

<img src="docs/images/wechat-group.png" alt="Crypto SIG 微信群管理员二维码" width="260" />

-----
PS：本项目功能和文档正在持续更新和完善中，欢迎您关注最新版本。

- **问题反馈**：通过 GitCode [【Issues】](https://gitcode.com/cann/crypto/issues)提交问题。
- **社区互动**：通过 crypto SIG [月度例会](https://gitcode.com/cann/community/tree/master/CANN/sigs/crypto)或在 [Issues](https://gitcode.com/cann/crypto/issues) 中参与讨论。
