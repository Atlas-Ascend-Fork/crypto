<div align="center">

# crypto

简体中文 | [English](README_en.md)

[![license](https://img.shields.io/badge/license-CANN_Open_2.0-blue.svg)](LICENSE)
[![contributing](https://img.shields.io/badge/贡献指南-teal)](CONTRIBUTING.md)
[![SIG](https://img.shields.io/badge/SIG-crypto-yellow)](https://gitcode.com/cann/community/blob/master/CANN/sigs/crypto/README.md)

</div>

---

## 🔥 Latest News

- [2026/12] 新增 `Gf2kMulSquare` 算子，支持在 `GF(2^8)` 和 `GF(2^128)` 上批量执行乘法和平方运算。
- [2026/12] 新增 `BitPlaneTransform` 算子，支持字节矩阵与位平面之间的双向无损转换。
- [2026/12] 新增面向昇腾 950 的 `ML-KEM` 和 `ML-DSA` 实验性批处理内核。
- [2026/12] 新增 `Gf2Poly` 算子，支持二元多项式的批量无进位乘法、模约简和乘模运算。
- [2026/12] 新增 `SM4` 算子，支持五种模式的设备端批量加解密。
- [2026/12] 新增 `SM2` 批量签名、验签和加解密接口。
- [2026/11] 支持在设备端批量计算 `SM3` 消息摘要。
- [2026/11] 引入 `AICE` 流密码算子，支持 256 位密钥、96 位 IV、批量并行及原地加解密。
- [2026/09] 引入数论变换（`NTT`）算子，支持通用 RNS 及 ML-KEM、ML-DSA 中的数论变换。
- [2026/09] 新增 `Keccak-f[1600]` 置换算子，可对 1600 位状态批量执行 24 轮置换。
- [2026/09] 支持使用 `SHAKE128/256` 为一批等长消息生成指定长度的输出。
- [2026/09] 新增 `AES-CTR` 和 `AES-GCM` 加密实现。
- [2026/07] crypto 仓库初始化。

## 🚀概述

crypto 是 [CANN](https://hiascend.com/software/cann)（Compute Architecture for Neural Networks）面向昇腾 NPU 的密码算子与算法库，用于设备侧数据保护和批量密码计算。项目计划支持国密算法和国际主流密码算法，涵盖加解密、哈希、数字签名和密钥建立等功能。算子库分为基础数学运算层、密码原语层和算法服务层，不同算法族可复用底层算子和原语。

## 📌版本配套

当前开发基线为 **CANN 9.0.0**。

## 🛠️环境准备

构建前，请先安装 NPU 驱动和 CANN 软件包。使用可选的 [PyTorch 适配层](torch_extension/README.md)时，请先安装版本匹配的 `torch` 和 `torch_npu`，再安装 [requirements.txt](torch_extension/requirements.txt) 列出的构建与测试依赖。

在构建组件的终端中加载 CANN 环境。请根据实际安装位置调整以下路径。

```bash
source /usr/local/Ascend/cann-9.0.0/set_env.sh
export ASCEND_CANN_PACKAGE_PATH="$ASCEND_HOME_PATH"
```

亦可使用社区提供的 [CANNLab 在线环境](https://gitcode.com/org/cann/cannlab/environment)，其中已预置配套的 CANN 环境。

## ⬇️源码下载

```bash
git clone https://gitcode.com/cann/crypto.git
```

> 说明：若已下载源码，**可跳过本步骤**。

## 🔨编译与验证

原生组件共用仓库根目录的 CMake 工程。可以通过 `build.sh` 编译和测试，也可以直接配置 CMake。

```bash
# 编译全部组件
bash build.sh --pkg

# 编译指定组件
bash build.sh --components=primitives/aes --pkg

# 运行单元测试
bash build.sh -u --ophost      # op_host 层，无需昇腾设备
bash build.sh -u --opapi       # 预留层，当前单独指定时因无用例而返回失败
bash build.sh -u --opkernel    # CPU Kernel UT，需要 CANN 与 ABI 匹配的 GTest
bash build.sh -u               # 全部单元测试层次
bash build.sh --st             # 设备系统测试，需要昇腾设备

# 查看全部选项
bash build.sh -h
```

以下命令在 Host 上构建 AICE 和 SM2。SM2 需要已安装的 secure-C 库，可通过 `-DCANN_SECUREC_ROOT=<安装目录>` 指定。省略 `CANN_CRYPTO_COMPONENTS` 时构建全部原生组件。加载 CANN 环境后，可加上 `-DCANN_BUILD_DEVICE=ON -DASCEND_COMPUTE_UNIT=ascend910b` 构建设备目标。

```bash
cmake -S . -B build/host-example -DCMAKE_BUILD_TYPE=Release \
    -DCANN_CRYPTO_COMPONENTS="algorithms/cipher/aice;algorithms/signature/sm2"
cmake --build build/host-example --parallel
(cd build/host-example && ctest --output-on-failure)
```

- 使用 PyTorch 时，请按[适配层构建说明](torch_extension/README.md)单独构建并安装 wheel 包。
- 开发组件时，请参考[组件组织约定](docs/component_layout.md)，了解目录结构、Host 与 Kernel 分工及测试分类。

## 📂目录结构

```text
crypto/
├── include/cann_crypto/   # 对外稳定 C ABI，唯一承诺兼容性的接口边界
├── src/
│   ├── common/            # 跨组件复用的设备端头文件，提供编译限定符与内存清零函数
│   ├── math/              # 256 位整数与模运算、椭圆曲线、NTT/RNS 和 32 位向量运算
│   ├── primitives/        # 密码原语：分组密码、流密码和置换等基础实现
│   └── algorithms/        # 算法服务：按散列、加密、签名等用途组织
├── torch_extension/       # 可选 PyTorch 适配层，独立构建，复用原生组件
├── tests/                 # 仓库级回归（ut/common）与跨组件 CPU 模型（device_model）
├── benchmarks/            # 基准测试
├── scripts/               # 仓库级辅助脚本说明
├── docs/                  # 设计与接口文档
└── build.sh               # 构建与测试入口
```

分层依赖只能向下：`algorithms/` 与 `primitives/` 不实现数学运算，需要时下沉到 `math/`；算法族之间不互相依赖。

## 📖学习教程

- [贡献指南](CONTRIBUTING.md)：贡献流程、代码放置层次、交付件要求与评审规则。
- [文档中心](docs/)：设计文档与接口说明。

## 💬相关信息

- [贡献指南](CONTRIBUTING.md)
- [安全声明](SECURITY.md)
- [许可证](LICENSE)
- [所属 SIG](https://gitcode.com/cann/community/tree/master/CANN/sigs/crypto)
- [committer 列表](https://gitcode.com/cann/community/blob/master/CANN/sigs/crypto/README.md#committer-%E5%88%97%E8%A1%A8)

### Crypto SIG 交流群

扫码添加群管理员，申请加入 Crypto SIG 交流群，参与技术交流与社区共建。如有开源贡献、代码评审或 PR 合入方面的问题，也欢迎联系管理员沟通。

<img src="docs/images/wechat-group.png" alt="Crypto SIG 微信群管理员二维码" width="260" />

---

PS：本项目功能和文档正在持续更新和完善中，欢迎您关注最新版本。

- **问题反馈**：通过 GitCode [【Issues】](https://gitcode.com/cann/crypto/issues)提交问题。
- **社区互动**：通过 crypto SIG [月度例会](https://gitcode.com/cann/community/tree/master/CANN/sigs/crypto)或在 [Issues](https://gitcode.com/cann/crypto/issues) 中参与讨论。
