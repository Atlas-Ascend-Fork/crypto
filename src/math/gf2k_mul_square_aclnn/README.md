# Gf2kMulSquare (ACLNN)

简体中文 | [English](README_en.md)

面向昇腾 AI Core（纯 AIV、零 workspace）的二元扩域 $\mathrm{GF}(2^k)$ 批量乘法与平方 ACLNN 自定义算子组件。

## 算子规格

- **算子名**：`Gf2kMulSquare`
- **输入**：
  - `a`：`uint8`，格式 `ND`，形状 `[N, k / 8]`，按小端字节序与每字节小端位序编码元素
  - `b`：`uint8`，格式 `ND`，形状 `[N, k / 8]`（`operation="square"` 时忽略内容，仅保持接口一致）
- **输出**：
  - `c`：`uint8`，格式 `ND`，形状 `[N, k / 8]`
- **属性**：
  - `k`：`int64`，必填，支持 `8`（$\mathrm{GF}(2^8)$）与 `128`（$\mathrm{GF}(2^{128})$）
  - `operation`：`string`，可选，默认 `"mul"`，支持 `"mul"` 与 `"square"`
- **既约多项式**：
  - $k = 8$：$x^8 + x^4 + x^3 + x + 1$（`0x11B`）
  - $k = 128$：$x^{128} + x^7 + x^2 + x + 1$
- **支持平台**：`ascend910b`、`ascend910_93`

## 构建与测试

在仓库根目录执行 Host 单元测试（无需昇腾设备）：

```bash
bash build.sh -u --ophost --components=math/gf2k_mul_square_aclnn
```

在配置好 CANN SDK 与昇腾设备的环境中构建自定义算子包并运行设备差分测试：

```bash
bash build.sh --components=math/gf2k_mul_square_aclnn --st
```

## 说明

本组件为通用有限域数学运算实现，不对秘密输入的恒定时间性质作出保证。
