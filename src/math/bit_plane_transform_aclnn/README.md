# BitPlaneTransform (ACLNN)

简体中文 | [English](README_en.md)

`BitPlaneTransform` 实现批量字节矩阵与 32 通道位平面（bit-plane）表示之间的双向无损变换，用于比特切片（bitsliced）对称密码与布尔电路计算，支持 `ascend910b` 与 `ascend910_93`。

## 算子定义

- 输入 `x`：`uint8`，`FORMAT_ND`
  - `direction="transpose"`：形状 `[N, C]`，`1 <= N <= 2^20`，`C in {1, 4, 8, 16, 32}`
  - `direction="inverse"`：形状 `[G, 8 * C, 4]`，`G = ceil(n / 32)`，`1 <= n <= 2^20`
- 输出 `y`：`uint8`，`FORMAT_ND`
  - `direction="transpose"`：形状 `[G, 8 * C, 4]`，每 32 行为一组，末尾不足 32 行的通道补零；每组内第 `q = 8 * c + b` 个位平面按小端比特序打包为 4 字节
  - `direction="inverse"`：形状 `[n, C]`，严格忽略末组无效尾行通道
- 可选属性：`direction`（默认 `"transpose"`）、`n`（默认 `-1`，仅 `inverse` 时指定有效行数）

## 目录结构

| 目录 | 说明 |
| --- | --- |
| `op_host/` | ACLNN 算子原型注册、形状推导与多核对齐分块 Tiling |
| `op_kernel/` | 13 路专用模板键 AIV Kernel、Stockham 位转置引擎与标量共用头文件 |
| `tests/` | 独立 C++17 逐位参考实现、Host 单元测试与设备端 ACLNN 差分测试 |

## 构建与测试

在仓库根目录执行 Host 单元测试（仅需 C++17 编译器与 CMake 3.16+）：

```bash
bash build.sh -u --ophost --components=math/bit_plane_transform_aclnn
```

在昇腾设备环境中构建自定义算子包并运行设备差分测试：

```bash
source /path/to/cann/set_env.sh
ASCEND_COMPUTE_UNIT=ascend910b bash build.sh --pkg --components=math/bit_plane_transform_aclnn
ASCEND_COMPUTE_UNIT=ascend910b bash build.sh --st --components=math/bit_plane_transform_aclnn
```

本组件提供通用位平面布局转换原语，不对秘密输入作恒定时间安全保证。
