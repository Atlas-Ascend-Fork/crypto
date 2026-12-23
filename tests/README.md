# 测试

简体中文 | [English](README_en.md)

UT / ST 表示测试范围，Host / Kernel 表示被测代码层，两者分别组织。

| 位置 | 内容 | 环境 |
| --- | --- | --- |
| [`tests/ut/common/`](ut/common/) | 构建参数、组件与测试筛选、NTT 性能基线输入 | Python、pytest；无需设备 |
| 组件 `tests/ut/op_host/` | 参数校验、Tiling、调度、运行时 mock | C/C++、Python；无需设备 |
| 组件 `tests/ut/op_kernel/` | Keccak、SHAKE 和 NTT 的 CPU Kernel UT | CANN tikicpulib、ABI 匹配的 GTest；无需设备 |
| 组件 `tests/st/` | 通过公开接口执行真实 Kernel 并比较 golden | CANN 与昇腾设备 |
| 组件 `tests/assets/` | 独立参考实现、固定向量和数据 | 由测试使用 |

在仓库根目录运行：

```bash
python3 -m pytest -q tests/ut/common
bash build.sh -u --ophost       # Host UT
bash build.sh -u --opkernel     # CPU Kernel UT
bash build.sh --st             # 设备 ST
bash build.sh -u               # 全部单元测试层次，不含 ST
```

仓库统一入口在各构建目录内运行 CTest。SM2 和 ec256 的 `tests/ut/op_kernel/` 还包含纯 C++ 模型测试，由 Host CTest 或[跨组件模型](device_model/)工程运行。

CTest 组件的 Host 路径排除 `device`、`kernel_ut` 标签；CPU Kernel UT 启用
`CANN_BUILD_CPU_DEBUG_TESTS=ON` 并只选择 `kernel_ut`；设备 ST 选择 `device`。
NTT 的设备验证保留组件脚本入口。缺少明确请求的 CANN 依赖时返回失败。
CTest 单用例默认超时为 1800 秒，可通过 `--ut_timeout=<秒数>` 调整。pytest 仅在安装 `pytest-timeout` 时使用此超时。

`--allow_empty` 仅允许整个请求未发现可执行测试入口的情况；CTest 筛选后零用例、构建失败或测试失败仍返回失败。

[PR 流水线](../.gitcode/workflows/crypto-actions.yml)启用了 Host UT。CPU Kernel UT 和设备 ST 需单独运行；[冒烟脚本](../.gitcode/scripts/smoke.sh)运行设备 ST。框架测试按[适配层说明](../torch_extension/README.md)单独运行。

NIST ACVP、Wycheproof 与 GM/T 向量获取脚本仍在规划中，见[辅助脚本说明](../scripts/README.md)。
当前随源码提供的参考实现与已知答案见 [Keccak](../src/primitives/keccak/tests/README.md)
和 [SHAKE](../src/algorithms/hash/shake/tests/README.md) 测试说明。

`op_api` 层预留给 ACLNN 公开接口测试。当前该层没有独立用例，单独运行 `bash build.sh -u --opapi` 会因未发现用例而返回失败。
