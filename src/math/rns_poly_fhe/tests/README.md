# `rns_poly_fhe` 测试说明

简体中文 | [English](README_en.md)

## 测试分层

1. **Host 单元测试（`ut/op_host`）**
   - `rns_poly_fhe_host`（[test_rns_poly_fhe_host.cpp](ut/op_host/test_rns_poly_fhe_host.cpp)）：校验模数合法性、Barrett/Shoup 常量、执行路径路由、广播语义、密文张量乘/平方、RNS MAC、KeySwitch 双键内积及仿射融合与所有非法参数分支。
   - `rns_poly_fhe_kat_py`（[test_rns_poly_fhe_kat.py](ut/op_host/test_rns_poly_fhe_kat.py)）：基于 Python 任意精度整数独立校验 [rns_poly_fhe_kat_golden.json](assets/rns_poly_fhe_kat_golden.json)，并覆盖 `ReduceBounded`、`ReduceProduct30`、`Reduce`、`Shoup`、`RnsSmallMac` 与 `RnsSumReducer` 在 9 个边界模数（`3` 至 `2^31 - 1`）上的位精确模型。
2. **设备系统测试（`st`）**
   - `rns_poly_fhe_device_vector` / `rns_poly_fhe_device_scalar`（[test_rns_poly_fhe_device.cpp](st/test_rns_poly_fhe_device.cpp)）：在真实昇腾 NPU 上全量差分校验 9 个 Ascend C 内核（1024/256 向量路径与标量回退路径），覆盖全部边界模数、广播模式、密文张量乘与平方、SmallMac 与分块 64-bit MAC/KeySwitch 内积，并输出设备驻留时延基准。

## 运行命令

```bash
# 仅运行 Host 单元测试（无需昇腾设备）
bash build.sh -u --ophost --components=math/rns_poly_fhe

# 在昇腾 NPU 上运行设备系统测试（含向量与标量双路径）
bash build.sh --st --components=math/rns_poly_fhe
```
