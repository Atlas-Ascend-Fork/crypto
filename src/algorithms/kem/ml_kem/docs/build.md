# 构建与测试

简体中文 | [English](build_en.md)

本组件按目录独立构建。Host 测试不需要 NPU。设备构建需要 CANN 9.1，目标架构为 `dav-3510`。

下文命令均在 `src/algorithms/kem/ml_kem` 目录执行。

## Host 测试

```bash
cmake -S . -B build/host -DCANN_BUILD_DEVICE=OFF -DCANN_BUILD_TESTS=ON
cmake --build build/host -j
ctest --test-dir build/host --output-on-failure
```

## 设备构建及测试

在组件目录执行：

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
cmake -S . -B build/device \
  -DCANN_BUILD_DEVICE=ON \
  -DCANN_BUILD_TESTS=ON \
  -DASCEND_CANN_PACKAGE_PATH="$ASCEND_HOME_PATH"
cmake --build build/device -j
ctest --test-dir build/device --output-on-failure
```

设备测试入口：

- `test_ml_kem_device`：KeyGen、Encaps、Decaps 功能测试
- `test_ml_kem_kat`：NIST ACVP 向量，覆盖本接口的全部 KeyGen、Encaps、Decaps 用例
- `test_ml_kem_latency`：512/768/1024 的 Decaps 时延分布，覆盖有效密文、改首字节、改末字节，并记录私钥哈希被改坏时的返回码
- `ml_kem_batch_example`：调用示例
