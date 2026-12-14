# algorithms — 算法服务层

简体中文 | [English](README_en.md)

现有服务按算法族分布在 `hash/`（SHAKE、SM3）、`cipher/`（AICE、SM2 加解密说明）和 `signature/`（SM2 服务实现）。

新增算法可按需采用以下 CANN 算子目录结构：

```text
<alg>/
├── <alg>_internal.h    # 中性类型的内部接口，原生 API 与 aclnn 入口共用
├── <alg>_launch.cpp    # kernel 组合与变体选择
├── op_api/             # aclnn 两段式入口（可选；缺省表示暂不支持 aclnn 直调）
├── op_host/            # 算子定义、infershape、tiling
├── op_kernel/          # Ascend C 实现
├── tests/
└── CMakeLists.txt
```

约束：

- 只做组合、参数校验与调度，不实现数学运算。
- 算法族之间不得互相依赖；需要共用能力时下沉到 `../primitives/` 或 `../math/`。
- `op_host/` 的 tiling 接口只接受中性标量类型，以便原生 API 与 aclnn 入口共用同一份实现。
