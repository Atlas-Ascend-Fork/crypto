# cann/crypto 开发指引

新增或移动文件时，先确定所属组件。组件目录结构与 Host、Kernel 分工见[组件组织约定](docs/component_layout.md)。

| 文件用途 | 放置位置 |
| --- | --- |
| 公共 C 接口声明与导出函数实现 | 声明放在 `include/cann_crypto/`，导出函数实现沿用对应组件现有入口 |
| 可复用数学运算、密码原语、算法服务 | 分别放在 `src/math/`、`src/primitives/`、`src/algorithms/` 下的所属组件 |
| Host 参数校验、分块与调度，以及设备 Kernel 实现 | 分别放在组件的 `op_host/` 和 `op_kernel/` |
| 单组件测试、测试向量和独立参考实现 | 测试放在组件的 `tests/`，向量放在 `tests/assets/`，单文件对照脚本或小型参考实现可直接放在 `tests/assets/` |
| 单组件的公开接口调用示例 | 组件的 `examples/` |
| 仓库构建脚本回归、跨组件联合测试 | 顶层 `tests/` |
| PyTorch 绑定和框架调用示例 | 顶层 `torch_extension/` 下的对应目录 |

按实际内容创建目录。新增组件时，在组件 README 中写明算法状态和已支持的参数集。数学层保持独立于具体算法的类型。算法间共用的运算优先复用已有[数学组件](src/math/README.md)或[密码原语](src/primitives/README.md)。

单个组件专用的生成、校验和维护脚本放在该组件的 `scripts/` 目录，并在组件 README 中说明用法。顶层 `scripts/` 用于跨组件或仓库级工具。

## 文档维护

新增算子时，在对应组件的 README 中说明其用途和用法，无需修改仓库顶层的 `README.md` 和 `README_en.md`，也无需逐项追加 Latest News。调整顶层项目说明或更新 Latest News 时，同步维护中英文版本。

## 改动后的验证

- 参数校验、分块或调度有变更时，运行组件 Host UT。例如在仓库根目录执行 `bash build.sh -u --ophost --components=primitives/aes`。
- Kernel 更改涉及设备搬运、同步或计算结果时，运行真实设备 ST。例如在已加载 CANN 的环境执行 `bash build.sh --st --components=primitives/aes`。组件有专用入口时按其 README 执行。报告设备型号、CANN 版本和实际通过的用例数。各测试层的环境见[测试说明](tests/README.md)。
- 修改公共 C 接口时，核对公开头文件与库的导出符号，并用安装后的头文件和库编译、运行受影响的 C 调用示例。
- 新增密码算法时，使用已知答案向量（KAT）和独立参考实现验证结果。涉及密钥处理时，检查分支条件和访存地址是否依赖秘密数据。具体交付要求见[贡献指南](CONTRIBUTING.md)。
- 移动文件时，更新 CMake、测试注册和文档链接，核对受影响组件迁移前后的测试清单。移动安装示例时，用安装包重新编译并运行示例。已有中英文文档涉及同一接口、路径或命令时，同步更新两份。
