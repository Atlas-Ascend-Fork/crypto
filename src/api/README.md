# api — 对外 C ABI 的实现

简体中文 | [English](README_en.md)

[sm2.cpp](sm2.cpp) 实现 SM2 的五个公共 C 入口，校验批次、描述符、对齐与缓冲区范围，再转交给设备或 CPU 辅助路径。接口定义见 [sm2.h](../../include/cann_crypto/sm2.h)。

[sm3.cpp](sm3.cpp) 实现等长消息批量摘要的入口，校验输入输出大小、地址范围和流，再调用设备实现。接口定义见 [sm3.h](../../include/cann_crypto/sm3.h)。

AES、SM4 等组件的公共入口位于各自的组件目录。
