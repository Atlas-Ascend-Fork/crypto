# api — Public C ABI Implementation

English | [简体中文](README.md)

[sm2.cpp](sm2.cpp) implements the five public SM2 C entry points. It validates batches, descriptors, alignment and buffer ranges before invoking the device or CPU-assisted path. See [sm2.h](../../include/cann_crypto/sm2.h) for the declarations.

[sm3.cpp](sm3.cpp) implements the batch digest entry point for equal-length messages. It checks input and output sizes, address ranges and the stream before calling the device implementation. See [sm3.h](../../include/cann_crypto/sm3.h).

Other components, including AES and SM4, define their public entry points in their own directories.
