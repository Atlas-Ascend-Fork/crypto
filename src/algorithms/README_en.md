# algorithms — Algorithm Services

English | [简体中文](README.md)

Current families are `hash/` (SHAKE and SM3), `cipher/` (AICE and the SM2 encryption documentation), and `signature/` (the SM2 service implementation).

New algorithms can use the following CANN operator layout as needed:

```text
<alg>/
├── <alg>_internal.h    # Internal interface with neutral types, shared by the native API and aclnn entry points
├── <alg>_launch.cpp    # Kernel composition and variant selection
├── op_api/             # Two-stage aclnn entry points (optional; absence means direct aclnn calls are not yet supported)
├── op_host/            # Operator definition, InferShape, and Tiling
├── op_kernel/          # Ascend C implementation
├── tests/
└── CMakeLists.txt
```

Constraints:

- Compose operations, validate parameters, and schedule execution; do not implement mathematical operations.
- Algorithm families must not depend on one another. Shared capabilities belong in `../primitives/` or `../math/`.
- Tiling interfaces in `op_host/` accept only neutral scalar types so that the native API and aclnn entry points can share one implementation.
