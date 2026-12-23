# Unified SM2 service (ABI v3)

[简体中文](README.md) | English

Historical validation of 0.3.2 security-v2 on 2026-12-03: macOS Host 20/20, ASan/UBSan 20/20, independent scalar model 9/9, native Ascend 910B3 / CANN 9.0.0 component tests 26/26 (10 device tests), relocated installed C consumer 2/2, and Q16/Q32 verification checks 1/1 each. The existing public SM3 batch service passed 4/4 component tests and 1/1 installed test. These results apply only to the source tree listed in [validation](docs/validation.md); they do not include performance measurements or establish machine-code side-channel security.

One installed header (`cann_crypto/sm2.h`), shared library (`libcann_crypto_sm2`, SONAME 3), package 0.3.2 and target (`CannCrypto::sm2`). Exactly five C entry points remain. VerifyDevice and VerifyCpuAssisted share 160-byte VerifyInput records; SignInput/EncryptInput/DecryptInput are 64/96/64 bytes. All use the same 32-byte Result. Host Blob/Output/Results descriptors carry explicit capacities; their data pointers follow each entry's fixed address-space contract.

Only sign/verify accept DIGEST or MESSAGE. ID is explicit; raw signature is r||s, ciphertext is 04||C1.x||C1.y||C3||C2. Verify has no payload-output argument, ciphers have no mode. Caller owns ACL, context, stream and buffers; calls are synchronous. OS-generated nonces and scratch remain library-owned. No public initializer, backend selector, key/workspace handle or legacy alias is added.

The [Host API implementation](op_host/sm2_api.cpp) uses operation-specific layouts, preserving validation, mixed-row errors and authenticate-before-write. Existing vector verification and fixed-schedule secret Montgomery/point math are retained. Recompile all applications with the matching v3 header/library; v2 structs cannot be cast to v3. See [API/migration](docs/api.md), [build](docs/build.md), [validation](docs/validation.md), and the [C example](examples/README.md).

From this component directory, run `python3 scripts/generate_sm2_g8_table.py` to verify the fixed-base table shared by G4 and G8. Add `--write` to regenerate the table files under `op_host/g8_data/`.
