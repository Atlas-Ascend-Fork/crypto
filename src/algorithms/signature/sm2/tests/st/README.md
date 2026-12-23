# SM2 NPU correctness baseline

This is an internal C++17 batch interface, built separately from the default CPU
reference. It covers public SM2 signature verification only. It is variable time
and must not be used for signing or secret scalar operations. No performance or
constant-time guarantee is made.

## Build and run

Source the installed CANN environment first. CANN 9.0.0 with Bisheng and an A2
910B3 (`dav-2201`) is the initial validation target. A successful host-model run
does not establish compatibility with another NPU, compiler, or CANN version.

```sh
cmake -S src/algorithms/signature/sm2/tests/st -B build/npu -DCMAKE_BUILD_TYPE=Release -DCMAKE_ASC_RUN_MODE=npu
cmake --build build/npu --parallel 4
cmake -E chdir build/npu ctest --verbose --no-tests=error
```

The SM2 component provides `-DCANN_BUILD_DEVICE=ON` and integrates the public
C ABI/device tests as well. It is OFF by default; CPU builds need no CANN.
See the component docs/build.md for installation and independent consumption.
The internal library target is
`cann_crypto_sm2_npu`. All hardware test executables select ACL logical device 0.
They initialize and finalize their own ACL session, and run sequentially under
CTest. Do not run these tests in parallel against a shared device context.

## Interface

See `src/algorithms/signature/sm2/sm2_npu_internal.h` for the exact contract.
The caller initializes ACL, selects the current device/context, creates a stream,
and passes that stream as `void*`. Both batch calls synchronize before returning;
the library does not initialize, reset, or finalize the caller's device.

- `VerifyDigestBatchNpu`: 32-byte big-endian digest e, 64-byte public key x||y,
  and 64-byte signature r||s. No 04 prefix or DER parsing.
- `VerifyMessageBatchNpu`: message plus explicit ID (default ID provided by the
  input descriptor), public key, signature. ZA and e are calculated on the NPU.
  Empty ID differs from the default ID. Maximum ID length is 8191 bytes.
- `VerificationOutput`: verification status, ZA, and e. Hash outputs remain zero
  when argument/key validation prevents hashing. A bad signature still returns
  its calculated ZA/e. Digest mode returns the original e and zero ZA.
- `NpuResult`: batch argument/allocation/runtime failure, separate from per-record
  invalid-key or invalid-signature statuses. A batch failure preserves outputs.

Zero count accepts null pointers. Nonzero count requires non-null input/output
arrays and stream. Input and output arrays must not overlap. Input storage must
remain valid through the synchronous call. Each record is validated independently;
one malformed record does not abort valid records in the same batch.

The implementation uses 32-bit GM indices. Encoded records occupy 192 bytes each;
the combined ID/message blob and the record allocation must each fit UINT32_MAX
bytes. A single message larger than UINT32_MAX is reported as `InputTooLong` for
that record. A combined batch exceeding the blob capacity fails before launch;
split it into smaller calls. These are interface capacity limits, not throughput
recommendations. The launch policy selects scalar or vector execution and bounds the block count by the available AIV cores.

## Validation layers

- `math_npu_test`: full 512-bit multiplication/reduction, modular add/subtract,
  multiply/square/inverse; p, n, small/composite/even/zero/one/max moduli; output
  aliases left/right/modulus; error output preservation; 1 and 8 blocks.
- `ec_npu_test`: scalar multiplication, addition, doubling and negation; infinity,
  off-curve/noncanonical points, invalid curve, bit 255, n-1/n/max scalars; aliases.
- `sm2_npu_test`: standard digest/message examples, five digest known answers,
  altered signatures/digests/keys, range/t=0/infinity rejection, batches crossing
  an eight-block boundary, input errors, ID and message boundaries, and fixtures
  generated with OpenSSL 3's native signing/verification and independent ZA/e.

The layer tests compare exact words/status/padding with separately compiled CPU
references; the SM2 fixture tests additionally compare against fixed independent
OpenSSL outputs. Fixtures contain public keys, signatures, IDs and messages only.
[`generate_message_fixtures.cpp`](../assets/vectors/generate_message_fixtures.cpp) reuses the existing OpenSSL oracle test helpers and
requires OpenSSL 3 only when regenerating the raw fixture header. It generates a
new temporary random key; it never exports the private key. Regeneration changes
the public test vectors. Pass the raw header to [`compact_message_fixtures.py`](../assets/vectors/compact_message_fixtures.py)
with the desired output header path to share repeated public data without
changing any field. The checked-in header is sufficient for NPU execution.

`tests/device_model` compiles the same scalar device headers as ordinary C++ and
reuses CPU/OpenSSL tests. Its adapter is test-only and must not be linked into
production; it exports the CPU reference names to exercise device arithmetic.
Those tests validate algorithms, not NPU code generation, memory, or execution.

The byte accesses in device SM3 use volatile storage to avoid an unsupported
`i64 bswap` generated by CANN 9.0 Bisheng for byte serialization. Preserve this
compatibility detail unless hardware compilation and exact hash tests pass after
any change. This workaround does not replace the explicit GM/UB pipeline barriers.

Current hardware validation results and source hashes are recorded in the task's
validation report; do not infer a hardware pass from the presence of these tests.

## Public API regression

The component entry at `src/algorithms/signature/sm2` additionally registers
`sm2_dual_npu`, `sm2_dual_npu_concurrent`, `sm2_secret_math_npu` and the
sign/cipher API tests with their concurrent variants. The sign/cipher cases
require `CRYPTO_SM2_BATCH_OPENSSL_TESTS=ON`, which is the device-build default.
Use the component entry for the complete regression; the standalone entry
here covers the internal integer, curve and verification layers.

All device cases are serial CTest entries. See the component
[build guide](../../docs/build.md) and
[validation guide](../../docs/validation.md).
