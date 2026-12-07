# SM2 correctness validation

The supported device configuration is Ascend 910B3 with CANN 9.0.0. Host models
exercise the implementation without NPU code generation; native tests check
actual device execution. Use the [build guide](build.md) to enable each group.
OpenSSL is an independent test oracle and is not a production dependency.

## Public API coverage

- The two verification APIs use the same frozen independent expectations in
  DIGEST and MESSAGE modes, compare result bytes, and check full public-key
  validation, malformed signatures/slices/IDs, reserved fields and guard bytes.
- Signing outputs are independently verified by OpenSSL. Cases include private
  key and digest boundaries, empty messages, explicit IDs, short slots and
  mixed valid/invalid records.
- Encryption/decryption interoperate with OpenSSL in both directions. Cases
  include point/key validation, message-block boundaries, malformed slices,
  C2/C3 tampering, wrong keys, short slots and guard bytes. Authentication
  failures must not publish plaintext.
- Independent streams and disjoint writable ranges cover concurrent calls.
- Contract tests cover the compact record layout, empty calls, capacities,
  alignment, overlap, address overflow and preservation on rejected calls.
  DIGEST treats all 32 bytes as data and permits a null blob descriptor.
- Model-only fault injection checks failed input copies and CPU-assisted
  runtime failures without committing caller results.

## Shared arithmetic and installation

The integer/curve tests include independent OpenSSL BN/EC differential checks,
known-answer protocol vectors, deterministic secret-signature retry branches,
and native integer/curve/private-scalar regressions. The generated public G8
points have an optional independent OpenSSL table check.

The installed pure-C example checks five empty calls; its NPU mode executes
signing, both verification paths, encryption and decryption. Relocating the
installation prefix is checked separately. The library exports only the five
public C functions with SONAME 3 and the CANN_CRYPTO_SM2_3 symbol version.

## Evidence boundaries

The 0.3.2 security-v2 candidate changes executable code relative to the
148-file trimmed baseline. It adds automatic erasure of owned secret scalar/
point values, Montgomery work, KDF/plaintext staging and sensitive SM3 state;
checked host memory operations; and typed standard-exception handling.
The five public functions, input layouts and ABI v3 remain unchanged.

The original 2026-11-23 native functional/performance evidence belongs to the
pre-security baseline. It does not validate these executable changes. Per-snapshot
Host/model and device results are archived separately. Performance is not part
of this correction; the corresponding device test report states the tested tree. Do not describe Host models as hardware tests or
redate historical runs as new measurements.

## Historical security-v2 results on 2026-12-03

The results below are from source tree
`be97881c7b55044280e076e0212dcf802c302b1d` (0.3.2 security-v2), before the
CodeCheck refactors. They do not validate subsequent source changes.

| Validation | Result |
| --- | --- |
| Native 910B3 / CANN 9.0.0 component suite | 26/26, including 10 device tests |
| Relocated installed C contract and five-entry interoperation | 2/2 |
| Q16 / Q32 verification | 1/1 each; default Q64 covered by the main suite |
| Existing public SM3 batch service | 4/4, including 3 device tests |
| Installed SM3 C abc vector | 1/1 |
| macOS Host / independent scalar model / ASan+UBSan | 20/20, 9/9, 20/20 |
| Supplemental native erasure/guard checks | 9/9: one control and eight functional cases |
| Supplemental Host RNG/runtime fault checks | 35/35 checks in one CTest; also 35/35 under ASan+UBSan |

The supplemental erasure tests cover byte/word arrays, secret-word owners
and a sensitive SM3 context with adjacent canaries. Host fault tests exercise
the production RNG/runtime code with test-only OS/ACL adapters, including
entropy boundaries, partial failures, retries and cleanup errors. They are
not hardware fault injection and do not establish the behavior of pending
device work after a real device fault. Source hashes are checked against the
frozen 440-file snapshot. No performance testing was run for this snapshot.

The complete correctness and supplemental review archives remain external
evidence, not source deliverables. Official repository CI and security review
are separate from these checks.

The sensitive hash uses the `true` specialization of `BasicContext`. The public
SM3 `Context` alias uses the `false` specialization. No SM3 public API is added
or resubmitted. Erasure covers owned addressable storage on scope exit, not
caller buffers or all possible compiler/register copies. Runtime cleanup after
a device fault is best effort.

API timing, application end-to-end timing, CPU-assisted timing and profiler
kernel timing have distinct boundaries. CPU/NPU comparisons require the same
host and workload. Profiler pipeline ratios are not a decomposition of total
elapsed time. None of these tests establishes machine-code side-channel
security or a general speed advantage over CPU implementations.

## 0.3.2 device cleanup regression

On 910B3/CANN 9.0 the 0.3.1 candidate failed private Montgomery round trips
when its volatile uint32 work array was erased through byte stores. Disabling
only that cleanup or changing it to word stores restored 512 independent BN
cases; disabling owning-value cleanup or making its copies explicit did not.
The fix preserves cleanup and uses the declared word access width. Native
secret-math tests also observe that a volatile word array is zero after scope
exit. The failed 0.3.1 snapshot and diagnostic logs remain separate evidence.
