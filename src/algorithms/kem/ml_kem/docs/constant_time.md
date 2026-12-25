# Constant-time audit record

This record covers the Ascend 950 batch ML-KEM component. Measurements were taken on Ascend 950PR with CANN 9.1.0.

## Threat model

The review covers:

- Remote or local timing of the public Decaps API for valid and modified ciphertexts.
- Host temporary buffers that hold coins, secret keys, and shared secrets.
- Secret-dependent branches in compare, select, compress, decompress, and modular reduction.

The review does not cover power, electromagnetic, cache-contention, or other microarchitectural side channels. Those need a separate device or model evaluation.

## FIPS 203 Section 7.3

Section 7.3 requires an input check before `ML-KEM.Decaps`:

- ciphertext length
- decapsulation-key length
- hash check: `H(dk[384k : 768k+32])` equals `dk[768k+32 : 768k+64]`

A failed hash check is an input-check failure. It is not implicit rejection. Implicit rejection applies only inside `ML-KEM.Decaps_internal` when the re-encrypted ciphertext differs from the input ciphertext. The standard also says the decapsulation-key check need not be repeated on every call if the same assurance is obtained by other means. This ABI performs the hash check on every Decaps call.

Ciphertext length is fixed by the parameter set and the batch ABI. The caller supplies device buffers of that length.

## Branch audit

| Site | Secret or public | Result |
| --- | --- | --- |
| `mlkem_decaps_select.cpp` ciphertext compare | Ciphertext and re-encrypted ciphertext | Full-word XOR reduction, then a mask select of the shared secret. |
| Decrypt hash check | Secret key | Hash mismatch sets status 2 and still decrypts. Re-encrypt and mask select still run. Host returns an error and does not publish the shared secret. |
| Ciphertext mismatch | Secret key and ciphertext | Decaps returns success and the implicit-rejection secret. |
| Host `StatusOk` | Status words | Every batch slot is scanned. The call fails if any slot is non-zero. |
| Host `RunKem` | Coins, secret keys, shared secrets | Temporary Host buffers are wiped with volatile stores on every exit path. |
| Compress / decompress | Public `bits` and coefficient values | Vector path uses shifts and multiply-add. The `compressed` and `bits` branches are public parameters. |
| Modular reduction | Coefficient values | Canonical reduction uses sign masks, not data-dependent early exits. |
| Encaps public-key modulus check | Public key | A non-canonical public key is an input error. The key is public. |

## Ascend 950 latency

Batch size 1. Warmup 8, then 128 samples. Times are milliseconds of the public API.

| Parameter set | Path | Median | p90 | p95 |
| --- | --- | ---: | ---: | ---: |
| ML-KEM-512 | valid | 1.675 | 1.699 | 2.405 |
| ML-KEM-512 | flip first byte | 1.678 | 1.707 | 2.388 |
| ML-KEM-512 | flip last byte | 1.679 | 1.700 | 2.391 |
| ML-KEM-768 | valid | 1.818 | 2.478 | 2.558 |
| ML-KEM-768 | flip first byte | 1.816 | 1.927 | 2.537 |
| ML-KEM-768 | flip last byte | 1.817 | 1.838 | 2.525 |
| ML-KEM-1024 | valid | 1.970 | 2.647 | 2.721 |
| ML-KEM-1024 | flip first byte | 1.972 | 2.674 | 2.752 |
| ML-KEM-1024 | flip last byte | 1.975 | 2.678 | 2.727 |

The medians of the three ciphertext paths stay within 0.01 ms of each other on each parameter set. Some p90 and p95 values are higher on both the valid path and the modified paths. Those tails are reported as measured; they are not a median split between valid and modified ciphertexts.

A mismatched `H(ek)` returned an error on all three parameter sets.

## Fixed issues

- Keccak scratch length restored to 3840 words after the internal macros were removed.
- Host secret buffers are wiped on success and error paths.
- Hash-check failure is documented and tested as a Section 7.3 input-check error.
- Host status scanning no longer returns at the first failing slot.

## Out of scope

Power, EM, and microarchitectural leakage are outside this record.
