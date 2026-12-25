# Constant-time audit record

This record covers the Ascend 950 batch ML-DSA component. Measurements were taken on Ascend 950PR with CANN 9.1.0.

## Threat model

The review covers:

- Timing of the public Verify API for a valid signature and for malformed `c-tilde`, `z`, and hint encodings.
- Host temporary buffers that hold seeds, randomness, and secret keys.
- Secret-dependent branches in `UseHint`, `Decompose`, and the Sign rejection loop.

Verify inputs are public. The Verify requirement in this record is uniform control flow, so a rejection reason is not visible as an early return.

The review does not cover power, electromagnetic, cache-contention, or other microarchitectural side channels.

## FIPS 204 Sign rejection

FIPS 204 signing repeats the rejection loop until a candidate is accepted. The number of attempts depends on the secret key and the message. That variation is permitted by the standard.

This ABI does not return the attempt count to the caller. The Sign API returns success or a runtime error. The internal status buffer keeps the attempt count on the device side only. The caller receives the packed signature.

## Branch audit

| Site | Secret or public | Result |
| --- | --- | --- |
| `Verify()` `UnpackZ` | Public signature | A norm failure sets a reject flag. Remaining rows and the rest of Verify still run. |
| `Verify()` `DecodeHints` | Public signature | A malformed hint sets a reject flag, clears the hint polynomial, and continues. |
| Final Verify status | Public | Status is written once, after the `c-tilde` comparison. |
| `UseHint` / `Decompose` / `NormFails` | Secret intermediates on Sign; public values on Verify | Rewritten with arithmetic masks. A host check matched the previous helpers on a dense sample of field elements. |
| Sign rejection loop | Secret key | Returns after the first accepted attempt, as FIPS 204 permits. |
| Host KeyGen and Sign/Verify | Seeds, randomness, secret keys | Temporary Host buffers and the KeyGen stack seeds are wiped with volatile stores on every exit path. |
| Verify status published to the caller | Public | Host maps every non-zero device code to `1`. |

## Ascend 950 latency

Batch size 1. Warmup 8, then 128 samples. Times are milliseconds of the public API.

| Parameter set | Path | Median | p90 | p95 |
| --- | --- | ---: | ---: | ---: |
| ML-DSA-44 | accept | 0.790 | 1.450 | 1.528 |
| ML-DSA-44 | bad c-tilde | 0.790 | 1.450 | 1.478 |
| ML-DSA-44 | bad z | 0.793 | 1.445 | 1.474 |
| ML-DSA-44 | bad hint | 0.792 | 1.448 | 1.488 |
| ML-DSA-65 | accept | 1.131 | 1.805 | 1.953 |
| ML-DSA-65 | bad c-tilde | 1.124 | 1.817 | 1.892 |
| ML-DSA-65 | bad z | 1.125 | 1.788 | 1.823 |
| ML-DSA-65 | bad hint | 1.130 | 1.828 | 1.864 |
| ML-DSA-87 | accept | 1.724 | 2.944 | 3.205 |
| ML-DSA-87 | bad c-tilde | 1.726 | 5.439 | 8.696 |
| ML-DSA-87 | bad z | 1.721 | 2.945 | 3.078 |
| ML-DSA-87 | bad hint | 1.728 | 3.097 | 3.332 |

The earlier bad-`z` median drop is closed. On each parameter set, the four Verify medians stay within 0.01 ms of each other. ML-DSA-87 bad `c-tilde` has a higher p90 and p95 than the other paths in this run; the median does not separate.

## Fixed issues

- Verify no longer returns early on `UnpackZ` or `DecodeHints` failure.
- `UseHint`, `Decompose`, and `NormFails` no longer branch on secret coefficient signs.
- Host secret buffers are wiped on success and error paths.
- Sign attempt counts are not copied to the caller.

## Out of scope

Power, EM, and microarchitectural leakage are outside this record. Sign attempt-count variation remains, as permitted by FIPS 204.
