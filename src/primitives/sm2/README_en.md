# Internal SM2 primitives

ABI v3 layouts/status mapping, nonce handling, dispatch, common batch kernels, secret signing/ciphers and shared device ZA/SM3. BatchRequest is an internal validated call snapshot, not a public or compatibility API. Compact inputs are decoded directly; no old 224-byte GM record is materialized.

The private engine remains an internal OBJECT target and reuses shared math and SM3 cores. See the [single service](../../algorithms/signature/sm2/README_en.md) for public contracts. The [validation report](../../algorithms/signature/sm2/docs/validation.md) records host, sanitizer, scalar-model and native 910B3 results for security-v2.
