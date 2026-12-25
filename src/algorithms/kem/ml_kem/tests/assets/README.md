# ML-KEM KAT assets

The NIST ACVP ML-KEM vectors for this ABI are stored as `ml_kem_acvp.txt.partNN`.
Each part is under 500 KB. The device test CMake joins the parts at build time
into `ml_kem_acvp.txt` in the test build directory.

- KeyGen: all 25 cases of each parameter set. Coins are `d || z`.
- Encapsulation: all 25 cases of each parameter set. Coins are `m`.
- Decapsulation: all 10 cases of each parameter set, including valid ciphertexts and modified ciphertexts.

Key-check groups are not included. This ABI has no key-check entry point.

The device test `test_ml_kem_kat` compares public outputs with the joined vectors byte by byte.
