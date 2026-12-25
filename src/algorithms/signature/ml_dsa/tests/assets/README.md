# ML-DSA KAT assets

The NIST ACVP ML-DSA vectors for this ABI are stored as `ml_dsa_acvp.txt.partNN`.
Each part is under 500 KB. The device test CMake joins the parts at build time
into `ml_dsa_acvp.txt` in the test build directory.

- KeyGen: all 25 cases of each parameter set.
- Sign: all external pure cases of each parameter set, both deterministic and randomized. Deterministic Sign uses 32 zero randomness bytes.
- Verify: all external pure cases of each parameter set, including accepted and rejected signatures.

preHash and internal-interface groups are not included. This ABI is external pure ML-DSA.

The device test `test_ml_dsa_kat` compares KeyGen and Sign outputs byte by byte, and checks Verify accept or reject against `testPassed`.
