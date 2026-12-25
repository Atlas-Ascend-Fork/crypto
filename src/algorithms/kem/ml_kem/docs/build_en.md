# Build and Test

English | [简体中文](build.md)

This component builds from its own directory. Host tests do not need an NPU. A device build needs CANN 9.1 and targets `dav-3510`.

Run the commands below from `src/algorithms/kem/ml_kem`.

## Host Tests

```bash
cmake -S . -B build/host -DCANN_BUILD_DEVICE=OFF -DCANN_BUILD_TESTS=ON
cmake --build build/host -j
ctest --test-dir build/host --output-on-failure
```

## Device Build and Test

Run these commands from the component directory:

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
cmake -S . -B build/device \
  -DCANN_BUILD_DEVICE=ON \
  -DCANN_BUILD_TESTS=ON \
  -DASCEND_CANN_PACKAGE_PATH="$ASCEND_HOME_PATH"
cmake --build build/device -j
ctest --test-dir build/device --output-on-failure
```

Device test binaries:

- `test_ml_kem_device`: KeyGen, Encaps, and Decaps functional checks
- `test_ml_kem_kat`: NIST ACVP vectors for every KeyGen, Encaps, and Decaps case of this ABI
- `test_ml_kem_latency`: Decaps latency distributions for 512/768/1024, covering a valid ciphertext, a flipped first byte, a flipped last byte, and the return code after the secret-key hash is modified
- `ml_kem_batch_example`: call example
